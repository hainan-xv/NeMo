#!/usr/bin/env python3
"""Distil word end-times from a FRAME-LEVEL RNN-T (nemotron), not a chunked one.

WHY. The CHAT teacher's joint chunks internally, so its posterior resolves only
to a chunk (1.12s at chunk 14) and the rewritten timestamps are chunk-14
artefacts -- unusable for multi-chunk training. nemotron-speech-streaming is a
plain RNNTJoint: its time axis is ENCODER FRAMES (subsampling 8 x 10ms = 80ms),
14x finer, and the resulting timestamps are chunk-size agnostic. They are a
drop-in replacement for the forced aligner's, so the dataset's own delay and
chunking rules apply on top unchanged.

WHAT IS WRITTEN. end_time = argmax_frame * frame_sec -- the frame at which the
teacher emits the word's last token. No delay subtraction and no chunk-centre
snapping: both would bake one operating point into the data, which is the thing
we are trying to get rid of.

CAVEAT worth measuring, not assuming: an RNN-T is free to emit late (nothing in
the loss penalises delay -- that is why FastEmit exists), so the teacher's frame
is not the acoustic end. --report-offset prints the median (teacher - aligner)
lag so a systematic component can be seen and, if wanted, subtracted.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402


def forward_lp_frames(m, items, dev):
    """Model forward for a batch -> log-probs over FRAMES, plus valid lengths."""
    import numpy as np

    B = len(items)
    lens = [len(it["audio"]) for it in items]
    sig = torch.zeros(B, max(lens), dtype=torch.float32, device=dev)
    for i, it in enumerate(items):
        sig[i, : lens[i]] = torch.from_numpy(np.asarray(it["audio"])).to(dev)
    slen = torch.tensor(lens, dtype=torch.long, device=dev)

    ulens = [len(it["ids"]) for it in items]
    tgt = torch.zeros(B, max(ulens), dtype=torch.long, device=dev)
    for i, it in enumerate(items):
        tgt[i, : ulens[i]] = torch.tensor(it["ids"], dtype=torch.long, device=dev)
    tlen = torch.tensor(ulens, dtype=torch.long, device=dev)

    with torch.no_grad():
        enc, enc_len = m.forward(input_signal=sig, input_signal_length=slen)
        decd, _, _ = m.decoder(targets=tgt, target_length=tlen)
        jnt = m.joint(encoder_outputs=enc, decoder_outputs=decd)
        lp = torch.log_softmax(jnt.float(), dim=-1)

    # A plain RNNTJoint does NOT chunk, so the joint's time axis is encoder
    # frames and enc_len is the right per-utterance length. (The CHAT joint
    # chunks internally and exposes num_chunks_per_utterance instead; using
    # enc_len there would index ~chunk_size times past the end.)
    ncu = getattr(m.joint, "num_chunks_per_utterance", None)
    tlens = enc_len if ncu is None else ncu
    tlens = tlens.to(lp.device).long().clamp(max=lp.shape[1])
    return lp, tlens, tlen, ulens, tgt


def plan_frame_batches(items, a):
    """Split a pending list so the joint tensor cannot blow up.

    The joint materialises [B, T, U+1, V]. With a FRAME-level teacher T is
    encoder frames, ~14x more than the chunk-level T the old batch settings
    were tuned for (a 30s utterance is ~375 frames vs ~27 chunks at chunk 14),
    and jnt.float() plus log_softmax hold two more copies of it. Bounding
    B*T*U directly is the only robust knob: capping utterance COUNT or audio
    SECONDS still OOMs on a batch that happens to have long transcripts.
    """
    out, cur, curT, curU = [], [], 0, 0
    for it in items:
        T = int(len(it["audio"]) / 16000.0 / a.frame) + 1
        U = len(it["ids"]) + 1
        nT, nU = max(curT, T), max(curU, U)
        if cur and (len(cur) + 1) * nT * nU > a.max_joint_cells:
            out.append(cur)
            cur, curT, curU = [it], T, U
        else:
            cur.append(it)
            curT, curU = nT, nU
    if cur:
        out.append(cur)
    return out


def distil_batch_frames(m, items, blank_id, a, dev):
    """Frame-level counterpart of _distil_batch: one record per utterance.

    Writes the Viterbi emission frame as the word's end_time. No tolerance
    blending with the aligner's timestamps -- mixing the two timelines is what
    produced inverted word pairs even though the path itself is monotonic, and
    a blended result is not the Viterbi alignment.
    """
    if not items:
        return []
    from distill_alignments import _key, viterbi_batched

    recs = []
    for grp in plan_frame_batches(items, a):
        recs.extend(_distil_one_frame_batch(m, grp, blank_id, a, dev))
    return recs


def _distil_one_frame_batch(m, items, blank_id, a, dev):
    from distill_alignments import _key, viterbi_batched

    lp, tlens, tlen, ulens, tgt = forward_lp_frames(m, items, dev)
    frames = viterbi_batched(lp, tgt, tlens, tlen, blank_id)
    recs = []
    for i, it in enumerate(items):
        out, mv = [], 0
        for w, u in enumerate(it["last"]):
            f = int(frames[i, u])
            src = it["al"][w]
            end_t = f * a.frame
            if abs(end_t - float(src["end_time"])) > 1e-9:
                mv += 1
            out.append({"text": src["text"], "start_time": float(src["start_time"]), "end_time": round(end_t, 4)})
        recs.append({"key": _key(it["cut"]), "alignments": out, "_moved": mv})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--input-cfg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frame", type=float, default=0.08, help="encoder frame seconds (subsampling x stride)")
    ap.add_argument(
        "--tol-frames",
        type=float,
        default=1.0,
        help="keep the aligner's timestamp when the teacher is within this many frames",
    )
    ap.add_argument("--batch-utts", type=int, default=32)
    ap.add_argument(
        "--max-joint-cells",
        type=float,
        default=1.5e6,
        help="cap on B*T*U for the joint. At V=1025 that is ~6GB of logits, and float()+log_softmax "
        "hold two more copies. The frame-level T is ~14x the chunk-level T, which is what OOM'd.",
    )
    ap.add_argument("--batch-samples", type=int, default=32 * 16000 * 30)
    ap.add_argument("--batch-duration", type=float, default=200.0)
    ap.add_argument("--max-utts", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--att-context", default="", help="e.g. '70,13'; empty = leave the model as restored")
    ap.add_argument("--report-offset", action="store_true")
    a = ap.parse_args()

    from distill_alignments import MAX_NUMBA_U1, _Identity, _key, _prepare, viterbi_batched
    from omegaconf import OmegaConf

    from nemo.collections.asr.models import ASRModel
    from nemo.collections.common.data.lhotse import get_lhotse_dataloader_from_config

    dev = torch.device(a.device)
    m = ASRModel.restore_from(a.nemo, map_location=dev)
    m.eval()  # dropout/batchnorm OFF -- the teacher must be deterministic
    if a.att_context:
        ctx = [int(x) for x in a.att_context.split(",")]
        m.encoder.set_default_att_context_size(ctx)
        print(f"==> att_context_size set to {ctx}", flush=True)
    # This checkpoint ships with fuse_loss_wer enabled, which makes joint()
    # demand encoder/target lengths and return loss+WER instead of the
    # [B,T,U,V] logits the forward-backward needs. Turn it off for inference.
    if getattr(m.joint, "_fuse_loss_wer", False):
        m.joint.set_fuse_loss_wer(False)
        print("==> joint.fuse_loss_wer disabled (need raw logits, not loss/WER)", flush=True)

    blank_id = m.joint.num_classes_with_blank - 1
    print(f"==> teacher ready, blank_id={blank_id}, frame={a.frame}s", flush=True)

    cfg = OmegaConf.create(
        {
            "input_cfg": OmegaConf.load(a.input_cfg)[0]["input_cfg"],
            "sample_rate": 16000,
            "shuffle": False,
            "num_workers": a.num_workers,
            "batch_duration": a.batch_duration,
            "use_bucketing": False,
            "drop_last": False,
            "force_finite": True,
            "skip_missing_manifest_entries": True,
        }
    )
    dl = get_lhotse_dataloader_from_config(cfg, global_rank=0, world_size=1, dataset=_Identity())

    n = words = moved = 0
    offs = []
    t0 = time.time()

    def run(items, fo):
        nonlocal n, words, moved
        if not items:
            return
        longs = [it for it in items if len(it["ids"]) + 1 > MAX_NUMBA_U1]
        short = [it for it in items if len(it["ids"]) + 1 <= MAX_NUMBA_U1]
        for grp in (short, longs):
            if not grp:
                continue
            lp, tlens, tlen, ulens, tgt = forward_lp_frames(m, grp, dev)
            # BEST PATH, not per-token marginal argmax. Independent argmaxes of
            # the marginals need not lie on any single path, which produced
            # 0.87% inverted word pairs; a Viterbi path is monotonic by
            # construction. viterbi_batched has no U+1<=1024 limit (it is torch,
            # not the numba kernels), so long utterances need no separate path.
            frames = viterbi_batched(lp, tgt, tlens, tlen, blank_id)
            for i, it in enumerate(grp):
                out, mv = [], 0
                for w, u in enumerate(it["last"]):
                    f_model = int(frames[i, u])
                    src = it["al"][w]
                    f_align = float(src["end_time"]) / a.frame
                    offs.append(f_model - f_align)
                    if abs(f_model - f_align) <= a.tol_frames:
                        end_t = float(src["end_time"])
                    else:
                        end_t = f_model * a.frame
                        mv += 1
                    out.append(
                        {"text": src["text"], "start_time": float(src["start_time"]), "end_time": round(end_t, 4)}
                    )
                fo.write(json.dumps({"key": _key(it["cut"]), "alignments": out, "_moved": mv}) + "\n")
                words += len(out)
                moved += mv
                n += 1

    with open(a.out, "w") as fo:
        pend = []
        for cuts in dl:
            for cut in cuts:
                item = _prepare(m, cut, a)
                if item is None:
                    continue
                pend.append(item)
                pad = max(len(x["audio"]) for x in pend) * len(pend)
                if len(pend) >= a.batch_utts or pad >= a.batch_samples:
                    run(pend, fo)
                    pend = []
                if a.max_utts and n >= a.max_utts:
                    break
            if a.max_utts and n >= a.max_utts:
                break
        if pend:
            run(pend, fo)

    el = time.time() - t0
    print(f"RESULT utts={n} words={words} moved={moved/max(words,1):.4f}")
    print(f"RESULT elapsed_s={el:.1f} utts_per_s={n/max(el,1e-9):.2f}")
    if a.report_offset and offs:
        offs.sort()
        q = lambda p: offs[min(len(offs) - 1, int(p * len(offs)))]  # noqa: E731
        print(
            f"RESULT offset_frames p10={q(.10):+.2f} median={q(.50):+.2f} p90={q(.90):+.2f} "
            f"mean={sum(offs)/len(offs):+.2f}  (teacher frame - aligner frame; "
            f"a constant positive median is RNN-T emission lag, not aligner error)"
        )


if __name__ == "__main__":
    main()
