#!/usr/bin/env python3
"""Future-leak test for the masked (one-shot) encoder pass of an XAttn/SCRIPT model.

For each utterance and chunk size, encode the audio once, then encode it again with every sample AFTER a chunk
boundary replaced by noise. Under a causal-per-chunk encoder, every frame in the chunks before that boundary must be
identical in the two runs. Any change is information from the future.

Reports the relative frame error by distance (in frames) before the boundary. A few samples of STFT look-ahead can touch
the very last frame; anything further back, or anything not decaying with distance, is a real leak (conv/subsampling/attn).

usage: check_future_leak.py --ckpt_path X --cache_dir Y --output_dir Z --model_class ... [--dtype fp32] (the standard
script_leaderboard_eval.py flags)
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import script_leaderboard_eval as S  # noqa: E402
from leaderboard_common import build_global_items, load_audio_batch  # noqa: E402

SPF = 1280  # samples per encoder frame (80 ms at 16 kHz)


def rel(a, b):
    return ((a - b).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-6)).cpu()


def main():
    args = S.parse_args()
    device = torch.device("cuda")
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    model = S.load_model(
        args.ckpt_path,
        args.model_class,
        device,
        dtype,
        prompt_control=args.prompt_control,
        pretrained_llm=args.pretrained_llm,
        pretrained_asr=args.pretrained_asr,
        cfg_overrides=args.cfg_override,
    )
    args.max_eval_samples = 40
    items = [it for it in build_global_items(args)]
    g = torch.Generator().manual_seed(0)
    NB, K = 12, 4  # distance buckets, boundary chunk index options
    for cs in (14, 28, 42):
        need = (3 + 2) * cs * SPF  # boundary after 3 chunks plus 2 chunks of tail
        prof = torch.zeros(NB)
        cnt = 0
        ctrl = 0.0
        earlier = 0.0
        after = torch.zeros(3)
        used = 0
        for it in items:
            audios, lens = load_audio_batch([it["path"]], 0.0)
            n = int(lens[0])
            if n < need:
                continue
            a = audios[:, :n].to(device, dtype)
            l = lens.to(device)
            fa = model.encode_frames(a, l, cs)[0].float()
            fa2 = model.encode_frames(a, l, cs)[0].float()
            ctrl = max(ctrl, rel(fa, fa2).max().item())
            for kchunk in (2, 3):
                cut = kchunk * cs * SPF
                b = a.clone()
                noise = torch.randn(b[:, cut:].shape, generator=g).to(device, dtype) * a.float().std().item()
                b[:, cut:] = noise
                fb = model.encode_frames(b, l, cs)[0].float()
                nb = kchunk * cs  # frames strictly before the boundary
                r = rel(fa[:nb], fb[:nb])
                for d in range(NB):
                    prof[d] += r[nb - 1 - d].item()
                earlier = max(earlier, r[: nb - NB].max().item())
                # POSITIVE CONTROL: frames at/after the boundary MUST change, else the test proves nothing.
                ra = rel(fa[nb : nb + cs], fb[nb : nb + cs])
                after += torch.tensor([ra[0].item(), ra.mean().item(), float(len(ra))])
                cnt += 1
            used += 1
            if used >= 12:
                break
        print(f"\n=== chunk_size {cs}: {used} utts, {cnt} cuts; control (same audio twice) max rel err {ctrl:.2e}")
        print("distance before boundary (frames): mean rel err")
        for d in range(NB):
            print(f"  {d:2d}: {prof[d].item() / max(cnt, 1):.4f}")
        print(f"  max over frames >= {NB} back: {earlier:.4f}")
        print(
            f"  POSITIVE CONTROL, frames after the boundary: first-frame rel err {after[0].item() / max(cnt, 1):.4f}, "
            f"chunk-mean {after[1].item() / max(cnt, 1):.4f}  (must be clearly > 0)"
        )


if __name__ == "__main__":
    main()
