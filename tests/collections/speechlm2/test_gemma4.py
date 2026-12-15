# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Gemma 4 as the SCRIPT LLM, against a TINY random-weight Gemma 4 (no download needed)."""
import json

import pytest
import torch

transformers = pytest.importorskip("transformers")
try:
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config, Gemma4TextConfig
except ImportError:  # transformers < 5.5
    pytest.skip("Gemma 4 needs transformers >= 5.5", allow_module_level=True)

from transformers import AutoModelForCausalLM

from nemo.collections.speechlm2.parts.gemma4 import (
    _ids_from_embeds,
    install_ple_lookup,
    is_gemma4,
    load_gemma4_text,
    per_layer_type_masks,
    softcap,
)

PAD = 0
WINDOW = 8


def _tiny_text_cfg() -> Gemma4TextConfig:
    return Gemma4TextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        vocab_size=300,
        vocab_size_per_layer_input=300,
        hidden_size_per_layer_input=16,
        num_kv_shared_layers=2,
        sliding_window=WINDOW,
        layer_types=["sliding_attention"] * 2 + ["full_attention"] + ["sliding_attention"] * 2 + ["full_attention"],
        pad_token_id=PAD,
        final_logit_softcapping=30.0,
    )


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(_tiny_text_cfg(), dtype=torch.float32).eval()
    return m


def _scriptlike(model):
    """What ScriptSTTModel does: embed_tokens moves out of ``llm.model``; the LLM only ever sees embeds."""
    embed = model.model.embed_tokens
    del model.model.embed_tokens
    return embed


def _restore(model, embed):
    model.model.embed_tokens = embed


def test_is_gemma4(tiny):
    assert is_gemma4(tiny)


def test_ids_from_embeds_recovers_tokens_and_pads_everything_else(tiny):
    embed = tiny.model.embed_tokens
    ids = torch.randint(5, 300, (2, 12))
    emb = embed(ids).clone()
    audio = torch.zeros(2, 12, dtype=torch.bool)
    audio[:, 3:7] = True
    emb[audio] = torch.randn(int(audio.sum()), emb.shape[-1]) * emb.std()  # projected frames: not token rows
    got = _ids_from_embeds(emb, embed, PAD, chunk=5)  # tiny chunk: exercise the loop
    assert torch.equal(got[~audio], ids[~audio])
    assert (got[audio] == PAD).all()


def test_embeds_path_matches_input_ids_path_for_text(tiny):
    ids = torch.randint(5, 300, (2, 14))
    with torch.no_grad():
        ref = tiny(input_ids=ids).logits
        embed = _scriptlike(tiny)
        try:
            assert install_ple_lookup(tiny, embed)
            out = tiny(inputs_embeds=embed(ids)).logits
        finally:
            _restore(tiny, embed)
            del tiny.model.__dict__["get_per_layer_inputs"]
    assert torch.allclose(ref, out, atol=1e-4), (ref - out).abs().max()


def test_audio_frames_in_the_stream_do_not_crash_and_get_pad_per_layer_inputs(tiny):
    ids = torch.randint(5, 300, (1, 10))
    with torch.no_grad():
        embed = _scriptlike(tiny)
        try:
            install_ple_lookup(tiny, embed)
            emb = embed(ids).clone()
            emb[:, 4:8] = torch.randn(1, 4, emb.shape[-1]) * emb.std()
            out = tiny(inputs_embeds=emb).logits
            ids_pad = ids.clone()
            ids_pad[:, 4:8] = PAD
            ple = tiny.model.get_per_layer_inputs(None, emb)
            assert torch.equal(ple, tiny.model.embed_tokens_per_layer(ids_pad).reshape(ple.shape))
        finally:
            _restore(tiny, embed)
            del tiny.model.__dict__["get_per_layer_inputs"]
    assert torch.isfinite(out).all()


def test_softcap_is_the_ops_hf_applies_and_bounds_logits(tiny):
    h = torch.randn(1, 5, 64)
    raw = tiny.lm_head(h)
    assert softcap(raw, None) is raw
    capped = softcap(raw * 100, 30.0)
    assert capped.abs().max() <= 30.0
    ids = torch.randint(5, 300, (1, 9))
    with torch.no_grad():
        hf = tiny(input_ids=ids).logits
        hidden = tiny.model(input_ids=ids).last_hidden_state
        assert torch.allclose(hf, softcap(tiny.lm_head(hidden), tiny.config.final_logit_softcapping), atol=1e-5)


def _causal_additive(L, dtype=torch.float32):
    m = torch.zeros(L, L, dtype=dtype).masked_fill(~torch.ones(L, L, dtype=torch.bool).tril(), torch.finfo(dtype).min)
    return m[None, None]


def test_sliding_layers_need_the_per_type_mask_dict(tiny):
    """Past the window a plain 4D mask makes sliding layers global; the dict restores HF's behaviour."""
    L = 20  # > WINDOW
    ids = torch.randint(5, 300, (1, L))
    pos = torch.arange(L)[None]
    with torch.no_grad():
        ref = tiny(input_ids=ids).logits
        embed = _scriptlike(tiny)
        try:
            install_ple_lookup(tiny, embed)
            emb = embed(ids)
            plain = tiny(inputs_embeds=emb, attention_mask=_causal_additive(L), position_ids=pos).logits
            masks = per_layer_type_masks(_causal_additive(L), pos, WINDOW)
            fixed = tiny(inputs_embeds=emb, attention_mask=masks, position_ids=pos).logits
        finally:
            _restore(tiny, embed)
            del tiny.model.__dict__["get_per_layer_inputs"]
    assert (ref - plain).abs().max() > 1e-3  # the trap is real
    assert torch.allclose(ref, fixed, atol=1e-4), (ref - fixed).abs().max()


def test_window_uses_logical_positions_not_array_indices():
    # two packed sequences: positions restart, so index distance 12 is logical distance 3 for the second
    pos = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3]])
    L = pos.shape[1]
    allow = torch.ones(1, 1, L, L, dtype=torch.bool)
    out = per_layer_type_masks(allow, pos, sliding_window=4)["sliding_attention"][0, 0]
    assert out[15, 12]  # logical distance 3 < 4: visible
    assert not out[11, 5]  # logical distance 6 >= 4: hidden
    assert out[3, 0] and not out[4, 0]  # boundary: distance 3 visible, 4 hidden


def test_mask_helper_rejects_non_4d():
    with pytest.raises(ValueError):
        per_layer_type_masks(torch.ones(4, 4), torch.arange(4)[None], 2)


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------
def _write_multimodal_checkpoint(tmp_path, model, drop=None, extra=None):
    from safetensors.torch import save_file

    cfg = Gemma4Config(text_config=_tiny_text_cfg().to_dict())
    cfg.save_pretrained(tmp_path)
    sd = {
        "model.language_model." + k[len("model.") :]: v.clone()
        for k, v in model.state_dict().items()
        if k != "lm_head.weight"
    }
    sd["model.vision_tower.encoder.layers.0.weight"] = torch.zeros(3, 3)  # towers the text loader must ignore
    sd["model.audio_tower.layers.0.weight"] = torch.zeros(3, 3)
    sd["model.language_model.layers.5.self_attn.k_proj.weight"] = torch.zeros(4, 4)  # shared-KV layer: expected junk
    for k in drop or []:
        sd.pop(k)
    sd.update(extra or {})
    save_file(sd, str(tmp_path / "model.safetensors"))
    return tmp_path


def test_loader_reads_text_weights_out_of_a_multimodal_checkpoint(tiny, tmp_path):
    _write_multimodal_checkpoint(tmp_path, tiny)
    loaded = load_gemma4_text(str(tmp_path), dtype=torch.float32).eval()
    ids = torch.randint(5, 300, (1, 12))
    with torch.no_grad():
        assert torch.allclose(tiny(input_ids=ids).logits, loaded(input_ids=ids).logits, atol=1e-5)
    assert loaded.lm_head.weight.data_ptr() == loaded.model.embed_tokens.weight.data_ptr()  # tie survived


def test_loader_refuses_a_checkpoint_that_would_leave_weights_random(tiny, tmp_path):
    key = "model.language_model.layers.1.mlp.up_proj.weight"
    _write_multimodal_checkpoint(tmp_path, tiny, drop=[key])
    with pytest.raises(RuntimeError, match="did not load cleanly"):
        load_gemma4_text(str(tmp_path), dtype=torch.float32)


def test_loader_refuses_unknown_extra_weights(tiny, tmp_path):
    _write_multimodal_checkpoint(tmp_path, tiny, extra={"model.language_model.layers.0.bogus.weight": torch.zeros(2)})
    with pytest.raises(RuntimeError, match="did not load cleanly"):
        load_gemma4_text(str(tmp_path), dtype=torch.float32)


def test_loader_random_init_option_skips_the_files(tmp_path):
    Gemma4Config(text_config=_tiny_text_cfg().to_dict()).save_pretrained(tmp_path)  # config only, no weights
    m = load_gemma4_text(str(tmp_path), dtype=torch.float32, pretrained_weights=False)
    assert is_gemma4(m)


# ---------------------------------------------------------------------------
# The SCRIPT correctness argument, on Gemma 4: a packed branch == its standalone example
# ---------------------------------------------------------------------------
from nemo.collections.speechlm2.parts.script import (  # noqa: E402
    ChunkSpec,
    build_packed_chunk_example,
    build_separate_chunk_examples,
)

from .test_script import EOT, VE, VS, _embed_with_audio, _frames_by_index, _mask_of  # noqa: E402


def _gemma_for_parity(window: int):
    cfg = _tiny_text_cfg()
    cfg.sliding_window = window
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    assert install_ple_lookup(m, m.model.embed_tokens)
    return m


def _parity_inputs(model):
    H = model.config.hidden_size
    instruction = [5, 6, 7]
    chunks = [
        ChunkSpec(audio_len=3, target_ids=[20, 21]),
        ChunkSpec(audio_len=4, target_ids=[30]),
        ChunkSpec(audio_len=2, target_ids=[]),
        ChunkSpec(audio_len=3, target_ids=[40, 41, 42]),
    ]
    torch.manual_seed(123)
    frames = torch.randn(sum(c.audio_len for c in chunks), H)
    packed = build_packed_chunk_example(instruction, chunks, VS, VE, EOT)
    separate = build_separate_chunk_examples(instruction, chunks, VS, VE, EOT)
    return frames, packed, separate


def _max_branch_error(model, window, use_type_masks):
    frames, packed, separate = _parity_inputs(model)
    emb = _embed_with_audio(
        model, packed.input_ids, packed.is_audio, _frames_by_index(frames, packed.audio_frame_index, packed.is_audio)
    )
    mask = _mask_of(packed)[None, None]
    pos = packed.position_ids[None]
    if use_type_masks:
        mask = per_layer_type_masks(mask, pos, window)
    packed_logits = model(inputs_embeds=emb[None], attention_mask=mask, position_ids=pos).logits[0]
    worst = 0.0
    for k, sep in enumerate(separate, start=1):
        sep_emb = _embed_with_audio(
            model, sep.input_ids, sep.is_audio, _frames_by_index(frames, sep.audio_frame_index, sep.is_audio)
        )
        sep_logits = model(inputs_embeds=sep_emb[None], position_ids=sep.position_ids[None]).logits[0]
        a = packed_logits[(packed.seg_ids == k).nonzero(as_tuple=True)[0]]
        b = sep_logits[sep.branch_start :]
        assert a.shape == b.shape
        worst = max(worst, float((a - b).abs().max()))
    return worst


@torch.no_grad()
@pytest.mark.parametrize("window", [4, 6, 64])
def test_packed_branches_equal_standalone_examples_on_gemma4(window):
    """window 4/6 cut into the branches (sliding layers matter); 64 is the no-op control."""
    model = _gemma_for_parity(window)
    assert _max_branch_error(model, window, use_type_masks=True) < 1e-4


@torch.no_grad()
def test_without_the_mask_dict_gemma4_parity_breaks_inside_the_window():
    """The control: a plain 4D mask gives sliding layers global attention, and the equivalence is lost."""
    model = _gemma_for_parity(4)
    assert _max_branch_error(model, 4, use_type_masks=False) > 1e-3


@torch.no_grad()
@pytest.mark.parametrize("window", [5, 64])
def test_cached_streaming_decode_matches_teacher_forcing_on_gemma4(window):
    """Decoding (KV cache, sliding layers, KV-shared layers, PLE) must condition exactly as training does."""
    from nemo.collections.speechlm2.data.streaming_stt_dataset import IGNORE_INDEX
    from nemo.collections.speechlm2.parts.script import batched_stream_decode_script

    model = _gemma_for_parity(window)
    H = model.config.hidden_size
    torch.manual_seed(5)
    cs, instruction = 2, [5, 6]
    frames = torch.randn(8, H)  # four chunks: long enough to run past the sliding window
    emitted, chunk_ids = batched_stream_decode_script(
        llm=model,
        embed_tokens=model.get_input_embeddings(),
        instruction_ids_list=[instruction],
        frames_list=[frames],
        chunk_size=cs,
        vision_start_id=VS,
        vision_end_id=VE,
        eot_id=EOT,
        pad_id=0,
        max_new_tokens=4,
        return_chunk_ids=True,
    )
    emitted, chunk_ids = emitted[0], chunk_ids[0]
    per_chunk = [[] for _ in range(4)]
    for tok, k in zip(emitted, chunk_ids):
        per_chunk[k].append(tok)
    packed = build_packed_chunk_example(
        instruction, [ChunkSpec(audio_len=cs, target_ids=t) for t in per_chunk], VS, VE, EOT, supervise_eot=False
    )
    emb = _embed_with_audio(
        model, packed.input_ids, packed.is_audio, frames[packed.audio_frame_index[packed.is_audio]]
    )
    pos = packed.position_ids[None]
    mask = per_layer_type_masks(_mask_of(packed)[None, None], pos, window)
    logits = model(inputs_embeds=emb[None], attention_mask=mask, position_ids=pos).logits[0]
    sup = (packed.target_ids != IGNORE_INDEX).nonzero(as_tuple=True)[0]
    assert sup.numel() > 0
    torch.testing.assert_close(logits[sup].argmax(dim=-1), packed.target_ids[sup])


# ---------------------------------------------------------------------------
# Warm-starting a Gemma run from a Qwen-donor checkpoint
# ---------------------------------------------------------------------------
def _script_train():
    import importlib.util
    import os
    import pathlib

    os.environ.setdefault("LOCAL_RANK", "0")  # script_train reads it at import

    src = pathlib.Path(__file__).parents[3] / "examples" / "speechlm2" / "script_train.py"
    spec = importlib.util.spec_from_file_location("script_train_for_test", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Pair(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(4, 4, bias=False)
        self.llm = torch.nn.Linear(4, 4, bias=False)  # same NAME and SHAPE as the donor's: the trap


def test_init_prefixes_stop_a_donor_llm_from_overwriting_the_new_one(tmp_path):
    mod = _script_train()
    donor = {"state_dict": {"encoder.weight": torch.full((4, 4), 7.0), "llm.weight": torch.full((4, 4), 7.0)}}
    path = tmp_path / "donor.ckpt"
    torch.save(donor, path)

    unfiltered = _Pair()
    mod._init_from_ckpt(unfiltered, str(path))
    assert torch.all(unfiltered.llm.weight == 7.0)  # the silent overwrite this guards against

    m = _Pair()
    before = m.llm.weight.detach().clone()
    mod._init_from_ckpt(m, str(path), ["encoder."])
    assert torch.all(m.encoder.weight == 7.0)
    assert torch.equal(m.llm.weight, before)


def test_init_prefixes_that_match_nothing_still_refuse_to_train_from_scratch(tmp_path):
    mod = _script_train()
    path = tmp_path / "donor.ckpt"
    torch.save({"state_dict": {"encoder.weight": torch.ones(4, 4)}}, path)
    with pytest.raises(ValueError, match="matched ZERO"):
        mod._init_from_ckpt(_Pair(), str(path), ["nonexistent."])


# ---------------------------------------------------------------------------
# ScriptSTTModel's own plumbing (llm only; no encoder needed)
# ---------------------------------------------------------------------------
def _stub_script_model(llm, gemma):
    from torch import nn

    from nemo.collections.speechlm2.models.script_model import ScriptSTTModel

    m = ScriptSTTModel.__new__(ScriptSTTModel)
    nn.Module.__init__(m)
    m.llm = llm
    m._gemma4 = gemma
    m._eot_id = 1
    return m


@torch.no_grad()
def test_llm_forward_gives_sliding_layers_their_window_for_a_4d_mask():
    model = _gemma_for_parity(5)
    L = 16
    ids = torch.randint(5, 300, (1, L))
    pos = torch.arange(L)[None]
    emb = model.get_input_embeddings()(ids)
    mask = _causal_additive(L)
    ref = model(input_ids=ids).logits
    got = _stub_script_model(model, gemma=True)._llm_forward(
        inputs_embeds=emb, attention_mask=mask, position_ids=pos, use_cache=False, return_dict=True
    )["logits"]
    assert torch.allclose(ref, got, atol=1e-4), (ref - got).abs().max()
    # and a non-Gemma flag leaves the mask alone, so the sliding layers go global (the pre-fix behaviour)
    plain = _stub_script_model(model, gemma=False)._llm_forward(
        inputs_embeds=emb, attention_mask=mask, position_ids=pos, use_cache=False, return_dict=True
    )["logits"]
    assert (ref - plain).abs().max() > 1e-3


@torch.no_grad()
def test_script_readout_applies_the_final_logit_softcap():
    """SCRIPT scores tokens from hidden states via lm_head, bypassing HF's softcap; the readout must re-apply it."""
    model = _gemma_for_parity(64)
    model.config.final_logit_softcapping = 2.0  # tiny cap so the effect is large on a small random model
    stub = _stub_script_model(model, gemma=True)
    ids = torch.randint(5, 300, (1, 7))
    hidden = model.model(input_ids=ids).last_hidden_state * 50  # drive logits well past the cap
    idx = torch.tensor([[2, 4, 6]])
    tgt = ids[:, [2, 4, 6]]
    tok_lp, stop_lp = stub._readout_logprobs(hidden, idx, tgt, chunk=2)
    logits = softcap(model.lm_head(hidden[:, [2, 4, 6]]).float(), 2.0)
    lse = torch.logsumexp(logits, -1)
    assert torch.allclose(tok_lp, logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - lse, atol=1e-5)
    assert torch.allclose(stop_lp, logits[..., 1] - lse, atol=1e-5)
