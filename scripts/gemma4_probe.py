import sys, time
import torch
from transformers import AutoTokenizer

P = "/home/hainanx/Workplace/gemma4_e2b"  # google/gemma-4-E2B snapshot
dev = "cuda:0"
tok = AutoTokenizer.from_pretrained(P)
print("tokenizer", type(tok).__name__, "vocab", len(tok), "eos", tok.eos_token, tok.eos_token_id, "pad", tok.pad_token_id)
for t in ["<|audio>", "<audio|>", "<|audio|>", "<|think|>", "<|turn>", "<turn|>", "<|image>", "<image|>", "<|channel>", "<channel|>"]:
    print("  ", repr(t), tok.convert_tokens_to_ids(t))
print("leading-space-is-token:", len(tok.encode(" word", add_special_tokens=False)), len(tok.encode("word", add_special_tokens=False)))

t0 = time.time()
from transformers import Gemma4ForCausalLM, AutoConfig
from safetensors import safe_open

full_cfg = AutoConfig.from_pretrained(P)
with torch.device("meta"):
    pass
m = Gemma4ForCausalLM(full_cfg.text_config).to(torch.bfloat16)
sd = {}
with safe_open(P + "/model.safetensors", "pt") as f:
    for k in f.keys():
        if k.startswith("model.language_model."):
            sd["model." + k[len("model.language_model."):]] = f.get_tensor(k)
info = {}
res = m.load_state_dict(sd, strict=False)
info["missing_keys"], info["unexpected_keys"] = res.missing_keys, res.unexpected_keys
m.tie_weights()
print("loaded Gemma4ForCausalLM in %.0fs" % (time.time() - t0))
print("missing:", len(info["missing_keys"]), list(info["missing_keys"])[:6])
print("unexpected:", len(info["unexpected_keys"]), list(info["unexpected_keys"])[:6])
n = sum(p.numel() for p in m.parameters())
print("params total %.2fB" % (n / 1e9))
for name, mod in m.named_children():
    print("  child", name, type(mod).__name__, "%.2fB" % (sum(p.numel() for p in mod.parameters()) / 1e9))
core = m.model
for name, mod in core.named_children():
    print("  core.", name, type(mod).__name__, "%.2fB" % (sum(p.numel() for p in mod.parameters()) / 1e9))
print("tie:", m.config.tie_word_embeddings, m.lm_head.weight.data_ptr() == core.embed_tokens.weight.data_ptr())
m = m.to(dev).eval()
cfg = m.config
print("softcap", cfg.final_logit_softcapping, "window", cfg.sliding_window, "layers", cfg.num_hidden_layers)

torch.manual_seed(0)
ids = tok("The station is owned by Alpha Media and broadcasts across the region every day.", return_tensors="pt", add_special_tokens=True).input_ids.to(dev)
L = ids.shape[1]
with torch.no_grad():
    ref = m(input_ids=ids).logits.float()
    # T2: manual path = embed -> per-layer inputs -> layers -> norm -> head -> softcap
    emb = core.embed_tokens(ids)
    pli = core.get_per_layer_inputs(ids, emb)
    out = core(inputs_embeds=emb, per_layer_inputs=pli)
    lg = m.lm_head(out.last_hidden_state).float()
    lg = torch.tanh(lg / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
    print("T2 manual(embeds+PLE+head+softcap) vs HF logits: max abs diff %.5f (logit scale %.2f)" % ((ref - lg).abs().max(), ref.abs().max()))
    lg_nocap = m.lm_head(out.last_hidden_state).float()
    print("T2b WITHOUT softcap differs by %.3f" % ((ref - lg_nocap).abs().max()))
    # T3: inputs_embeds only (no per-layer ids)
    try:
        core(inputs_embeds=emb)
    except RuntimeError as e:
        print("T3a inputs_embeds with NO per_layer_inputs ->", str(e)[:90])
    pad_ids = torch.full_like(ids, tok.pad_token_id)
    out3 = core(inputs_embeds=emb, per_layer_inputs=core.get_per_layer_inputs(pad_ids, emb))
    lg3 = m.lm_head(out3.last_hidden_state).float()
    lg3 = torch.tanh(lg3 / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
    print("T3 inputs_embeds WITHOUT per_layer_inputs: max abs diff %.3f ; top1 agreement %.2f" % ((ref - lg3).abs().max(), (ref.argmax(-1) == lg3.argmax(-1)).float().mean()))
    # hidden_states[-1] == last_hidden_state?
    o4 = core(inputs_embeds=emb, per_layer_inputs=pli, output_hidden_states=True)
    print("T2c hidden_states len", len(o4.hidden_states), "last==last_hidden_state:", torch.allclose(o4.hidden_states[-1].float(), o4.last_hidden_state.float()))

    m = m.float(); core = m.model
    emb = core.embed_tokens(ids); pli = core.get_per_layer_inputs(ids, emb)
    print("fp32 mode; hidden scale (max abs of last_hidden_state): %.1f" % core(inputs_embeds=emb, per_layer_inputs=pli).last_hidden_state.abs().max())
    # T4: explicit masks. length 700 > window 512.
    long_ids = torch.randint(1000, 5000, (1, 700), device=dev)
    e = core.embed_tokens(long_ids)
    p = core.get_per_layer_inputs(long_ids, e)
    base = core(inputs_embeds=e, per_layer_inputs=p).last_hidden_state.float()
    T = 700
    causal = torch.ones(T, T, dtype=torch.bool, device=dev).tril()
    idx = torch.arange(T, device=dev)
    win = causal & ((idx[:, None] - idx[None, :]) < cfg.sliding_window)
    # 4D bool tensor (all layers see the same): sliding ignored?
    o_4d = core(inputs_embeds=e, per_layer_inputs=p, attention_mask=causal[None, None]).last_hidden_state.float()
    print("T4a 4D causal tensor (no window) vs default: max diff %.4f" % (base - o_4d).abs().max())
    o_dict = core(inputs_embeds=e, per_layer_inputs=p, attention_mask={"full_attention": causal[None, None], "sliding_attention": win[None, None]}).last_hidden_state.float()
    print("T4b dict(full=causal, sliding=causal&window) vs default: max diff %.4f" % (base - o_dict).abs().max())
    # short sequence: window irrelevant
    sh = core(inputs_embeds=emb, per_layer_inputs=pli).last_hidden_state.float()
    c2 = torch.ones(L, L, dtype=torch.bool, device=dev).tril()[None, None]
    o_sh = core(inputs_embeds=emb, per_layer_inputs=pli, attention_mask={"full_attention": c2, "sliding_attention": c2}).last_hidden_state.float()
    print("T4c short seq, dict masks vs default: max diff %.4f" % (sh - o_sh).abs().max())

    # T5: two sequences packed with block-diagonal mask and restarting positions
    a = tok("Hello world, this is the first utterance.", return_tensors="pt").input_ids.to(dev)
    b = tok("A second one that is somewhat longer than the first utterance is.", return_tensors="pt").input_ids.to(dev)
    la, lb = a.shape[1], b.shape[1]
    pk = torch.cat([a, b], 1)
    pos = torch.cat([torch.arange(la), torch.arange(lb)]).to(dev)[None]
    blk = torch.zeros(la + lb, la + lb, dtype=torch.bool, device=dev)
    blk[:la, :la] = torch.ones(la, la, dtype=torch.bool, device=dev).tril()
    blk[la:, la:] = torch.ones(lb, lb, dtype=torch.bool, device=dev).tril()
    ep = core.embed_tokens(pk)
    pp = core.get_per_layer_inputs(pk, ep)
    mk = blk[None, None]
    o_pack = core(inputs_embeds=ep, per_layer_inputs=pp, position_ids=pos, attention_mask={"full_attention": mk, "sliding_attention": mk}).last_hidden_state.float()
    o_a = core(input_ids=a).last_hidden_state.float()
    o_b = core(input_ids=b).last_hidden_state.float()
    print("T5 packed vs separate: seqA diff %.4f  seqB diff %.4f" % ((o_pack[:, :la] - o_a).abs().max(), (o_pack[:, la:] - o_b).abs().max()))
    # T6: per-layer inputs for a placeholder (audio) position: what does pad-id PLE do vs projection-only?
    print("T6 PLE table rows: pad-id row norm %.3f, typical row norm %.3f" % (core.embed_tokens_per_layer.weight[tok.pad_token_id].float().norm(), core.embed_tokens_per_layer.weight[1000:1100].float().norm(dim=-1).mean()))
print("memory GB", torch.cuda.max_memory_allocated() / 1e9)
