# Checks the GGUF tensor -> official HF tensor mapping (and transforms) by comparing values.
# usage: python check_map.py <shard1.gguf> <shard2.gguf>
# Prints relative error per pair. Expected: F32/BF16 ~0, Q8_0 < 0.01, 4-6 bit < 0.1. Big error = wrong mapping.
import sys
import numpy as np
import ggufpy, hffetch

g1, g2 = ggufpy.Gguf(sys.argv[1]), ggufpy.Gguf(sys.argv[2])
P = "model.language_model."
bad = 0


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def check(gname, hf, label="", g=g1, rows=None, limit=0.12):
    global bad
    dims, typ, _ = g.t[gname]
    x = g.get(gname, *(rows or (0, None)))
    h = np.asarray(hf, np.float32).reshape(x.shape)
    e = rel(x, h)
    ok = e < (1e-6 if typ in (0, 30) else limit)
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {e:9.2e} type={typ:<2} {gname} {label}")
    return e


def H(name, *a):
    return hffetch.get(P + name, *a)


for i in (0, 1, 3):
    L, b = f"layers.{i}.", f"blk.{i}."
    for hc, gg in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
        w = H(L + hc + ".hc_norm.weight")
        e_raw = check(b + gg + "_norm.weight", w, "(raw)", limit=1e-6)
        e_p1 = check(b + gg + "_norm.weight", 1 + w, "(1+w)", limit=1e-6)
        check(b + gg + "_down_inject.weight", H(L + hc + ".input_mix_weight_down.weight"), "rows 0..255", rows=(0, 256))
        check(b + gg + "_down_inject.weight", H(L + hc + ".block_inject_weight.weight"), "rows 256..259", rows=(256, 4))
        check(b + gg + "_up.weight", H(L + hc + ".input_mix_weight_up.weight"))
    M = L + "mlp."
    check(b + "ffn_gate_inp.weight", H(M + "gate.weight"))
    check(b + "ffn_gate_inp_shexp.weight", H(M + "shared_expert_gate.weight"))
    for p, gp in (("gate", "gate"), ("up", "up"), ("down", "down")):
        check(b + f"ffn_{gp}_shexp.weight", H(M + f"shared_expert.{p}_proj.weight"))
    for e in (0, 137):
        gu = H(M + "experts.gate_up_proj", e, 1)[0]
        check(b + "ffn_gate_exps.weight", gu[:512], f"expert {e}", rows=(e * 512, 512))
        check(b + "ffn_up_exps.weight", gu[512:], f"expert {e}", rows=(e * 512, 512))
        check(b + "ffn_down_exps.weight", H(M + "experts.down_proj", e, 1)[0], f"expert {e}", rows=(e * 2048, 2048))
    if i != 3:
        # GGUF value head j = HF value head 2*(j%16) + j//16 (tiled order: v head j uses q/k head j % 16)
        A = L + "linear_attn."
        perm = np.array([2 * (j % 16) + j // 16 for j in range(32)])
        vp = (perm[:, None] * 128 + np.arange(128)).ravel()
        cv = np.concatenate([np.arange(4096), 4096 + vp])  # conv/qkv channels: q, k unchanged, v permuted
        check(b + "ssm_a", -np.exp(H(A + "A_log")[perm]), "(-exp(A_log), perm)", limit=1e-5)
        check(b + "ssm_dt.bias", H(A + "dt_bias")[perm], "(perm)")
        check(b + "ssm_norm.weight", H(A + "norm.weight"), "(raw)", limit=1e-6)
        check(b + "ssm_conv1d.weight", H(A + "conv1d.weight").reshape(8192, 4)[cv], "(perm)")
        check(b + "attn_qkv_gate.weight", H(A + "in_proj_qkv.weight")[cv], "rows 0..8191 = qkv (perm)", rows=(0, 8192))
        check(b + "attn_qkv_gate.weight", H(A + "in_proj_z.weight")[vp], "rows 8192.. = z (perm)", rows=(8192, 4096))
        check(b + "ssm_beta_alpha.weight", H(A + "in_proj_b.weight")[perm], "rows 0..31 = b (perm)", rows=(0, 32))
        check(b + "ssm_beta_alpha.weight", H(A + "in_proj_a.weight")[perm], "rows 32..63 = a (perm)", rows=(32, 32))
        check(b + "ssm_out.weight", H(A + "out_proj.weight")[:, vp], "(columns perm)")
    else:
        S = L + "self_attn."
        check(b + "attn_q.weight", H(S + "q_proj.weight"))
        check(b + "attn_k.weight", H(S + "k_proj.weight"))
        check(b + "attn_v.weight", H(S + "v_proj.weight"))
        check(b + "attn_output.weight", H(S + "o_proj.weight"))
        for n, hn in (("attn_q_norm", "q_norm"), ("attn_k_norm", "k_norm"),
                      ("indexer.q_norm", "indexer.q_layernorm"), ("indexer.k_norm", "indexer.k_layernorm")):
            w = H(S + hn + ".weight")
            check(b + n + ".weight", w, "(raw)", limit=1e-6)
            check(b + n + ".weight", 1 + w, "(1+w)", limit=1e-6)
        qk = H(S + "indexer.index_qk_proj.weight")
        check(b + "indexer.q_proj.weight", qk[:512], "rows 0..511")
        check(b + "indexer.k_proj.weight", qk[512:], "rows 512..639")
    if i == 1:
        Q = L + "ple."
        check(b + "ple_key.weight", H(Q + "key_proj.weight"))
        check(b + "ple_value.weight", H(Q + "value_proj.weight"))
        check(b + "ple_conv1d.weight", H(Q + "conv1d.weight"), limit=1e-3)
        for n in ("key", "query", "conv"):
            w = H(Q + f"norm_{n}.weight")
            check(b + f"ple_norm_{n}.weight", w, "(raw)", limit=1e-6)
            check(b + f"ple_norm_{n}.weight", 1 + w, "(1+w)", limit=1e-6)
        rows_per_shard = 160003584 // 128
        for s in (0, 77):
            check("per_layer_token_embd.weight", H(Q + f"ple_embedding.ngram_embedding.shard_{s}.weight", 1000, 64),
                  f"shard {s} rows 1000..1063", g=g2, rows=(s * rows_per_shard + 1000, 64))
        print("multipliers hf", H(Q + "ple_embedding.layer_multipliers").tolist(),
              "gguf", g1.kv["qwen4exp.ple.layer_multipliers"])
        print("head sizes equal:", H(Q + "ple_embedding.ngram_heads_vocab_sizes").tolist() == g1.kv["qwen4exp.ple.head_vocab_sizes"],
              "offsets equal:", H(Q + "ple_embedding.ngram_heads_offsets").tolist() == g1.kv["qwen4exp.ple.head_offsets"])

X = "hyper_connection_mixer."
w = H(X + "hc_norm.weight")
check("output_hc_norm.weight", w, "(raw)", limit=1e-6)
check("output_hc_norm.weight", 1 + w, "(1+w)", limit=1e-6)
check("output_hc_down.weight", H(X + "input_mix_weight_down.weight"))
check("output_hc_up.weight", H(X + "input_mix_weight_up.weight"))
check("token_embd.weight", H("embed_tokens.weight", 5000, 64), "rows 5000..5063", rows=(5000, 64))
check("output.weight", hffetch.get("lm_head.weight", 5000, 64), "rows 5000..5063", rows=(5000, 64))
print("BAD count (each norm prints raw and 1+w; exactly one of the pair should be ok):", bad)
