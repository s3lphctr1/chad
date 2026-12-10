# numpy reference forward pass of Qwen4-35B-A3B on the GGUF weights. Written from ref/modeling_qwen4_moe.py
# (sequence-level, like the HF code), to check the C engine (per-token) layer by layer.
# usage: python ref_forward.py <shard1.gguf> <shard2.gguf> <out_dir> id id id ...
# Writes out_dir/x_<layer>.npy (last token, 8192 floats after each layer) and logits.npy; prints top 5.
import os, sys
import numpy as np
import ggufpy

g1, g2 = ggufpy.Gguf(sys.argv[1]), ggufpy.Gguf(sys.argv[2])
OUT = sys.argv[3]
TOKS = [int(t) for t in sys.argv[4:]]
os.makedirs(OUT, exist_ok=True)
H, HC, EPS, EOS = 2048, 4, 1e-6, 248044
NORM_PLUS1 = False  # check_map.py: the GGUF already holds 1 + w for the Qwen4 RMSNorm weights
# check_map.py: GGUF DeltaNet value head j = HF head PERM[j]. Here we undo it and compute in HF order.
PERM = np.array([2 * (j % 16) + j // 16 for j in range(32)])
INV = np.argsort(PERM)

sig = lambda x: 1 / (1 + np.exp(-x))
silu = lambda x: x * sig(x)
softplus = lambda x: np.logaddexp(0, x)
W = lambda name, *r: g1.get(name, *r)


def rmsn(x, w, plus1):
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    return y * ((1 + w) if plus1 else w)


def grp(x, wname):  # x [T, 8192]: rms per 2048 slice
    w = W(wname)[0].reshape(HC, H)
    return rmsn(x.reshape(-1, HC, H), w, NORM_PLUS1).reshape(-1, HC * H)


def gated_residual(X, pre, inject=True):
    T = X.shape[0]
    Xn = grp(X, pre + "_norm.weight")
    if inject:
        D = W(pre + "_down_inject.weight")
        Wd, Wi = D[:256], D[256:]
    else:
        Wd = W(pre + "_down.weight")
    t = silu(Xn @ Wd.T / HC)
    s = sig(t @ W(pre + "_up.weight").T)
    m = (s.reshape(T, HC, H) * Xn.reshape(T, HC, H)).mean(1)
    return (m, 2 * sig(Xn @ Wi.T / HC)) if inject else m


def deltanet(m, b):
    T = m.shape[0]
    qkvz = m @ W(b + "attn_qkv_gate.weight").T
    qkv, z = qkvz[:, :8192], qkvz[:, 8192:].reshape(T, 32, 128)
    ba = m @ W(b + "ssm_beta_alpha.weight").T
    beta, a = sig(ba[:, :32]), ba[:, 32:]
    cw = W(b + "ssm_conv1d.weight")  # [8192, 4]
    pad = np.concatenate([np.zeros((3, 8192), np.float32), qkv])
    qkv = silu(sum(cw[:, j] * pad[j:j + T] for j in range(4)))
    q = np.repeat(qkv[:, :2048].reshape(T, 16, 128), 2, axis=1)
    k = np.repeat(qkv[:, 2048:4096].reshape(T, 16, 128), 2, axis=1)
    v = qkv[:, 4096:].reshape(T, 32, 128)[:, INV]  # to HF head order
    l2 = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)
    q, k = l2(q) / np.sqrt(128), l2(k)
    g = W(b + "ssm_a")[0] * softplus(a + W(b + "ssm_dt.bias")[0])  # ssm_a = -exp(A_log)
    g, beta, z = g[:, INV], beta[:, INV], z[:, INV]
    S = np.zeros((32, 128, 128), np.float64)
    o = np.zeros((T, 32, 128))
    for t in range(T):  # torch_recurrent_gated_delta_rule
        S *= np.exp(g[t])[:, None, None]
        kv_mem = (S * k[t][:, :, None]).sum(1)
        delta = (v[t] - kv_mem) * beta[t][:, None]
        S += k[t][:, :, None] * delta[:, None, :]
        o[t] = (S * q[t][:, :, None]).sum(1)
    o = rmsn(o, W(b + "ssm_norm.weight")[0], False) * sig(z)
    return o[:, PERM].reshape(T, 4096) @ W(b + "ssm_out.weight").T  # back to GGUF order for ssm_out


def rope(x, pos):  # x [T, heads, 256]; rotate-half on the first 64 dims
    inv = 1e7 ** (-np.arange(0, 64, 2, dtype=np.float32) / 64)
    fr = pos[:, None].astype(np.float32) * inv
    cos, sin = np.cos(np.concatenate([fr, fr], -1))[:, None], np.sin(np.concatenate([fr, fr], -1))[:, None]
    r = x[..., :64]
    rh = np.concatenate([-r[..., 32:], r[..., :32]], -1)
    return np.concatenate([r * cos + rh * sin, x[..., 64:]], -1)


def full_attn(m, b):
    T = m.shape[0]
    qg = (m @ W(b + "attn_q.weight").T).reshape(T, 16, 512)
    q, gate = qg[..., :256], qg[..., 256:].reshape(T, 4096)
    k = (m @ W(b + "attn_k.weight").T).reshape(T, 2, 256)
    v = (m @ W(b + "attn_v.weight").T).reshape(T, 2, 256)
    q = rmsn(q, W(b + "attn_q_norm.weight")[0], NORM_PLUS1)
    k = rmsn(k, W(b + "attn_k_norm.weight")[0], NORM_PLUS1)
    pos = np.arange(T)
    q, k = rope(q, pos), rope(k, pos)
    out = np.zeros((T, 16, 256))
    mask = np.triu(np.full((T, T), -np.inf), 1)
    for h in range(16):
        sc = q[:, h] @ k[:, h // 8].T / 16 + mask
        p = np.exp(sc - sc.max(-1, keepdims=True))
        out[:, h] = (p / p.sum(-1, keepdims=True)) @ v[:, h // 8]
    return (out.reshape(T, 4096) * sig(gate)) @ W(b + "attn_output.weight").T


def moe(m, b):
    T = m.shape[0]
    lg = m @ W(b + "ffn_gate_inp.weight").T
    p = np.exp(lg - lg.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    y = np.zeros((T, H))
    for t in range(T):
        top = np.argsort(-p[t])[:8]
        wts = p[t, top] / p[t, top].sum()
        for e, w in zip(top, wts):
            gt = W(b + "ffn_gate_exps.weight", e * 512, 512) @ m[t]
            up = W(b + "ffn_up_exps.weight", e * 512, 512) @ m[t]
            y[t] += w * (W(b + "ffn_down_exps.weight", e * 2048, 2048) @ (silu(gt) * up))
    sh = silu(m @ W(b + "ffn_gate_shexp.weight").T) * (m @ W(b + "ffn_up_shexp.weight").T)
    sh = sh @ W(b + "ffn_down_shexp.weight").T
    return y + sig(m @ W(b + "ffn_gate_inp_shexp.weight").T) * sh


def s64(v):
    v &= (1 << 64) - 1
    return v - (1 << 64) if v >> 63 else v


def ple(X, toks, b):
    T = len(toks)
    mult = g1.kv["qwen4exp.ple.layer_multipliers"]
    sizes, offs = g1.kv["qwen4exp.ple.head_vocab_sizes"], g1.kv["qwen4exp.ple.head_offsets"]
    E = np.zeros((T, 2048), np.float32)
    for t in range(T):
        hist = []  # tok[t], tok[t-1], tok[t-2]; eos if before the start or an eos lies in tok[t-s .. t-1]
        for s in range(3):
            src = t - s
            hist.append(EOS if src < 0 or any(toks[j] == EOS for j in range(src, t)) else toks[src])
        heads = []
        for n in (2, 3):
            mix = s64(hist[0] * mult[0])
            for j in range(1, n):
                mix = s64(mix ^ s64(hist[j] * mult[j]))
            for h in range((n - 2) * 8, (n - 1) * 8):
                heads.append(mix % sizes[h] + offs[h])
        E[t] = np.concatenate([g2.get("per_layer_token_embd.weight", i, 1)[0] for i in heads])
    kn = grp(E @ W(b + "ple_key.weight").T, b + "ple_norm_key.weight").reshape(T, HC, H)
    val = E @ W(b + "ple_value.weight").T
    qn = grp(X, b + "ple_norm_query.weight").reshape(T, HC, H)
    gate = (kn * qn).sum(-1) / np.sqrt(H)
    gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
    gv = (sig(gate)[:, :, None] * val[:, None, :]).reshape(T, HC * H)
    gvn = grp(gv, b + "ple_norm_conv.weight")
    cw = W(b + "ple_conv1d.weight")  # [8192, 4]
    pad = np.concatenate([np.zeros((9, HC * H), np.float32), gvn])
    conv = sum(cw[:, j] * pad[3 * j:3 * j + T] for j in range(4))
    return gv + silu(conv)


T = len(TOKS)
X = np.tile(np.stack([W("token_embd.weight", t, 1)[0] for t in TOKS]), (1, HC)).astype(np.float64)  # [e, e, e, e]
n_layers = g1.kv["qwen4exp.block_count"] - g1.kv["qwen4exp.nextn_predict_layers"]
for l in range(n_layers):
    b = f"blk.{l}."
    if b + "ple_key.weight" in g1.t:
        X = X + ple(X, TOKS, b)
    m, inj = gated_residual(X, b + "hc_attn")
    y = full_attn(m, b) if b + "attn_q.weight" in g1.t else deltanet(m, b)
    X = X + (inj[:, :, None] * y[:, None, :]).reshape(T, HC * H)
    m, inj = gated_residual(X, b + "hc_ffn")
    X = X + (inj[:, :, None] * moe(m, b)[:, None, :]).reshape(T, HC * H)
    np.save(f"{OUT}/x_{l}.npy", X[-1].astype(np.float32))
    print(f"layer {l} done, |x| = {np.linalg.norm(X[-1]):.3f}", flush=True)
m = gated_residual(X, "output_hc", inject=False)[-1]
logits = np.concatenate([W("output.weight", r, 16384) @ m for r in range(0, 248320, 16384)])[:248320]
np.save(f"{OUT}/logits.npy", logits.astype(np.float32))
top = np.argsort(-logits)[:5]
print("top5:", [(int(i), g1.kv["tokenizer.ggml.tokens"][i], round(float(logits[i]), 3)) for i in top])
