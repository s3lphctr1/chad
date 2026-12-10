# Fetch single official Qwen4 tensors (bf16 safetensors) by HTTP range request, cached as .npy.
import json, os, struct, subprocess
import numpy as np

REPO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "ref", "hf_cache")
INDEX = os.path.join(HERE, "..", "qwen4", "model.safetensors.index.json")
_hdr = {}


def _range(url, a, b):
    out = subprocess.run(["curl.exe", "-s", "-f", "-L", "-r", f"{a}-{b}", url], capture_output=True, check=True).stdout
    assert len(out) == b - a + 1, (url, a, b, len(out))
    return out


def header(shard):
    if shard not in _hdr:
        n = struct.unpack("<Q", _range(REPO + shard, 0, 7))[0]
        _hdr[shard] = (json.loads(_range(REPO + shard, 8, 8 + n - 1)), 8 + n)
    return _hdr[shard]


def get(name, r0=0, n=None):
    """Tensor as float32; with n: only rows [r0, r0+n) of the first dimension."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name + ("" if n is None else f"@{r0}+{n}") + ".npy")
    if os.path.exists(path): return np.load(path)
    shard = json.load(open(INDEX))["weight_map"][name]
    h, base = header(shard)
    info = h[name]
    a, b = info["data_offsets"]
    dt = info["dtype"]
    shape = list(info["shape"])
    if n is not None:
        row = (b - a) // shape[0]
        a, b, shape[0] = a + r0 * row, a + (r0 + n) * row, n
    info = dict(info, shape=shape)
    raw = _range(REPO + shard, base + a, base + b - 1)
    if dt == "BF16":
        x = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif dt == "F32":
        x = np.frombuffer(raw, np.float32)
    elif dt == "I64":
        x = np.frombuffer(raw, np.int64)
    else:
        raise ValueError(dt)
    x = x.reshape(info["shape"])
    np.save(path, x)
    return x
