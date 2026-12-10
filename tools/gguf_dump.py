# Reference GGUF header dump (stdlib only). Used to check engine.c's GGUF reader.
# usage: python gguf_dump.py file.gguf [--tensors]
import struct, sys

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def main(path, show_tensors):
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    rstr = lambda: f.read(rd("<Q")).decode("utf-8", "replace")

    def val(t):
        if t in SCALAR: return rd(SCALAR[t])
        if t == 8: return rstr()
        if t == 9:
            it, n = rd("<I"), rd("<Q")
            return [val(it) for _ in range(n)]
        raise ValueError(f"bad type {t}")

    assert f.read(4) == b"GGUF"
    ver, nt, nkv = rd("<I"), rd("<Q"), rd("<Q")
    print(f"version {ver} tensors {nt} kv {nkv}")
    for _ in range(nkv):
        k, t = rstr(), rd("<I")
        v = val(t)
        s = f"[array n={len(v)} first={v[:3]!r}]" if isinstance(v, list) else repr(v)
        print(f"kv {k} = {s[:160]}")
    for _ in range(nt):
        name = rstr()
        dims = [rd("<Q") for _ in range(rd("<I"))]
        typ, off = rd("<I"), rd("<Q")
        if show_tensors: print(f"tensor {name} {dims} type={typ} off={off}")
    print(f"header_end {f.tell()}")


sys.stdout.reconfigure(encoding="utf-8")
main(sys.argv[1], "--tensors" in sys.argv)
