# Reference GGUF reader + dequantizer in numpy. Used to check the C engine and to compare with official HF weights.
import struct
import numpy as np

KV_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
# type: (block values, block bytes)
BLOCK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210),
         20: (32, 18), 23: (256, 136)}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Gguf:
    def __init__(self, path):
        self.path = path
        self.mm = np.memmap(path, np.uint8, "r")
        f = open(path, "rb")
        rd = lambda fmt: struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        rstr = lambda: f.read(rd("<Q")).decode("utf-8", "replace")

        def val(t):
            if t in SCALAR: return rd(SCALAR[t])
            if t == 8: return rstr()
            it, n = rd("<I"), rd("<Q")
            return [val(it) for _ in range(n)]

        assert f.read(4) == b"GGUF"
        _, nt, nkv = rd("<I"), rd("<Q"), rd("<Q")
        self.kv = {}
        for _ in range(nkv):
            k, t = rstr(), rd("<I")
            self.kv[k] = val(t)
        self.t = {}
        for _ in range(nt):
            name = rstr()
            dims = [rd("<Q") for _ in range(rd("<I"))]
            self.t[name] = (dims, rd("<I"), rd("<Q"))
        align = self.kv.get("general.alignment", 32)
        self.data = (f.tell() + align - 1) // align * align

    def raw(self, name, row0=0, nrows=None):
        dims, typ, off = self.t[name]
        ne0 = dims[0]
        rows = int(np.prod(dims[1:])) if len(dims) > 1 else 1
        nrows = rows - row0 if nrows is None else nrows
        bv, bb = BLOCK[typ]
        rb = ne0 // bv * bb
        start = self.data + off + row0 * rb
        return np.asarray(self.mm[start:start + nrows * rb]).reshape(nrows, rb), typ, ne0

    def get(self, name, row0=0, nrows=None):
        """Dequantized rows as float32 array [nrows, ne0]."""
        b, typ, ne0 = self.raw(name, row0, nrows)
        return dequant(b, typ, ne0)


def f16(b):  # uint8 [..., 2k] -> float32 [..., k]
    return np.ascontiguousarray(b).view(np.float16).astype(np.float32)


def scale_min_k4(sc):  # sc: [n, 12] uint8 -> (scales [n,8], mins [n,8])
    sc = sc.astype(np.int32)
    s = np.zeros((sc.shape[0], 8), np.int32)
    m = np.zeros_like(s)
    s[:, :4] = sc[:, 0:4] & 63
    m[:, :4] = sc[:, 4:8] & 63
    s[:, 4:] = (sc[:, 8:12] & 0xF) | ((sc[:, 0:4] >> 6) << 4)
    m[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    return s.astype(np.float32), m.astype(np.float32)


def dequant(b, typ, ne0):
    n = b.shape[0]
    if typ == 0: return np.ascontiguousarray(b).view(np.float32).reshape(n, ne0)
    if typ == 1: return f16(b).reshape(n, ne0)
    if typ == 30:
        u = np.ascontiguousarray(b).view(np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(n, ne0)
    bv, bb = BLOCK[typ]
    blk = b.reshape(-1, bb)  # all blocks
    if typ == 8:
        d = f16(blk[:, 0:2])
        q = blk[:, 2:].view(np.int8).astype(np.float32)
        y = d * q
    elif typ == 20:
        d = f16(blk[:, 0:2])
        qs = blk[:, 2:18]
        y = d * np.concatenate([KV_IQ4NL[qs & 0xF], KV_IQ4NL[qs >> 4]], axis=1)
    elif typ == 23:
        d = f16(blk[:, 0:2])
        sh = np.ascontiguousarray(blk[:, 2:4]).view(np.uint16).astype(np.int32)  # [nb,1]
        sl = blk[:, 4:8].astype(np.int32)
        qs = blk[:, 8:136].reshape(-1, 8, 16)
        ib = np.arange(8)
        ls = ((sl[:, ib // 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)
        dl = (d * (ls - 32))[:, :, None]  # [nb,8,1]
        y = (dl * np.concatenate([KV_IQ4NL[qs & 0xF], KV_IQ4NL[qs >> 4]], axis=2)).reshape(-1, 256)
    elif typ in (12, 13):
        d = f16(blk[:, 0:2])
        dmin = f16(blk[:, 2:4])
        s, m = scale_min_k4(blk[:, 4:16])
        if typ == 12:
            ql = blk[:, 16:144].reshape(-1, 4, 32).astype(np.int32)
            hi = np.zeros_like(ql)
            hi2 = hi
        else:
            qh = blk[:, 16:48].astype(np.int32)  # [nb,32]
            ql = blk[:, 48:176].reshape(-1, 4, 32).astype(np.int32)
            j = np.arange(4)[None, :, None]
            hi = ((qh[:, None, :] >> (2 * j)) & 1) * 16
            hi2 = ((qh[:, None, :] >> (2 * j + 1)) & 1) * 16
        lo = (ql & 0xF) + hi  # [nb,4,32] sub-block 2j
        up = (ql >> 4) + hi2  # sub-block 2j+1
        q = np.stack([lo, up], axis=2).reshape(-1, 8, 32).astype(np.float32)
        y = (d[:, :, None] * s[:, :, None] * q - dmin[:, :, None] * m[:, :, None]).reshape(-1, 256)
    elif typ == 14:
        ql = blk[:, 0:128].reshape(-1, 2, 64).astype(np.int32)
        qh = blk[:, 128:192].reshape(-1, 2, 32).astype(np.int32)
        sc = blk[:, 192:208].view(np.int8).astype(np.float32).reshape(-1, 2, 8)
        d = f16(blk[:, 208:210])[:, :, None]  # [nb,1,1]
        q1 = (ql[:, :, :32] & 0xF) | (((qh >> 0) & 3) << 4)
        q2 = (ql[:, :, 32:] & 0xF) | (((qh >> 2) & 3) << 4)
        q3 = (ql[:, :, :32] >> 4) | (((qh >> 4) & 3) << 4)
        q4 = (ql[:, :, 32:] >> 4) | (((qh >> 6) & 3) << 4)
        q = np.stack([q1, q2, q3, q4], axis=2).astype(np.float32) - 32  # [nb,2,4,32]
        is_ = np.arange(32) // 16  # sub-scale index inside each 32
        scl = np.stack([sc[:, :, is_ + 2 * k] for k in range(4)], axis=2)  # [nb,2,4,32]
        y = (d[:, :, :, None] * scl * q).reshape(-1, 256)
    else:
        raise ValueError(f"type {typ}")
    return y.reshape(n, ne0).astype(np.float32)
