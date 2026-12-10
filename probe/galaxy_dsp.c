// galaxy_dsp.c - code that runs on the Hexagon cDSP (unsigned protection domain).
// Built with Qualcomm's open-source Hexagon clang (no Hexagon SDK), see build_dsp.sh. FastRPC loads it from
// "file:///libgalaxy_skel.so?galaxy_skel_handle_invoke&_modver=1.0&_dom=cdsp" and calls
// galaxy_skel_handle_invoke(handle, sc, args) for every call. Calling rules (from the open-source
// quic/fastrpc mod_table.c): method 0 = open (in: int32 name length, name; out: handle in args[2]),
// method 1 = close (in: handle in args[0]), methods >= 2 are ours.
// sc packs: method << 24 | input buffers << 16 | output buffers << 8 | in handles << 4 | out handles.
#include <stddef.h>
#include <stdint.h>

typedef struct { void *pv; uint32_t len; } rbuf;  // 32-bit pointers on the DSP
typedef union { rbuf buf; uint32_t h; uint64_t h64; } remote_arg;

#define SC_METHOD(sc) (((sc) >> 24) & 0x1f)
#define SC_IN(sc) (((sc) >> 16) & 0xff)
#define SC_OUT(sc) (((sc) >> 8) & 0xff)

// HVX: 128-byte vectors. Clang builtins, no SDK headers.
typedef int32_t HVX_Vector __attribute__((__vector_size__(128))) __attribute__((aligned(128)));
#define vrmpy_acc(acc, a, b) __builtin_HEXAGON_V6_vrmpybv_acc_128B(acc, a, b)  // acc.w[i] += sum of 4 int8*int8
#define vzero() __builtin_HEXAGON_V6_vd0_128B()

// QuRT (the DSP's OS) gives a thread an HVX unit with qurt_hvx_lock; resolved when the DSP loads this library.
extern int qurt_hvx_lock(int mode);  // mode 1 = 128-byte vectors
extern int qurt_hvx_unlock(void);

static inline uint64_t pcycles(void) {  // user cycle counter (pcyclelo/hi are privileged and crash)
    uint32_t lo, hi;
    __asm__ volatile("%0 = upcyclelo; %1 = upcyclehi" : "=r"(lo), "=r"(hi));
    return ((uint64_t)hi << 32) | lo;
}

// y[r] = sum_k W[r*K + k] * x[k], int8 inputs, int32 outputs. Scalar version (reference on the DSP).
static void mv_scalar(const int8_t *W, const int8_t *x, int32_t *y, int rows, int K) {
    for (int r = 0; r < rows; r++) {
        int32_t s = 0;
        for (int k = 0; k < K; k++) s += W[(size_t)r * K + k] * x[k];
        y[r] = s;
    }
}

// HVX version: K multiple of 128, W and x 128-byte aligned.
static void mv_hvx(const int8_t *W, const int8_t *x, int32_t *y, int rows, int K, int l2_ahead) {
    const HVX_Vector *xv = (const HVX_Vector *)x;
    int nv = K / 128;
    HVX_Vector acc;
    int32_t lanes[32] __attribute__((aligned(128)));
    for (int r = 0; r < rows; r++) {
        const HVX_Vector *wv = (const HVX_Vector *)(W + (size_t)r * K);
        if (l2_ahead && (r % l2_ahead) == 0 && r + l2_ahead < rows) {  // pre-load the next block of rows into L2
            uint64_t desc = ((uint64_t)K << 32) | ((uint32_t)K << 16) | (uint32_t)l2_ahead;  // stride | width | height
            __asm__ volatile("l2fetch(%0, %1)" ::"r"(W + (size_t)(r + l2_ahead) * K), "r"(desc));
        }
        acc = vzero();
        for (int i = 0; i < nv; i++) acc = vrmpy_acc(acc, wv[i], xv[i]);
        *(HVX_Vector *)lanes = acc;
        int32_t s = 0;
        for (int i = 0; i < 32; i++) s += lanes[i];
        y[r] = s;
    }
}

// Buffers the CPU mapped once with fastrpc_mmap(FASTRPC_MAP_FD); the DSP finds them by file descriptor.
extern int HAP_mmap_get(int fd, void **vaddr, uint64_t *paddr);
#include "HAP_power.h"  // structs only, from the public Hexagon SDK headers (no SDK library is linked)
#define MAX_MAPS 64
static const int8_t *maps[MAX_MAPS];
static uint32_t map_len[MAX_MAPS];

// Q8_0 matvec on repacked weights (see engine.c dsp_upload): per row K int8 values (row stride K, 128-aligned)
// and K/32 float scales. x arrives the same way: K int8 + K/32 float scales (one per 32 values).
// y[r] = sum over blocks b of (wd[r][b] * xd[b]) * sum_{i in b} w[r][i] * x[i]
static int8_t xbuf[4][8192] __attribute__((aligned(128)));  // one per parallel call (index from the CPU)

static void q8_rows(const int8_t *V, const float *S, const int8_t *x, const float *xd, float *y, int rows, int K) {
    const HVX_Vector *xv = (const HVX_Vector *)x;
    int nv = K / 128, nb = K / 32;
    int32_t lanes[32] __attribute__((aligned(128)));
    for (int r = 0; r < rows; r++) {
        const HVX_Vector *wv = (const HVX_Vector *)(V + (size_t)r * K);
        const float *wd = S + (size_t)r * nb;
        if ((r & 3) == 0 && r + 4 < rows) {  // pre-load the next 4 rows of values into L2
            uint64_t desc = ((uint64_t)K << 32) | ((uint32_t)K << 16) | 4u;
            __asm__ volatile("l2fetch(%0, %1)" ::"r"(V + (size_t)(r + 4) * K), "r"(desc));
        }
        float acc = 0.0f;
        for (int i = 0; i < nv; i++) {
            *(HVX_Vector *)lanes = __builtin_HEXAGON_V6_vrmpybv_128B(wv[i], xv[i]);  // 32 lanes, 8 per block
            for (int j = 0; j < 4; j++) {
                const int32_t *l = lanes + 8 * j;
                int32_t s = l[0] + l[1] + l[2] + l[3] + l[4] + l[5] + l[6] + l[7];
                int b = 4 * i + j;
                acc += wd[b] * xd[b] * (float)s;
            }
        }
        y[r] = acc;
    }
}

// Q8_0 matvec, row-group layout (see engine.c dsp_upload). Rows come in groups of 32 (padded). For group g:
//   values: K/4 vectors of 128 bytes; vector j holds, for each of the 32 rows, weights k = 4j..4j+3 stored as
//           unsigned (w + 128), so lane l of vrmpy(V, x4) = row l's dot product over those 4 k;
//   scales: K/32 vectors of 32 floats, vector b = the 32 rows' scales of block b.
// Per block: int32 lanes -= 128 * sum(x of the block); then acc_f += float(lanes) * wscale_vec * xscale.
typedef int32_t HVX_UVector __attribute__((__vector_size__(128))) __attribute__((aligned(4)));  // unaligned store
#define V(x) ((HVX_Vector)(x))
static inline HVX_Vector splatw(int32_t v) { return __builtin_HEXAGON_V6_lvsplatw_128B(v); }
static inline HVX_Vector splatf(float f) { union { float f; int32_t i; } u = {f}; return splatw(u.i); }

static void q8g_rows(const uint8_t *V, const float *S, const int8_t *x, const float *xd, float *y, int groups, int K) {
    int nb = K / 32;
    int32_t xs128[256];  // 128 * sum of x per block
    for (int b = 0; b < nb; b++) {
        int s = 0;
        for (int i = 0; i < 32; i++) s += x[b * 32 + i];
        xs128[b] = 128 * s;
    }
    const int32_t *x4 = (const int32_t *)x;  // x as 4-byte words, k = 4j..4j+3
    for (int g = 0; g < groups; g++) {
        const HVX_Vector *wv = (const HVX_Vector *)(V + (size_t)g * 32 * K);
        const HVX_Vector *sv = (const HVX_Vector *)(S + (size_t)g * 32 * nb);
        if (g + 1 < groups) {  // pre-load the next group (32*K bytes as 32 rows of K)
            uint64_t desc = ((uint64_t)K << 32) | ((uint32_t)K << 16) | 32u;
            __asm__ volatile("l2fetch(%0, %1)" ::"r"(V + (size_t)(g + 1) * 32 * K), "r"(desc));
        }
        HVX_Vector acc = splatw(0);  // 32 float lanes (as bits)
        for (int b = 0; b < nb; b++) {
            HVX_Vector s = splatw(-xs128[b]);
            for (int j = 0; j < 8; j++) s = __builtin_HEXAGON_V6_vrmpybus_acc_128B(s, wv[b * 8 + j], x4[b * 8 + j]);
            HVX_Vector f = __builtin_HEXAGON_V6_vconv_sf_w_128B(s);
            f = __builtin_HEXAGON_V6_vmpy_sf_sf_128B(f, sv[b]);
            f = __builtin_HEXAGON_V6_vmpy_sf_sf_128B(f, splatf(xd[b]));
            acc = __builtin_HEXAGON_V6_vadd_sf_sf_128B(acc, f);
        }
        *(HVX_UVector *)(y + (size_t)g * 32) = acc;
    }
}

static int power_ctx;  // identifies our power client

static void zero(void *p, unsigned n) { for (unsigned i = 0; i < n; i++) ((volatile char *)p)[i] = 0; }

// Votes for a fixed DSP core + bus voltage corner (corner 0 = give the vote back to DCVS). The firmware still
// enforces its own limits and thermal protection; the vote ends when this process ends.
static int power_vote(int corner, int sleep_disable, int latency_us) {
    HAP_power_request_t r;
    int rc;
    zero(&r, sizeof r);
    r.type = HAP_power_set_apptype;
    r.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if ((rc = HAP_power_set(&power_ctx, &r))) return 100 + rc;
    zero(&r, sizeof r);
    r.type = HAP_power_set_DCVS_v3;
    r.dcvs_v3.set_dcvs_enable = TRUE;
    r.dcvs_v3.dcvs_enable = corner == 0;
    r.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    if (corner) {  // at least 'corner', up to the maximum the firmware allows
        r.dcvs_v3.set_core_params = TRUE;
        r.dcvs_v3.core_params.min_corner = r.dcvs_v3.core_params.target_corner = corner;
        r.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.set_bus_params = TRUE;
        r.dcvs_v3.bus_params.min_corner = r.dcvs_v3.bus_params.target_corner = corner;
        r.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    }
    r.dcvs_v3.set_latency = TRUE;
    r.dcvs_v3.latency = latency_us > 0 ? latency_us : 65535;
    r.dcvs_v3.set_sleep_disable = TRUE;
    r.dcvs_v3.sleep_disable = sleep_disable;
    if ((rc = HAP_power_set(&power_ctx, &r))) return 200 + rc;
    zero(&r, sizeof r);
    r.type = HAP_power_set_HVX;
    r.hvx.power_up = corner != 0;
    if ((rc = HAP_power_set(&power_ctx, &r))) return 300 + rc;
    return 0;
}

__attribute__((visibility("default"))) int galaxy_skel_handle_invoke(uint64_t handle, uint32_t sc, remote_arg *pra) {
    (void)handle;
    switch (SC_METHOD(sc)) {
    case 0:  // open
        pra[2].h64 = 0x6a1a;  // any nonzero value; we keep no per-handle state yet
        return 0;
    case 1:  // close
        return 0;
    case 2: {  // hello: in {int32 a, int32 b} -> out {a*b+1, cycles low, cycles high}
        if (SC_IN(sc) != 1 || SC_OUT(sc) != 1 || pra[0].buf.len < 8 || pra[1].buf.len < 12) return 3;
        const int32_t *in = (const int32_t *)pra[0].buf.pv;
        uint32_t *out = (uint32_t *)pra[1].buf.pv;
        uint64_t c = pcycles();
        out[0] = (uint32_t)(in[0] * in[1] + 1);
        out[1] = (uint32_t)c;
        out[2] = (uint32_t)(c >> 32);
        return 0;
    }
    case 3: {  // int8 matvec: in {int32 rows, K, use_hvx}, W, x -> out y[rows], {uint64 cycles, int32 hvx_lock_rc}
        if (SC_IN(sc) != 3 || SC_OUT(sc) != 2 || pra[0].buf.len < 12) return 3;
        const int32_t *p = (const int32_t *)pra[0].buf.pv;
        int rows = p[0], K = p[1], hvx = p[2];
        if (rows <= 0 || K <= 0 || K % 128 || pra[1].buf.len < (uint32_t)(rows * K) || pra[2].buf.len < (uint32_t)K ||
            pra[3].buf.len < (uint32_t)(rows * 4) || pra[4].buf.len < 12)
            return 4;
        const int8_t *W = (const int8_t *)pra[1].buf.pv, *x = (const int8_t *)pra[2].buf.pv;
        int32_t *y = (int32_t *)pra[3].buf.pv;
        int32_t lock_rc = 0;
        uint64_t c0 = pcycles();
        if (hvx) {
            if (((uintptr_t)W | (uintptr_t)x) & 127) return 5;
            lock_rc = qurt_hvx_lock(1);
            if (lock_rc == 0) mv_hvx(W, x, y, rows, K, hvx > 1 ? hvx : 0), qurt_hvx_unlock();  // hvx > 1: l2fetch rows ahead
        } else {
            mv_scalar(W, x, y, rows, K);
        }
        uint64_t c = pcycles() - c0;
        uint32_t *st = (uint32_t *)pra[4].buf.pv;
        st[0] = (uint32_t)c, st[1] = (uint32_t)(c >> 32), st[2] = (uint32_t)lock_rc;
        return 0;
    }
    case 6: {  // power vote: in {corner (HAP_DCVS_VCORNER_*, 0 = release), sleep_disable, latency us} -> out {rc}
        if (SC_IN(sc) != 1 || SC_OUT(sc) != 1 || pra[0].buf.len < 12 || pra[1].buf.len < 4) return 3;
        const int32_t *p = (const int32_t *)pra[0].buf.pv;
        *(int32_t *)pra[1].buf.pv = power_vote(p[0], p[1], p[2]);
        return 0;
    }
    case 7: {  // Q8 matvec: in {slot, off_v, off_s, rows, K, buf}, xq int8[K], xd float[K/32] -> out y float[rows]
        if (SC_IN(sc) != 3 || SC_OUT(sc) != 1 || pra[0].buf.len < 24) return 3;
        const int32_t *p = (const int32_t *)pra[0].buf.pv;
        int slot = p[0], rows = p[3], K = p[4], bi = p[5];
        uint32_t off_v = (uint32_t)p[1], off_s = (uint32_t)p[2];
        if (slot < 0 || slot >= MAX_MAPS || !maps[slot] || rows <= 0 || K <= 0 || K % 128 || K > 8192 || bi < 0 || bi > 3 ||
            (off_v & 127) || (off_s & 3) || (uint64_t)off_v + (uint64_t)rows * K > map_len[slot] ||
            (uint64_t)off_s + (uint64_t)rows * (K / 32) * 4 > map_len[slot] || pra[1].buf.len < (uint32_t)K ||
            pra[2].buf.len < (uint32_t)(K / 32) * 4 || pra[3].buf.len < (uint32_t)rows * 4)
            return 4;
        const int8_t *xs = (const int8_t *)pra[1].buf.pv;
        for (int i = 0; i < K; i++) xbuf[bi][i] = xs[i];
        if (qurt_hvx_lock(1) != 0) return 6;
        q8_rows(maps[slot] + off_v, (const float *)(maps[slot] + off_s), xbuf[bi], (const float *)pra[2].buf.pv,
                (float *)pra[3].buf.pv, rows, K);
        qurt_hvx_unlock();
        return 0;
    }
    case 8: {  // Q8 matvec, row-group layout: in {slot, off_v, off_s, groups, K, buf}, xq int8[K], xd float[K/32]
               // -> out y float[groups * 32]
        if (SC_IN(sc) != 3 || SC_OUT(sc) != 1 || pra[0].buf.len < 24) return 3;
        const int32_t *p = (const int32_t *)pra[0].buf.pv;
        int slot = p[0], groups = p[3], K = p[4], bi = p[5];
        uint32_t off_v = (uint32_t)p[1], off_s = (uint32_t)p[2];
        if (slot < 0 || slot >= MAX_MAPS || !maps[slot] || groups <= 0 || K <= 0 || K % 128 || K > 8192 || bi < 0 || bi > 3 ||
            (off_v & 127) || (off_s & 127) || (uint64_t)off_v + (uint64_t)groups * 32 * K > map_len[slot] ||
            (uint64_t)off_s + (uint64_t)groups * 32 * (K / 32) * 4 > map_len[slot] || pra[1].buf.len < (uint32_t)K ||
            pra[2].buf.len < (uint32_t)(K / 32) * 4 || pra[3].buf.len < (uint32_t)groups * 128)
            return 4;
        const int8_t *xs = (const int8_t *)pra[1].buf.pv;
        for (int i = 0; i < K; i++) xbuf[bi][i] = xs[i];
        if (qurt_hvx_lock(1) != 0) return 6;
        q8g_rows((const uint8_t *)maps[slot] + off_v, (const float *)(maps[slot] + off_s), xbuf[bi], (const float *)pra[2].buf.pv,
                 (float *)pra[3].buf.pv, groups, K);
        qurt_hvx_unlock();
        return 0;
    }
    case 4: {  // register a mapped buffer: in {int32 slot, fd, length} -> out {int32 rc}
        if (SC_IN(sc) != 1 || SC_OUT(sc) != 1 || pra[0].buf.len < 12 || pra[1].buf.len < 4) return 3;
        const int32_t *p = (const int32_t *)pra[0].buf.pv;
        if (p[0] < 0 || p[0] >= MAX_MAPS) return 4;
        void *va = 0;
        uint64_t pa = 0;
        int rc = HAP_mmap_get(p[1], &va, &pa);
        if (rc == 0) maps[p[0]] = (const int8_t *)va, map_len[p[0]] = (uint32_t)p[2];
        *(int32_t *)pra[1].buf.pv = rc;
        return 0;
    }
    case 5: {  // int8 matvec on rows row0.. of a registered matrix: in {slot, rows, K, l2_ahead, row0}, x -> out y, {cycles}
        if (SC_IN(sc) != 2 || SC_OUT(sc) != 2 || pra[0].buf.len < 20) return 3;
        const int32_t *p = (const int32_t *)pra[0].buf.pv;
        int slot = p[0], rows = p[1], K = p[2], ahead = p[3], row0 = p[4];
        if (slot < 0 || slot >= MAX_MAPS || !maps[slot] || rows <= 0 || K <= 0 || K % 128 ||
            row0 < 0 || (uint64_t)(row0 + rows) * K > map_len[slot] || pra[1].buf.len < (uint32_t)K || pra[2].buf.len < (uint32_t)rows * 4 ||
            pra[3].buf.len < 8)
            return 4;
        int8_t xa[4096] __attribute__((aligned(128)));  // x copied to aligned memory; per call (calls run in parallel),
                                                        // small: FastRPC DSP threads have 16 KB stacks
        if (K > (int)sizeof xa) return 4;
        const int8_t *xs = (const int8_t *)pra[1].buf.pv;
        for (int i = 0; i < K; i++) xa[i] = xs[i];
        uint64_t c0 = pcycles();
        if (qurt_hvx_lock(1) != 0) return 6;
        mv_hvx(maps[slot] + (size_t)row0 * K, xa, (int32_t *)pra[2].buf.pv, rows, K, ahead);
        qurt_hvx_unlock();
        uint64_t c = pcycles() - c0;
        uint32_t *st = (uint32_t *)pra[3].buf.pv;
        st[0] = (uint32_t)c, st[1] = (uint32_t)(c >> 32);
        return 0;
    }
    }
    return 1;
}
