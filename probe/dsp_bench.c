// dsp_bench.c - CPU side: int8 matrix x vector on the cDSP (scalar and HVX) vs the CPU, with shared memory.
// usage: ./dsp_bench [rows] [K]
#include <arm_neon.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DSPRPC_CONTROL_UNSIGNED_MODULE 2
#define CDSP_DOMAIN_ID 3
#define RPCMEM_HEAP_ID_SYSTEM 25
#define RPCMEM_DEFAULT_FLAGS 1
struct remote_rpc_control_unsigned_module { int domain; int enable; };
typedef struct { void *pv; size_t len; } rbuf;
typedef union { rbuf buf; uint32_t h; uint64_t h64; uint64_t pad[2]; } remote_arg;
#define SC_MAKE(m, in, out) ((((uint32_t)(m) & 0x1f) << 24) | (((in) & 0xff) << 16) | (((out) & 0xff) << 8))

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    int rows = argc > 1 ? atoi(argv[1]) : 12288, K = argc > 2 ? atoi(argv[2]) : 2048;
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!lib) { printf("dlopen: %s\n", dlerror()); return 1; }
    int (*ctl)(uint32_t, void *, uint32_t) = (int (*)(uint32_t, void *, uint32_t))dlsym(lib, "remote_session_control");
    int (*hopen)(const char *, uint64_t *) = (int (*)(const char *, uint64_t *))dlsym(lib, "remote_handle64_open");
    int (*hinvoke)(uint64_t, uint32_t, remote_arg *) = (int (*)(uint64_t, uint32_t, remote_arg *))dlsym(lib, "remote_handle64_invoke");
    void *(*mem_alloc)(int, uint32_t, int) = (void *(*)(int, uint32_t, int))dlsym(lib, "rpcmem_alloc");
    if (!ctl || !hopen || !hinvoke || !mem_alloc) { printf("missing FastRPC symbols\n"); return 1; }
    struct remote_rpc_control_unsigned_module u = {CDSP_DOMAIN_ID, 1};
    ctl(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof u);
    uint64_t h = 0;
    int r = hopen("file:///libgalaxy_skel.so?galaxy_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h);
    if (r) { printf("open failed 0x%x\n", (unsigned)r); return 1; }
    int corner = getenv("GALAXY_CORNER") ? atoi(getenv("GALAXY_CORNER")) : 0;  // 0 none, 4 NOM, 6 TURBO
    if (corner) {
        int32_t p[3] = {corner, 0, 100}, rc = -1;  // sleep allowed, 100 us wake latency
        remote_arg a[2];
        memset(a, 0, sizeof a);
        a[0].buf.pv = p, a[0].buf.len = sizeof p;
        a[1].buf.pv = &rc, a[1].buf.len = sizeof rc;
        r = hinvoke(h, SC_MAKE(6, 1, 1), a);
        printf("power vote corner %d: call 0x%x, rc %d\n", corner, (unsigned)r, rc);
    }

    int8_t *W = mem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, rows * K);
    int8_t *x = mem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, K);
    int32_t *y = mem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, rows * 4);
    int32_t *ref = calloc(rows, 4);
    if (!W || !x || !y) { printf("rpcmem_alloc failed\n"); return 1; }
    uint32_t s = 12345;
    for (size_t i = 0; i < (size_t)rows * K; i++) s = s * 1103515245u + 12345u, W[i] = (int8_t)(s >> 16);
    for (int i = 0; i < K; i++) s = s * 1103515245u + 12345u, x[i] = (int8_t)(s >> 16);

    double t0 = now();  // CPU reference, one core, NEON dot product
    for (int it = 0; it < 10; it++)
        for (int rr = 0; rr < rows; rr++) {
            int32x4_t a = vdupq_n_s32(0);
            for (int k = 0; k < K; k += 16) a = vdotq_s32(a, vld1q_s8(W + (size_t)rr * K + k), vld1q_s8(x + k));
            ref[rr] = vaddvq_s32(a);
        }
    double cpu = (now() - t0) / 10;
    printf("matrix %d x %d int8 = %.1f MB\n", rows, K, rows * (double)K / 1e6);
    printf("CPU 1 core NEON: %.3f ms = %.1f GB/s\n", cpu * 1e3, rows * (double)K / cpu / 1e9);

    int modes[] = {1, 4, 8, 16, 32};  // 1 = HVX, n > 1 = HVX + l2fetch n rows ahead
    for (int mi = 0; mi < 5; mi++) {
        int hvx = modes[mi];
        int32_t p[3] = {rows, K, hvx};
        uint32_t st[3];
        remote_arg a[5];
        memset(a, 0, sizeof a);
        a[0].buf.pv = p, a[0].buf.len = sizeof p;
        a[1].buf.pv = W, a[1].buf.len = (size_t)rows * K;
        a[2].buf.pv = x, a[2].buf.len = K;
        a[3].buf.pv = y, a[3].buf.len = (size_t)rows * 4;
        a[4].buf.pv = st, a[4].buf.len = sizeof st;
        int n = 20;
        double best = 1e9, dsp_ms = 0;
        for (int it = 0; it < n; it++) {
            memset(y, 0, (size_t)rows * 4);
            double t = now();
            r = hinvoke(h, SC_MAKE(3, 3, 2), a);
            t = now() - t;
            if (t < best) best = t, dsp_ms = (st[0] | (uint64_t)st[1] << 32) / 1e6;  // cycles -> ms at 1 GHz, see below
        }
        int bad = 0;
        for (int i = 0; i < rows; i++) bad += y[i] != ref[i];
        printf("DSP HVX l2fetch %2d: rc 0x%x hvx_lock %d, call %.3f ms = %.1f GB/s, DSP Mcycles %.2f, wrong %d\n",
               hvx > 1 ? hvx : 0, (unsigned)r, (int)st[2], best * 1e3, rows * (double)K / best / 1e9, dsp_ms, bad);
    }

    // 1) cost of one empty call (method 2)
    {
        int32_t in[2] = {6, 7};
        uint32_t out[3];
        remote_arg a[2];
        memset(a, 0, sizeof a);
        a[0].buf.pv = in, a[0].buf.len = sizeof in;
        a[1].buf.pv = out, a[1].buf.len = sizeof out;
        double t = now();
        for (int i = 0; i < 200; i++) hinvoke(h, SC_MAKE(2, 1, 1), a);
        printf("empty call: %.1f us\n", (now() - t) / 200 * 1e6);
    }
    // 2) map W once, then pass only x and y
    int (*mmap_fn)(int, int, void *, int, size_t, int) = (int (*)(int, int, void *, int, size_t, int))dlsym(lib, "fastrpc_mmap");
    int (*to_fd)(void *) = (int (*)(void *))dlsym(lib, "rpcmem_to_fd");
    if (!mmap_fn || !to_fd) { printf("missing fastrpc_mmap / rpcmem_to_fd\n"); return 1; }
    int fd = to_fd(W);
    r = mmap_fn(CDSP_DOMAIN_ID, fd, W, 0, (size_t)rows * K, 2 /* FASTRPC_MAP_FD */);
    printf("fastrpc_mmap: %d (fd %d)\n", r, fd);
    {
        int32_t p[3] = {0, fd, rows * K}, rc = -1;
        remote_arg a[2];
        memset(a, 0, sizeof a);
        a[0].buf.pv = p, a[0].buf.len = sizeof p;
        a[1].buf.pv = &rc, a[1].buf.len = sizeof rc;
        r = hinvoke(h, SC_MAKE(4, 1, 1), a);
        printf("register on DSP: call 0x%x, HAP_mmap_get %d\n", (unsigned)r, rc);
    }
    // burn mode (energy test): ./dsp_bench rows K burn cpu|cpu4|dsp seconds -> repeat the matvec, print GB done
    if (argc > 5 && !strcmp(argv[3], "burn")) {
        const char *mode = argv[4];
        double secs = atof(argv[5]), t0b = now(), bytes = 0;
        int cpu = !strncmp(mode, "cpu", 3), nt = !strcmp(mode, "cpu4") ? 4 : !strcmp(mode, "dsp") ? 2 : 1;
        while (now() - t0b < secs) {
#pragma omp parallel for num_threads(nt)
            for (int k = 0; k < nt; k++) {
                int r0 = rows * k / nt, r1 = rows * (k + 1) / nt;
                if (cpu) {
                    for (int rr = r0; rr < r1; rr++) {
                        int32x4_t acc = vdupq_n_s32(0);
                        for (int kk = 0; kk < K; kk += 16) acc = vdotq_s32(acc, vld1q_s8(W + (size_t)rr * K + kk), vld1q_s8(x + kk));
                        y[rr] = vaddvq_s32(acc);
                    }
                } else {
                    int32_t p[5] = {0, r1 - r0, K, 4, r0};
                    uint32_t st[2];
                    int8_t xs[4096];
                    memcpy(xs, x, K);
                    remote_arg a[4];
                    memset(a, 0, sizeof a);
                    a[0].buf.pv = p, a[0].buf.len = sizeof p;
                    a[1].buf.pv = xs, a[1].buf.len = K;
                    a[2].buf.pv = y + r0, a[2].buf.len = (size_t)(r1 - r0) * 4;
                    a[3].buf.pv = st, a[3].buf.len = sizeof st;
                    hinvoke(h, SC_MAKE(5, 2, 2), a);
                }
            }
            bytes += (double)rows * K;
        }
        int bad = 0;
        for (int i = 0; i < rows; i++) bad += y[i] != ref[i];
        printf("BURN %s %.1f s %.2f GB wrong %d\n", mode, now() - t0b, bytes / 1e9, bad);
        return 0;
    }
    for (int ahead = 0; ahead <= 8; ahead += 4) {
        int32_t p[5] = {0, rows, K, ahead, 0};
        uint32_t st[2];
        int8_t xs[16384];
        memcpy(xs, x, K);
        int32_t *yy = calloc(rows, 4);
        remote_arg a[4];
        memset(a, 0, sizeof a);
        a[0].buf.pv = p, a[0].buf.len = sizeof p;
        a[1].buf.pv = xs, a[1].buf.len = K;
        a[2].buf.pv = yy, a[2].buf.len = (size_t)rows * 4;
        a[3].buf.pv = st, a[3].buf.len = sizeof st;
        double best = 1e9, mc = 0;
        for (int it = 0; it < 20; it++) {
            double t = now();
            r = hinvoke(h, SC_MAKE(5, 2, 2), a);
            t = now() - t;
            if (t < best) best = t, mc = (st[0] | (uint64_t)st[1] << 32) / 1e6;
        }
        int bad = 0;
        for (int i = 0; i < rows; i++) bad += yy[i] != ref[i];
        printf("mapped W, l2fetch %d: rc 0x%x call %.3f ms = %.1f GB/s, DSP Mcycles %.2f, wrong %d\n", ahead, (unsigned)r,
               best * 1e3, rows * (double)K / best / 1e9, mc, bad);
        free(yy);
    }
    // 3) several DSP threads: each CPU thread makes its own call on a slice of the rows
    for (int nt = 1; nt <= 6; nt += (nt < 2 ? 1 : 2)) {
        double best = 1e9;
        int bad = 0;
        for (int it = 0; it < 10; it++) {
            double t = now();
#pragma omp parallel for num_threads(nt)
            for (int k = 0; k < nt; k++) {
                int r0 = rows * k / nt, r1 = rows * (k + 1) / nt;
                int32_t p[5] = {0, r1 - r0, K, 4, r0};
                uint32_t st[2];
                int8_t xs[16384];
                memcpy(xs, x, K);
                remote_arg a[4];
                memset(a, 0, sizeof a);
                a[0].buf.pv = p, a[0].buf.len = sizeof p;
                a[1].buf.pv = xs, a[1].buf.len = K;
                a[2].buf.pv = y + r0, a[2].buf.len = (size_t)(r1 - r0) * 4;
                a[3].buf.pv = st, a[3].buf.len = sizeof st;
                hinvoke(h, SC_MAKE(5, 2, 2), a);
            }
            t = now() - t;
            if (t < best) best = t;
        }
        for (int i = 0; i < rows; i++) bad += y[i] != ref[i];
        printf("%d DSP threads: %.3f ms = %.1f GB/s, wrong %d\n", nt, best * 1e3, rows * (double)K / best / 1e9, bad);
    }
    return 0;
}
