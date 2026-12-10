// dsp_hello.c - CPU side: open an unsigned cDSP session, load libgalaxy_skel.so, call method 2 (hello).
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define DSPRPC_CONTROL_UNSIGNED_MODULE 2
#define CDSP_DOMAIN_ID 3
struct remote_rpc_control_unsigned_module { int domain; int enable; };
typedef struct { void *pv; size_t len; } rbuf;
typedef union { rbuf buf; uint32_t h; uint64_t h64; uint64_t pad[2]; } remote_arg;
#define SC_MAKE(m, in, out) ((((uint32_t)(m) & 0x1f) << 24) | (((in) & 0xff) << 16) | (((out) & 0xff) << 8))

int main(void) {
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!lib) { printf("dlopen: %s\n", dlerror()); return 1; }
    int (*ctl)(uint32_t, void *, uint32_t) = (int (*)(uint32_t, void *, uint32_t))dlsym(lib, "remote_session_control");
    int (*hopen)(const char *, uint64_t *) = (int (*)(const char *, uint64_t *))dlsym(lib, "remote_handle64_open");
    int (*hinvoke)(uint64_t, uint32_t, remote_arg *) = (int (*)(uint64_t, uint32_t, remote_arg *))dlsym(lib, "remote_handle64_invoke");
    int (*hclose)(uint64_t) = (int (*)(uint64_t))dlsym(lib, "remote_handle64_close");
    if (!ctl || !hopen || !hinvoke || !hclose) { printf("missing FastRPC symbols\n"); return 1; }
    struct remote_rpc_control_unsigned_module u = {CDSP_DOMAIN_ID, 1};
    printf("unsigned PD request: %d\n", ctl(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof u));
    uint64_t h = 0;
    int r = hopen("file:///libgalaxy_skel.so?galaxy_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h);
    printf("open: 0x%x handle 0x%llx\n", (unsigned)r, (unsigned long long)h);
    if (r) return 1;
    int32_t in[2] = {6, 7};
    uint32_t out[3] = {0};
    remote_arg args[2];
    memset(args, 0, sizeof args);
    args[0].buf.pv = in, args[0].buf.len = sizeof in;
    args[1].buf.pv = out, args[1].buf.len = sizeof out;
    r = hinvoke(h, SC_MAKE(2, 1, 1), args);
    printf("invoke: 0x%x  result %u (want 43)  dsp pcycles %llu\n", (unsigned)r, out[0],
           (unsigned long long)out[1] | ((unsigned long long)out[2] << 32));
    printf("close: 0x%x\n", (unsigned)hclose(h));
    return r || out[0] != 43;
}
