// engine.c - Galaxy engine, stage 1: dense Llama-style transformer, fp32, CPU.
// Model format: llama2.c checkpoint (7-int header + fp32 weights). Tokenizer: tokenizer.bin.
// Build (PC, Android NDK r27c in tools\, args quoted for PowerShell):
//   tools\android-ndk-r27c\toolchains\llvm\prebuilt\windows-x86_64\bin\clang.exe '--target=aarch64-linux-android29'
//     -O3 '-march=armv8.2-a+dotprod' -fopenmp -static-openmp engine.c -o engine -lm
// Then: adb push engine /data/local/tmp/galaxy/  (run there via adb shell)
// Run:
//   ./engine stories15M.bin tokenizer.bin -t 0 -n 256 -i "Once upon a time"
//   ./engine --selftest tokenizer.bin
#include <assert.h>
#include <ctype.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <dlfcn.h>
#include <omp.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#include "unicats.h"

// ---------------------------------------------------------------- model

typedef struct { int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len; } Config;

typedef struct {
    float *tok_emb, *rms_att, *wq, *wk, *wv, *wo, *rms_ffn, *w1, *w2, *w3, *rms_final, *wcls;
} Weights;

typedef struct {
    float *x, *xb, *xb2, *hb, *hb2, *q, *att, *logits, *key_cache, *value_cache;
} State;

typedef struct {
    Config c;
    Weights w;
    State s;
    void *map;
    size_t map_size;
} Model;

static _Noreturn void die(const char *msg) { fprintf(stderr, "error: %s\n", msg); exit(1); }

static void *xcalloc(size_t n, size_t size) {
    void *p = calloc(n, size);
    if (!p) die("out of memory");
    return p;
}

static void model_load(Model *m, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die("cannot open model file");
    m->map_size = (size_t)lseek(fd, 0, SEEK_END);
    if (m->map_size < sizeof(Config)) die("model file too small");
    m->map = mmap(NULL, m->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->map == MAP_FAILED) die("mmap failed");

    Config *c = &m->c;
    memcpy(c, m->map, sizeof(Config));
    int shared = c->vocab_size > 0;  // negative vocab_size = separate classifier
    c->vocab_size = abs(c->vocab_size);
    if (c->dim <= 0 || c->hidden_dim <= 0 || c->n_layers <= 0 || c->n_heads <= 0 || c->n_kv_heads <= 0 ||
        c->vocab_size <= 0 || c->seq_len <= 0 || c->dim % c->n_heads || c->n_heads % c->n_kv_heads)
        die("bad model header");

    size_t L = c->n_layers, dim = c->dim, hid = c->hidden_dim, hs = dim / c->n_heads;
    size_t kv_dim = hs * c->n_kv_heads;
    float *p = (float *)((char *)m->map + sizeof(Config));
    float *start = p;
    Weights *w = &m->w;
    w->tok_emb = p;   p += (size_t)c->vocab_size * dim;
    w->rms_att = p;   p += L * dim;
    w->wq = p;        p += L * dim * dim;
    w->wk = p;        p += L * dim * kv_dim;
    w->wv = p;        p += L * dim * kv_dim;
    w->wo = p;        p += L * dim * dim;
    w->rms_ffn = p;   p += L * dim;
    w->w1 = p;        p += L * dim * hid;
    w->w2 = p;        p += L * hid * dim;
    w->w3 = p;        p += L * dim * hid;
    w->rms_final = p; p += dim;
    p += (size_t)c->seq_len * hs;  // stored RoPE tables (real + imag): we compute RoPE ourselves
    w->wcls = shared ? w->tok_emb : p;
    if (!shared) p += (size_t)c->vocab_size * dim;
    if (sizeof(Config) + (size_t)(p - start) * sizeof(float) > m->map_size) die("model file truncated");

    State *s = &m->s;
    s->x = xcalloc(dim, sizeof(float));
    s->xb = xcalloc(dim, sizeof(float));
    s->xb2 = xcalloc(dim, sizeof(float));
    s->hb = xcalloc(hid, sizeof(float));
    s->hb2 = xcalloc(hid, sizeof(float));
    s->q = xcalloc(dim, sizeof(float));
    s->att = xcalloc((size_t)c->n_heads * c->seq_len, sizeof(float));
    s->logits = xcalloc(c->vocab_size, sizeof(float));
    s->key_cache = xcalloc(L * c->seq_len * kv_dim, sizeof(float));
    s->value_cache = xcalloc(L * c->seq_len * kv_dim, sizeof(float));
}

// ---------------------------------------------------------------- math

static float dot(const float *a, const float *b, int n) {
    int i = 0;
    float sum = 0.0f;
#ifdef __ARM_NEON
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#endif
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

// out[d] = W[d][n] @ x[n]
static void matmul(float *out, const float *x, const float *w, int n, int d) {
#pragma omp parallel for
    for (int i = 0; i < d; i++) out[i] = dot(w + (size_t)i * n, x, n);
}

static void rmsnorm(float *out, const float *x, const float *w, int n) {
    float ss = dot(x, x, n) / n + 1e-5f;
    ss = 1.0f / sqrtf(ss);
    for (int i = 0; i < n; i++) out[i] = w[i] * (ss * x[i]);
}

static void softmax(float *x, int n) {
    float max = x[0];
    for (int i = 1; i < n; i++) if (x[i] > max) max = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - max); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

// Rotate pairs (v[i], v[i+1]) by angle pos * 10000^(-(i % hs) / hs).
static void rope(float *v, int n, int hs, int pos) {
    for (int i = 0; i < n; i += 2) {
        float freq = 1.0f / powf(10000.0f, (float)(i % hs) / (float)hs);
        float a = pos * freq, cr = cosf(a), ci = sinf(a);
        float v0 = v[i], v1 = v[i + 1];
        v[i] = v0 * cr - v1 * ci;
        v[i + 1] = v0 * ci + v1 * cr;
    }
}

// ---------------------------------------------------------------- forward

static float *forward(Model *m, int token, int pos) {
    Config *c = &m->c;
    Weights *w = &m->w;
    State *s = &m->s;
    int dim = c->dim, hid = c->hidden_dim, hs = dim / c->n_heads;
    int kv_dim = hs * c->n_kv_heads, kv_mul = c->n_heads / c->n_kv_heads;

    memcpy(s->x, w->tok_emb + (size_t)token * dim, dim * sizeof(float));

    for (size_t l = 0; l < (size_t)c->n_layers; l++) {
        size_t loff = l * c->seq_len * kv_dim;
        float *k = s->key_cache + loff + (size_t)pos * kv_dim;
        float *v = s->value_cache + loff + (size_t)pos * kv_dim;

        // attention
        rmsnorm(s->xb, s->x, w->rms_att + l * dim, dim);
        matmul(s->q, s->xb, w->wq + l * dim * dim, dim, dim);
        matmul(k, s->xb, w->wk + l * dim * kv_dim, dim, kv_dim);
        matmul(v, s->xb, w->wv + l * dim * kv_dim, dim, kv_dim);
        rope(s->q, dim, hs, pos);
        rope(k, kv_dim, hs, pos);

        float scale = 1.0f / sqrtf((float)hs);
#pragma omp parallel for
        for (int h = 0; h < c->n_heads; h++) {
            float *q = s->q + h * hs;
            float *att = s->att + (size_t)h * c->seq_len;
            size_t hoff = (size_t)(h / kv_mul) * hs;
            for (int t = 0; t <= pos; t++)
                att[t] = dot(q, s->key_cache + loff + (size_t)t * kv_dim + hoff, hs) * scale;
            softmax(att, pos + 1);
            float *out = s->xb + h * hs;
            memset(out, 0, hs * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                const float *vt = s->value_cache + loff + (size_t)t * kv_dim + hoff;
                for (int i = 0; i < hs; i++) out[i] += att[t] * vt[i];
            }
        }
        matmul(s->xb2, s->xb, w->wo + l * dim * dim, dim, dim);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb2[i];

        // SwiGLU feed-forward
        rmsnorm(s->xb, s->x, w->rms_ffn + l * dim, dim);
        matmul(s->hb, s->xb, w->w1 + l * dim * hid, dim, hid);
        matmul(s->hb2, s->xb, w->w3 + l * dim * hid, dim, hid);
        for (int i = 0; i < hid; i++) {
            float g = s->hb[i];
            s->hb[i] = g / (1.0f + expf(-g)) * s->hb2[i];
        }
        matmul(s->xb, s->hb, w->w2 + l * hid * dim, hid, dim);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb[i];
    }

    rmsnorm(s->x, s->x, w->rms_final, dim);
    matmul(s->logits, s->x, w->wcls, dim, c->vocab_size);
    return s->logits;
}

// ---------------------------------------------------------------- tokenizer (sentencepiece-style BPE)

typedef struct { const char *str; int id; } TokIdx;

typedef struct {
    char **vocab;
    float *scores;
    TokIdx *sorted;
    int n, max_len;
    unsigned char byte_pieces[512];
} Tokenizer;

static int cmp_tok(const void *a, const void *b) {
    return strcmp(((const TokIdx *)a)->str, ((const TokIdx *)b)->str);
}

static void tokenizer_load(Tokenizer *t, const char *path, int vocab_size) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open tokenizer file");
    t->n = vocab_size;
    t->vocab = xcalloc(vocab_size, sizeof(char *));
    t->scores = xcalloc(vocab_size, sizeof(float));
    t->sorted = xcalloc(vocab_size, sizeof(TokIdx));
    if (fread(&t->max_len, sizeof(int), 1, f) != 1 || t->max_len <= 0) die("bad tokenizer header");
    for (int i = 0; i < vocab_size; i++) {
        int len;
        if (fread(&t->scores[i], sizeof(float), 1, f) != 1 || fread(&len, sizeof(int), 1, f) != 1 ||
            len < 0 || len > t->max_len)
            die("bad tokenizer entry");
        t->vocab[i] = xcalloc(len + 1, 1);
        if (len && fread(t->vocab[i], 1, len, f) != (size_t)len) die("tokenizer truncated");
        t->sorted[i] = (TokIdx){t->vocab[i], i};
    }
    fclose(f);
    qsort(t->sorted, vocab_size, sizeof(TokIdx), cmp_tok);
    for (int i = 0; i < 256; i++) { t->byte_pieces[i * 2] = (unsigned char)i; t->byte_pieces[i * 2 + 1] = 0; }
}

static int lookup(const Tokenizer *t, const char *s) {
    TokIdx key = {s, 0};
    TokIdx *r = bsearch(&key, t->sorted, t->n, sizeof(TokIdx), cmp_tok);
    return r ? r->id : -1;
}

// Writes BOS + tokens into out (room for strlen(text) + 3). Returns count.
static int encode(const Tokenizer *t, const char *text, int *out) {
    size_t cap = (size_t)t->max_len * 2 + 3;
    char *buf = xcalloc(cap, 1);
    size_t len = 0;
    int n = 0;
    out[n++] = 1;  // BOS
    if (text[0]) {
        int sp = lookup(t, " ");  // sentencepiece dummy prefix
        if (sp >= 0) out[n++] = sp;
    }
    // one token per UTF-8 code point; unknown code points fall back to byte tokens (id = byte + 3)
    for (const char *c = text; *c; c++) {
        buf[len++] = *c;
        buf[len] = 0;
        if ((c[1] & 0xC0) == 0x80 && len < 4) continue;
        int id = lookup(t, buf);
        if (id >= 0) out[n++] = id;
        else for (size_t i = 0; i < len; i++) out[n++] = (unsigned char)buf[i] + 3;
        len = 0;
    }
    // greedy merges: always merge the adjacent pair with the best score
    for (;;) {
        float best = -1e10f;
        int best_id = -1, best_i = -1;
        for (int i = 1; i + 1 < n; i++) {
            snprintf(buf, cap, "%s%s", t->vocab[out[i]], t->vocab[out[i + 1]]);
            int id = lookup(t, buf);
            if (id >= 0 && t->scores[id] > best) { best = t->scores[id]; best_id = id; best_i = i; }
        }
        if (best_i < 0) break;
        out[best_i] = best_id;
        memmove(out + best_i + 1, out + best_i + 2, (n - best_i - 2) * sizeof(int));
        n--;
    }
    free(buf);
    return n;
}

static const char *decode(const Tokenizer *t, int prev, int tok) {
    const char *p = t->vocab[tok];
    if (prev == 1 && p[0] == ' ') p++;  // drop dummy-prefix space after BOS
    unsigned char b;
    if (sscanf(p, "<0x%02hhX>", &b) == 1) p = (const char *)t->byte_pieces + b * 2;
    return p;
}

static void print_piece(const char *p) {
    if (!p || !p[0]) return;
    if (!p[1] && !isprint((unsigned char)p[0]) && !isspace((unsigned char)p[0])) return;
    fputs(p, stdout);
}

// ---------------------------------------------------------------- GGUF reader (stage 2)

enum { GT_U8, GT_I8, GT_U16, GT_I16, GT_U32, GT_I32, GT_F32, GT_BOOL, GT_STR, GT_ARR, GT_U64, GT_I64, GT_F64 };
static const int GT_SIZE[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

typedef struct { const unsigned char *p, *end; } Cur;
typedef struct { const char *key; int klen, type; const unsigned char *val; } GKV;
typedef struct { const char *name; int nlen, n_dims, type; uint64_t dims[4], offset; } GTensor;
typedef struct {
    const unsigned char *map, *end;
    size_t size, hdr_end, data_off;
    int version, n_kv, n_tensors;
    GKV *kv;
    GTensor *t;
} Gguf;

static void need(Cur *c, uint64_t n) { if (n > (uint64_t)(c->end - c->p)) die("gguf: truncated header"); }
static uint32_t rd_u32(Cur *c) { uint32_t v; need(c, 4); memcpy(&v, c->p, 4); c->p += 4; return v; }
static uint64_t rd_u64(Cur *c) { uint64_t v; need(c, 8); memcpy(&v, c->p, 8); c->p += 8; return v; }
static const char *rd_str(Cur *c, int *len) {
    uint64_t n = rd_u64(c);
    need(c, n);
    if (n > INT_MAX) die("gguf: string too long");
    const char *s = (const char *)c->p;
    c->p += n;
    *len = (int)n;
    return s;
}

static void skip_val(Cur *c, uint32_t type) {
    if (type < 13 && GT_SIZE[type]) { need(c, GT_SIZE[type]); c->p += GT_SIZE[type]; return; }
    if (type == GT_STR) { int n; rd_str(c, &n); return; }
    if (type != GT_ARR) die("gguf: bad value type");
    uint32_t it = rd_u32(c);
    uint64_t n = rd_u64(c);
    if (it < 13 && GT_SIZE[it]) {
        if (n > (uint64_t)(c->end - c->p) / GT_SIZE[it]) die("gguf: truncated header");
        c->p += n * GT_SIZE[it];
    } else {
        for (uint64_t i = 0; i < n; i++) skip_val(c, it);
    }
}

// mmaps the file and parses the header. Tensor data is not touched.
// ponytail: tensor offsets/sizes are not checked against the file yet; stage 4 checks them when it reads weights.
static void gguf_open(Gguf *g, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die("cannot open gguf file");
    g->size = (size_t)lseek(fd, 0, SEEK_END);
    void *map = mmap(NULL, g->size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) die("gguf: mmap failed");
    g->map = map;
    g->end = g->map + g->size;
    Cur c = {g->map, g->end};
    need(&c, 4);
    if (memcmp(c.p, "GGUF", 4)) die("not a gguf file");
    c.p += 4;
    g->version = (int)rd_u32(&c);
    if (g->version != 3) die("gguf: only version 3 is supported");
    uint64_t nt = rd_u64(&c), nkv = rd_u64(&c);
    if (nt > g->size / 8 || nkv > g->size / 8) die("gguf: bad counts");
    g->n_tensors = (int)nt;
    g->n_kv = (int)nkv;
    g->kv = xcalloc(nkv + 1, sizeof(GKV));
    g->t = xcalloc(nt + 1, sizeof(GTensor));
    for (int i = 0; i < g->n_kv; i++) {
        GKV *kv = &g->kv[i];
        kv->key = rd_str(&c, &kv->klen);
        kv->type = (int)rd_u32(&c);
        kv->val = c.p;
        skip_val(&c, kv->type);
    }
    for (int i = 0; i < g->n_tensors; i++) {
        GTensor *t = &g->t[i];
        t->name = rd_str(&c, &t->nlen);
        t->n_dims = (int)rd_u32(&c);
        if (t->n_dims < 1 || t->n_dims > 4) die("gguf: bad tensor rank");
        for (int d = 0; d < t->n_dims; d++) t->dims[d] = rd_u64(&c);
        t->type = (int)rd_u32(&c);
        t->offset = rd_u64(&c);
    }
    g->hdr_end = (size_t)(c.p - g->map);
    uint32_t align = 32;
    for (int i = 0; i < g->n_kv; i++)
        if (g->kv[i].klen == 17 && !memcmp(g->kv[i].key, "general.alignment", 17) && g->kv[i].type == GT_U32)
            memcpy(&align, g->kv[i].val, 4);
    if (!align) die("gguf: bad alignment");
    g->data_off = (g->hdr_end + align - 1) / align * align;
}

static const GKV *gguf_kv(const Gguf *g, const char *key) {
    int n = (int)strlen(key);
    for (int i = 0; i < g->n_kv; i++)
        if (g->kv[i].klen == n && !memcmp(g->kv[i].key, key, n)) return &g->kv[i];
    return NULL;
}

// Array value of `key`: returns a cursor on the first element; dies if missing or of another element type.
static Cur gguf_arr(const Gguf *g, const char *key, int elem_type, uint64_t *n) {
    const GKV *kv = gguf_kv(g, key);
    if (!kv || kv->type != GT_ARR) die("gguf: missing array key");
    Cur c = {kv->val, g->end};
    if ((int)rd_u32(&c) != elem_type) die("gguf: array has wrong element type");
    *n = rd_u64(&c);
    return c;
}

static void gguf_print(const Gguf *g) {  // same format as tools/gguf_dump.py, for diffing
    printf("version %d tensors %d kv %d\n", g->version, g->n_tensors, g->n_kv);
    for (int i = 0; i < g->n_tensors; i++) {
        const GTensor *t = &g->t[i];
        printf("tensor %.*s [", t->nlen, t->name);
        for (int d = 0; d < t->n_dims; d++) printf(d ? ", %llu" : "%llu", (unsigned long long)t->dims[d]);
        printf("] type=%d off=%llu\n", t->type, (unsigned long long)t->offset);
    }
    printf("header_end %zu\n", g->hdr_end);
}

// ---------------------------------------------------------------- Qwen tokenizer (byte-level BPE, tiktoken rules)
// Vocab comes from the GGUF (checked equal to the official tiktoken.model). Rank of a merge = token id.

typedef struct {
    int n, n_base;               // ids >= n_base are special tokens like <|im_start|>
    unsigned char **tok;         // bytes of each token
    int *len;
    int *ht;                     // open-addressing hash of base tokens: id + 1, 0 = empty
    uint32_t hmask;
} QTok;

static uint32_t fnv1a(const unsigned char *s, int n) {
    uint32_t h = 2166136261u;
    while (n--) h = (h ^ *s++) * 16777619u;
    return h;
}

static int qtok_find(const QTok *t, const unsigned char *s, int n) {
    for (uint32_t h = fnv1a(s, n) & t->hmask;; h = (h + 1) & t->hmask) {
        int id = t->ht[h] - 1;
        if (id < 0) return -1;
        if (t->len[id] == n && !memcmp(t->tok[id], s, n)) return id;
    }
}

// One UTF-8 code point. Invalid input: returns 1 byte with cp = 0xFFFFFFFF.
static int utf8_dec(const unsigned char *s, size_t n, uint32_t *cp) {
    unsigned c = s[0];
    int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (!len || (size_t)len > n) { *cp = 0xFFFFFFFF; return 1; }
    uint32_t v = len == 1 ? c : c & (0x7Fu >> len);
    for (int i = 1; i < len; i++) {
        if ((s[i] & 0xC0) != 0x80) { *cp = 0xFFFFFFFF; return 1; }
        v = v << 6 | (s[i] & 0x3F);
    }
    *cp = v;
    return len;
}

static void qtok_load(QTok *t, const Gguf *g) {
    uint64_t n, nt;
    Cur toks = gguf_arr(g, "tokenizer.ggml.tokens", GT_STR, &n);
    Cur types = gguf_arr(g, "tokenizer.ggml.token_type", GT_I32, &nt);
    if (n == 0 || n > (1u << 24) || nt != n) die("gguf: bad tokenizer arrays");
    need(&types, n * 4);
    // GPT-2 byte-to-unicode table, inverted: code point -> byte
    int u2b[324], extra = 0;
    for (int b = 0; b < 324; b++) u2b[b] = -1;
    for (int b = 0; b < 256; b++) {
        int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        u2b[printable ? b : 256 + extra++] = b;
    }
    t->n = (int)n;
    t->n_base = -1;
    t->tok = xcalloc(n, sizeof(unsigned char *));
    t->len = xcalloc(n, sizeof(int));
    for (int i = 0; i < t->n; i++) {
        int sl, type;
        const char *s = rd_str(&toks, &sl);
        memcpy(&type, types.p + (size_t)i * 4, 4);
        if (type != 1 && t->n_base < 0) t->n_base = i;  // 1 = normal token
        unsigned char *b = xcalloc(sl + 1, 1);
        int bl = 0;
        if (t->n_base >= 0) {
            memcpy(b, s, sl), bl = sl;  // special: literal text
        } else {
            for (int k = 0; k < sl;) {
                uint32_t cp;
                k += utf8_dec((const unsigned char *)s + k, sl - k, &cp);
                if (cp >= 324 || u2b[cp] < 0) die("gguf: bad byte-level token");
                b[bl++] = (unsigned char)u2b[cp];
            }
        }
        t->tok[i] = b;
        t->len[i] = bl;
    }
    if (t->n_base < 0) t->n_base = t->n;
    uint32_t size = 1;
    while (size < 2u * t->n_base) size <<= 1;
    t->hmask = size - 1;
    t->ht = xcalloc(size, sizeof(int));
    for (int i = 0; i < t->n_base; i++) {
        uint32_t h = fnv1a(t->tok[i], t->len[i]) & t->hmask;
        while (t->ht[h]) h = (h + 1) & t->hmask;
        t->ht[h] = i + 1;
    }
}

static int is_ws(uint32_t c) {  // Unicode White_Space (regex \s)
    return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

static char ucls(uint32_t c) {  // 'S' space, 'L' letter, 'M' mark, 'N' number, 'O' other
    if (is_ws(c)) return 'S';
    int lo = 0, hi = (int)(sizeof UNICATS / sizeof *UNICATS) - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (c < UNICATS[mid].lo) hi = mid - 1;
        else if (c > UNICATS[mid].hi) lo = mid + 1;
        else return UNICATS[mid].cls;
    }
    return 'O';
}

static uint32_t fold(uint32_t c) { return c >= 'A' && c <= 'Z' ? c + 32 : c == 0x17F ? 's' : c; }

// Length (in code points) of the piece starting at i. Hand-written form of the Qwen regex:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
static int qsplit(const uint32_t *cp, const char *cl, int i, int m) {
    uint32_t c0 = cp[i];
    char k0 = cl[i];
    int j;
    if (c0 == '\'' && i + 1 < m) {
        uint32_t a = fold(cp[i + 1]), b = i + 2 < m ? fold(cp[i + 2]) : 0;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    }
    j = -1;
    if (i + 1 < m && c0 != '\r' && c0 != '\n' && k0 != 'L' && k0 != 'N' && (cl[i + 1] == 'L' || cl[i + 1] == 'M')) j = i + 1;
    else if (k0 == 'L' || k0 == 'M') j = i;
    if (j >= 0) {
        while (j < m && (cl[j] == 'L' || cl[j] == 'M')) j++;
        return j - i;
    }
    if (k0 == 'N') return 1;
    j = i + (c0 == ' ' && i + 1 < m && cl[i + 1] == 'O');
    if (cl[j] == 'O') {
        while (j < m && cl[j] == 'O') j++;
        while (j < m && (cp[j] == '\r' || cp[j] == '\n')) j++;
        return j - i;
    }
    int last_nl = -1;  // whitespace run [i, j)
    for (j = i; j < m && cl[j] == 'S'; j++)
        if (cp[j] == '\r' || cp[j] == '\n') last_nl = j;
    if (last_nl >= 0) return last_nl + 1 - i;  // \s*[\r\n]+
    if (j < m && j - i >= 2) return j - 1 - i;  // \s+(?!\S): leave one space for the next word
    return j - i;                               // \s+
}

// tiktoken BPE on one piece: start from bytes, merge the adjacent pair with the lowest rank until none is in the vocab.
// ponytail: O(n^2) per piece; fine for normal text, slow for a piece of many thousand bytes (huge whitespace run).
static int qtok_bpe(const QTok *t, const unsigned char *s, int n, int *out) {
    int id = qtok_find(t, s, n);
    if (id >= 0) { out[0] = id; return 1; }
    int *b = xcalloc(n + 1, sizeof(int)), parts = n;  // part k = s[b[k] .. b[k+1])
    for (int k = 0; k <= n; k++) b[k] = k;
    for (;;) {
        int best = INT_MAX, bk = -1;
        for (int k = 0; k + 1 < parts; k++) {
            int r = qtok_find(t, s + b[k], b[k + 2] - b[k]);
            if (r >= 0 && r < best) best = r, bk = k;
        }
        if (bk < 0) break;
        memmove(b + bk + 1, b + bk + 2, (parts - bk - 1) * sizeof(int));
        parts--;
    }
    for (int k = 0; k < parts; k++)
        if ((out[k] = qtok_find(t, s + b[k], b[k + 1] - b[k])) < 0) die("tokenizer: byte missing from vocab");
    free(b);
    return parts;
}

static int qtok_chunk(const QTok *t, const unsigned char *s, size_t n, int *out) {
    uint32_t *cp = xcalloc(n + 1, sizeof(uint32_t));
    char *cl = xcalloc(n + 1, 1);
    size_t *off = xcalloc(n + 1, sizeof(size_t));
    int m = 0, count = 0;
    for (size_t p = 0; p < n; m++) {
        off[m] = p;
        p += utf8_dec(s + p, n - p, &cp[m]);
        cl[m] = cp[m] == 0xFFFFFFFF ? 'O' : ucls(cp[m]);
    }
    off[m] = n;
    for (int i = 0; i < m;) {
        int len = qsplit(cp, cl, i, m);
        count += qtok_bpe(t, s + off[i], (int)(off[i + len] - off[i]), out + count);
        i += len;
    }
    free(cp), free(cl), free(off);
    return count;
}

// out needs room for strlen(text) ids. allow_special: text like "<|im_start|>" becomes its special id.
static int qtok_encode(const QTok *t, const char *text, int allow_special, int *out) {
    const unsigned char *s = (const unsigned char *)text;
    size_t n = strlen(text), start = 0, p = 0;
    int count = 0;
    for (;;) {
        int sid = -1, slen = 0;
        if (allow_special) {
            for (; p < n && sid < 0; p += sid < 0)
                for (int id = t->n_base; id < t->n; id++)  // longest special starting at p
                    if (t->len[id] > slen && (size_t)t->len[id] <= n - p && !memcmp(s + p, t->tok[id], t->len[id]))
                        sid = id, slen = t->len[id];
        } else {
            p = n;
        }
        count += qtok_chunk(t, s + start, p - start, out + count);
        if (sid < 0) return count;
        out[count++] = sid;
        p += slen;
        start = p;
    }
}

static char *qtok_decode(const QTok *t, const int *ids, int n) {  // caller frees
    size_t len = 0;
    for (int i = 0; i < n; i++) len += t->len[ids[i]];
    char *s = xcalloc(len + 1, 1), *p = s;
    for (int i = 0; i < n; i++) memcpy(p, t->tok[ids[i]], t->len[ids[i]]), p += t->len[ids[i]];
    return s;
}

// ---------------------------------------------------------------- GGUF tensors + dequantization (stage 3)

enum { GG_F32 = 0, GG_F16 = 1, GG_Q8_0 = 8, GG_Q4_K = 12, GG_Q5_K = 13, GG_Q6_K = 14,
       GG_IQ4_NL = 20, GG_IQ4_XS = 23, GG_BF16 = 30 };
static const float KV_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static int gg_block(int type, int *bytes) {  // values per block, 0 = unsupported
    switch (type) {
    case GG_F32: *bytes = 4; return 1;
    case GG_F16: case GG_BF16: *bytes = 2; return 1;
    case GG_Q8_0: *bytes = 34; return 32;
    case GG_IQ4_NL: *bytes = 18; return 32;
    case GG_Q4_K: *bytes = 144; return 256;
    case GG_Q5_K: *bytes = 176; return 256;
    case GG_Q6_K: *bytes = 210; return 256;
    case GG_IQ4_XS: *bytes = 136; return 256;
    }
    return 0;
}

typedef struct {
    const unsigned char *data;
    int type, ne0;
    int64_t rows;
    size_t row_bytes;
    int dsp, dslot;          // dsp: a repacked copy lives in AI-chip shared memory (slot dslot)
    uint32_t dv, ds;         // offsets of the int8 values and float scales in that slot
} QT;

static float h2f(const unsigned char *p) { __fp16 h; memcpy(&h, p, 2); return (float)h; }
static uint16_t u16le(const unsigned char *p) { uint16_t v; memcpy(&v, p, 2); return v; }

static void k_scale_min(int j, const unsigned char *q, int *sc, int *mn) {
    if (j < 4) { *sc = q[j] & 63; *mn = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Dequantizes row r of t into y (t->ne0 floats). Block layouts are the GGUF file format.
static void deq_row(const QT *t, int64_t r, float *y) {
    const unsigned char *s = t->data + (size_t)r * t->row_bytes;
    int n = t->ne0;
    switch (t->type) {
    case GG_F32: memcpy(y, s, n * sizeof(float)); return;
    case GG_F16: for (int i = 0; i < n; i++) y[i] = h2f(s + 2 * i); return;
    case GG_BF16:
        for (int i = 0; i < n; i++) { uint32_t u = (uint32_t)u16le(s + 2 * i) << 16; memcpy(&y[i], &u, 4); }
        return;
    case GG_Q8_0:
        for (int b = 0; b < n; b += 32, s += 34) {
            float d = h2f(s);
            for (int j = 0; j < 32; j++) y[b + j] = d * (int8_t)s[2 + j];
        }
        return;
    case GG_IQ4_NL:
        for (int b = 0; b < n; b += 32, s += 18) {
            float d = h2f(s);
            for (int j = 0; j < 16; j++) y[b + j] = d * KV_IQ4NL[s[2 + j] & 15], y[b + j + 16] = d * KV_IQ4NL[s[2 + j] >> 4];
        }
        return;
    case GG_IQ4_XS:
        for (int b = 0; b < n; b += 256, s += 136) {
            float d = h2f(s);
            uint16_t sh = u16le(s + 2);
            const unsigned char *sl = s + 4, *qs = s + 8;
            for (int ib = 0; ib < 8; ib++, qs += 16) {
                int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                float dl = d * (ls - 32);
                float *o = y + b + ib * 32;
                for (int j = 0; j < 16; j++) o[j] = dl * KV_IQ4NL[qs[j] & 15], o[j + 16] = dl * KV_IQ4NL[qs[j] >> 4];
            }
        }
        return;
    case GG_Q4_K:
    case GG_Q5_K: {
        int q5 = t->type == GG_Q5_K;
        for (int b = 0; b < n; b += 256, s += q5 ? 176 : 144) {
            float d = h2f(s), dmin = h2f(s + 2);
            const unsigned char *sc = s + 4, *qh = s + 16, *ql = s + (q5 ? 48 : 16);
            float *o = y + b;
            for (int j = 0; j < 4; j++, ql += 32, o += 64) {
                int s1, m1, s2, m2;
                k_scale_min(2 * j, sc, &s1, &m1);
                k_scale_min(2 * j + 1, sc, &s2, &m2);
                for (int l = 0; l < 32; l++) {
                    int h1 = q5 && (qh[l] >> (2 * j) & 1) ? 16 : 0, h2 = q5 && (qh[l] >> (2 * j + 1) & 1) ? 16 : 0;
                    o[l] = d * s1 * ((ql[l] & 0xF) + h1) - dmin * m1;
                    o[l + 32] = d * s2 * ((ql[l] >> 4) + h2) - dmin * m2;
                }
            }
        }
        return;
    }
    case GG_Q6_K:
        for (int b = 0; b < n; b += 256, s += 210) {
            const unsigned char *ql = s, *qh = s + 128;
            const int8_t *sc = (const int8_t *)(s + 192);
            float d = h2f(s + 208), *o = y + b;
            for (int half = 0; half < 2; half++, ql += 64, qh += 32, sc += 8, o += 128)
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    o[l] = d * sc[is] * (((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32);
                    o[l + 32] = d * sc[is + 2] * (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    o[l + 64] = d * sc[is + 4] * (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    o[l + 96] = d * sc[is + 6] * (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                }
        }
        return;
    }
    die("deq_row: unsupported type");
}

static int64_t gguf_i64(const Gguf *g, const char *key, int64_t def) {
    const GKV *kv = gguf_kv(g, key);
    if (!kv) return def;
    const unsigned char *p = kv->val;
    switch (kv->type) {
    case GT_U8: case GT_BOOL: return p[0];
    case GT_I8: return (int8_t)p[0];
    case GT_U16: return u16le(p);
    case GT_I16: return (int16_t)u16le(p);
    case GT_U32: { uint32_t v; memcpy(&v, p, 4); return v; }
    case GT_I32: { int32_t v; memcpy(&v, p, 4); return v; }
    case GT_U64: case GT_I64: { int64_t v; memcpy(&v, p, 8); return v; }
    }
    die("gguf: key is not an integer");
}

static int gguf_i64_arr(const Gguf *g, const char *key, int64_t *out, int max) {  // integer array of any width
    const GKV *kv = gguf_kv(g, key);
    if (!kv || kv->type != GT_ARR) die("gguf: missing integer array");
    Cur c = {kv->val, g->end};
    int type = (int)rd_u32(&c);
    uint64_t n = rd_u64(&c);
    int size = type < 13 ? GT_SIZE[type] : 0;
    if (n > (uint64_t)max || !size || type == GT_F32 || type == GT_F64) die("gguf: bad integer array");
    need(&c, n * size);
    for (uint64_t i = 0; i < n; i++, c.p += size) {
        int64_t v = 0;
        memcpy(&v, c.p, size);  // little-endian
        if ((type == GT_I8 || type == GT_I16 || type == GT_I32) && size < 8 && (v >> (8 * size - 1)) & 1)
            v -= (int64_t)1 << (8 * size);  // sign-extend
        out[i] = v;
    }
    return (int)n;
}

// ---------------------------------------------------------------- Qwen4 forward (stage 3)
// Math and GGUF layout facts: SPEC.md "Stage 3 math". Weights stay in the mmapped GGUF files.
// ponytail: dequantize a row to fp32, then dot. Fused int8 dot products belong to the speed work (stage 4).

#define QH 2048
#define QHC 4
#define QX (QH * QHC)
#define QLOW 256
#define QFF 512
#define QEXP 256
#define QTOP 8
#define DN_KH 16
#define DN_VH 32
#define DN_D 128
#define FA_H 16
#define FA_KV 2
#define FA_D 256
#define QEOS 248044
#define QB 8         // max tokens per forward batch
#define QSNAP_MAX 4  // max batch tokens with a saved state (speculative verify)

typedef struct {
    int full, ple;
    QT hc_down[2], hc_up[2];
    float *hc_norm[2];
    QT qkvz, ba, ssm_out;                       // Gated DeltaNet
    float *conv, *ssm_a, *dt, *ssm_norm;
    QT wq, wk, wv, wo;                          // full attention
    float *q_norm, *k_norm;
    QT router, shg, gate_e, up_e, down_e, gate_s, up_s, down_s;
    QT ple_key, ple_val;                        // PLE
    float *ple_conv, *ple_nk, *ple_nq, *ple_nc;
    float *conv_st, *S, *kc, *vc, *ple_st;      // state
    int p1, p2;                                 // PLE: previous two tokens
    int rope_off;                               // RoPE position = cache slot + rope_off (MTP: 1)
    float *snap_conv, *snap_S, *snap_ple;       // state after each token of the last batch (QSNAP slots)
    int snap_p[QSNAP_MAX][2];
    float *mark_conv, *mark_S, *mark_ple;      // base point (qwen_mark)
    int mark_p[2];
} QLayer;

typedef struct {
    Gguf g[4];
    int n_files, n_layers, vocab, ctx, snap;    // snap: save state after each batch token (for rollback)
    int mark_pos;                               // position of the base point, -1 = none
    QT tok_embd, output, out_down, out_up, ple_embd;
    QLayer *mtp;                                // MTP layer (blk.<n_layers>), NULL if the file has none
    QT mtp_eh, mtp_down, mtp_up;
    float *mtp_enorm, *mtp_hnorm, *mtp_norm;
    float *out_norm;
    int64_t ple_mult[3], ple_size[16], ple_off[16];
    QLayer *L;
    // per batch token t: X[t*QX], Xn[t*QX], m[t*QH], y[t*QH], inj[t*QHC], big/big2[t*12288], logits[t*vocab]
    float *X, *Xn, *m, *y, *inj, *big, *big2, *att, *logits;
    float rope_inv[FA_D / 8];
} Qwen;

static QT qt_find(Qwen *q, const char *name) {
    size_t nl = strlen(name);
    for (int f = 0; f < q->n_files; f++) {
        Gguf *g = &q->g[f];
        for (int i = 0; i < g->n_tensors; i++) {
            const GTensor *t = &g->t[i];
            if ((size_t)t->nlen != nl || memcmp(t->name, name, nl)) continue;
            int bytes, bv = gg_block(t->type, &bytes);
            if (!bv || t->dims[0] % bv || t->dims[0] > QX) { fprintf(stderr, "error: tensor %s: unsupported\n", name); exit(1); }
            QT r = {0};
            r.type = t->type;
            r.ne0 = (int)t->dims[0];
            r.rows = 1;
            for (int d = 1; d < t->n_dims; d++) r.rows *= (int64_t)t->dims[d];
            r.row_bytes = (size_t)r.ne0 / bv * bytes;
            uint64_t start = g->data_off + t->offset, size = (uint64_t)r.rows * r.row_bytes;
            if (start > g->size || size > g->size - start) { fprintf(stderr, "error: tensor %s outside file\n", name); exit(1); }
            r.data = g->map + start;
            return r;
        }
    }
    return (QT){0};
}

static QT qt_need(Qwen *q, const char *name) {
    QT t = qt_find(q, name);
    if (!t.data) { fprintf(stderr, "error: missing tensor %s\n", name); exit(1); }
    return t;
}

static float *qt_floats(const QT *t) {  // whole small tensor as fp32
    float *f = xcalloc((size_t)t->rows * t->ne0, sizeof(float));
    for (int64_t r = 0; r < t->rows; r++) deq_row(t, r, f + r * t->ne0);
    return f;
}

static QT blk(Qwen *q, int l, const char *suffix, int required) {
    char name[96];
    snprintf(name, sizeof name, "blk.%d.%s", l, suffix);
    return required ? qt_need(q, name) : qt_find(q, name);
}

static float *blk_floats(Qwen *q, int l, const char *suffix) { QT t = blk(q, l, suffix, 1); return qt_floats(&t); }

// ---- fused quantized dot products (stage 4): x is quantized to int8 per 32 values, then integer dot products.
typedef struct { int8_t q[QX]; float d[QX / 32]; int s[QX / 32]; int n; } XQ;  // s = sum of q per block

static void quant_x(XQ *xq, const float *x, int n) {
    xq->n = n;
    for (int b = 0; b < n / 32; b++) {
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(x[b * 32 + i]));
        float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        int s = 0;
        for (int i = 0; i < 32; i++) s += xq->q[b * 32 + i] = (int8_t)lrintf(x[b * 32 + i] * id);
        xq->d[b] = d;
        xq->s[b] = s;
    }
}

static int is_quant(int type) { return type != GG_F32 && type != GG_F16 && type != GG_BF16; }

#ifdef __ARM_FEATURE_DOTPROD
static inline int32_t dot16(int8x16_t a, int8x16_t b) { return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), a, b)); }
static inline int32_t dot32(int8x16_t a0, int8x16_t a1, const int8_t *x) {
    return vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), a0, vld1q_s8(x)), a1, vld1q_s8(x + 16)));
}
#else
static inline int32_t dot_s8(const int8_t *a, const int8_t *b, int n) { int32_t s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }
#endif

// row r of t . x (x given as XQ). Same math as deq_row + dot, up to the int8 rounding of x.
static float vdot_row(const QT *t, int64_t r, const XQ *x) {
    const unsigned char *s = t->data + (size_t)r * t->row_bytes;
    int nb = t->ne0 / 32;
    float acc = 0.0f;
    switch (t->type) {
    case GG_Q8_0: {
        int b = 0;
#ifdef __ARM_FEATURE_DOTPROD
        float32x4_t va = vdupq_n_f32(0.0f), vb = va;  // vector accumulators: one horizontal add per row
        for (; b + 1 < nb; b += 2, s += 68) {
            const int8_t *w = (const int8_t *)s, *xb = x->q + b * 32;
            int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w + 2), vld1q_s8(xb)), vld1q_s8(w + 18), vld1q_s8(xb + 16));
            int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w + 36), vld1q_s8(xb + 32)), vld1q_s8(w + 52), vld1q_s8(xb + 48));
            va = vmlaq_n_f32(va, vcvtq_f32_s32(p0), h2f(s) * x->d[b]);
            vb = vmlaq_n_f32(vb, vcvtq_f32_s32(p1), h2f(s + 34) * x->d[b + 1]);
        }
        acc = vaddvq_f32(vaddq_f32(va, vb));
#endif
        for (; b < nb; b++, s += 34) {
#ifdef __ARM_FEATURE_DOTPROD
            int32_t si = dot32(vld1q_s8((const int8_t *)s + 2), vld1q_s8((const int8_t *)s + 18), x->q + b * 32);
#else
            int32_t si = dot_s8((const int8_t *)s + 2, x->q + b * 32, 32);
#endif
            acc += h2f(s) * x->d[b] * si;
        }
        return acc;
    }
    case GG_IQ4_NL:
    case GG_IQ4_XS: {
        static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
#ifdef __ARM_FEATURE_DOTPROD
        const int8x16_t tbl = vld1q_s8(kv);
#endif
        int xs = t->type == GG_IQ4_XS;
#ifdef __ARM_FEATURE_DOTPROD
        if (xs) {  // vector accumulate, one horizontal add per row
            float32x4_t va = vdupq_n_f32(0.0f);
            for (int b = 0; b < nb; s += 136) {
                float d = h2f(s);
                uint16_t sh = u16le(s + 2);
                const unsigned char *qs = s + 8;
                for (int ib = 0; ib < 8; ib++, b++, qs += 16) {
                    int ls = (((s[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
                    uint8x16_t raw = vld1q_u8(qs);
                    const int8_t *xb = x->q + b * 32;
                    int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(tbl, vandq_u8(raw, vdupq_n_u8(15))), vld1q_s8(xb)),
                                            vqtbl1q_s8(tbl, vshrq_n_u8(raw, 4)), vld1q_s8(xb + 16));
                    va = vmlaq_n_f32(va, vcvtq_f32_s32(p), d * ls * x->d[b]);
                }
            }
            return vaddvq_f32(va);
        }
#endif
        for (int b = 0; b < nb; ) {
            float d = h2f(s);
            int nsub = xs ? 8 : 1;
            const unsigned char *qs = s + (xs ? 8 : 2);
            uint16_t sh = xs ? u16le(s + 2) : 0;
            for (int ib = 0; ib < nsub; ib++, b++, qs += 16) {
                int ls = xs ? (((s[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) - 32 : 1;
#ifdef __ARM_FEATURE_DOTPROD
                uint8x16_t raw = vld1q_u8(qs);
                int32_t si = dot32(vqtbl1q_s8(tbl, vandq_u8(raw, vdupq_n_u8(15))), vqtbl1q_s8(tbl, vshrq_n_u8(raw, 4)), x->q + b * 32);
#else
                int32_t si = 0;
                for (int j = 0; j < 16; j++) si += kv[qs[j] & 15] * x->q[b * 32 + j] + kv[qs[j] >> 4] * x->q[b * 32 + j + 16];
#endif
                acc += d * ls * x->d[b] * si;
            }
            s += xs ? 136 : 18;
        }
        return acc;
    }
    case GG_Q4_K:
    case GG_Q5_K: {
        int q5 = t->type == GG_Q5_K;
        for (int b = 0; b < nb; s += q5 ? 176 : 144) {
            float d = h2f(s), dmin = h2f(s + 2);
            const unsigned char *sc = s + 4, *qh = s + 16, *ql = s + (q5 ? 48 : 16);
            for (int j = 0; j < 4; j++, ql += 32, b += 2) {
                int s1, m1, s2, m2;
                k_scale_min(2 * j, sc, &s1, &m1);
                k_scale_min(2 * j + 1, sc, &s2, &m2);
#ifdef __ARM_FEATURE_DOTPROD
                uint8x16_t a0 = vld1q_u8(ql), a1 = vld1q_u8(ql + 16), m4 = vdupq_n_u8(15);
                uint8x16_t lo0 = vandq_u8(a0, m4), lo1 = vandq_u8(a1, m4), hi0 = vshrq_n_u8(a0, 4), hi1 = vshrq_n_u8(a1, 4);
                if (q5) {
                    uint8x16_t h0 = vld1q_u8(qh), h1 = vld1q_u8(qh + 16), one = vdupq_n_u8(1);
                    int8x16_t sh1 = vdupq_n_s8((int8_t)-(2 * j)), sh2 = vdupq_n_s8((int8_t)-(2 * j + 1));
                    lo0 = vorrq_u8(lo0, vshlq_n_u8(vandq_u8(vshlq_u8(h0, sh1), one), 4));
                    lo1 = vorrq_u8(lo1, vshlq_n_u8(vandq_u8(vshlq_u8(h1, sh1), one), 4));
                    hi0 = vorrq_u8(hi0, vshlq_n_u8(vandq_u8(vshlq_u8(h0, sh2), one), 4));
                    hi1 = vorrq_u8(hi1, vshlq_n_u8(vandq_u8(vshlq_u8(h1, sh2), one), 4));
                }
                int32_t si1 = dot32(vreinterpretq_s8_u8(lo0), vreinterpretq_s8_u8(lo1), x->q + b * 32);
                int32_t si2 = dot32(vreinterpretq_s8_u8(hi0), vreinterpretq_s8_u8(hi1), x->q + (b + 1) * 32);
#else
                int32_t si1 = 0, si2 = 0;
                for (int l = 0; l < 32; l++) {
                    int h1 = q5 ? (qh[l] >> (2 * j) & 1) << 4 : 0, h2 = q5 ? (qh[l] >> (2 * j + 1) & 1) << 4 : 0;
                    si1 += ((ql[l] & 15) | h1) * x->q[b * 32 + l];
                    si2 += ((ql[l] >> 4) | h2) * x->q[(b + 1) * 32 + l];
                }
#endif
                acc += x->d[b] * (d * s1 * si1 - dmin * m1 * x->s[b]);
                acc += x->d[b + 1] * (d * s2 * si2 - dmin * m2 * x->s[b + 1]);
            }
        }
        return acc;
    }
    case GG_Q6_K:
        for (int b = 0; b < nb; s += 210) {
            const unsigned char *ql = s, *qh = s + 128;
            const int8_t *sc = (const int8_t *)(s + 192);
            float d = h2f(s + 208);
            for (int half = 0; half < 2; half++, ql += 64, qh += 32, sc += 8, b += 4) {
                for (int g = 0; g < 4; g++) {  // 32 values: q_g, scales sc[2g], sc[2g+1]
                    const unsigned char *L = ql + (g & 1) * 32;
                    int shift = 2 * g, hi = g >= 2;
                    const int8_t *xb = x->q + (b + g) * 32;
#ifdef __ARM_FEATURE_DOTPROD
                    uint8x16_t l0 = vld1q_u8(L), l1 = vld1q_u8(L + 16);
                    l0 = hi ? vshrq_n_u8(l0, 4) : vandq_u8(l0, vdupq_n_u8(15));
                    l1 = hi ? vshrq_n_u8(l1, 4) : vandq_u8(l1, vdupq_n_u8(15));
                    int8x16_t sh = vdupq_n_s8((int8_t)-shift);
                    uint8x16_t h0 = vandq_u8(vshlq_u8(vld1q_u8(qh), sh), vdupq_n_u8(3));
                    uint8x16_t h1 = vandq_u8(vshlq_u8(vld1q_u8(qh + 16), sh), vdupq_n_u8(3));
                    int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(l0, vshlq_n_u8(h0, 4))), vdupq_n_s8(32));
                    int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(l1, vshlq_n_u8(h1, 4))), vdupq_n_s8(32));
                    int32_t sa = dot16(q0, vld1q_s8(xb)), sb = dot16(q1, vld1q_s8(xb + 16));
#else
                    int32_t sa = 0, sb = 0;
                    for (int l = 0; l < 32; l++) {
                        int v = (hi ? L[l] >> 4 : L[l] & 15) | (((qh[l] >> shift) & 3) << 4);
                        (l < 16 ? sa : sb) += (v - 32) * xb[l];
                    }
#endif
                    acc += d * x->d[b + g] * (sc[2 * g] * sa + sc[2 * g + 1] * sb);
                }
            }
        }
        return acc;
    }
    die("vdot_row: unsupported type");
}

static int use_slow_dot;  // GALAXY_SLOW: dequantize + fp32 dot (stage 3 path), for checking

// row r of t . x; xq = x quantized by quant_x (used for quantized types unless use_slow_dot)
static float row_dot(const QT *t, int64_t r, const float *x, const XQ *xq) {
    if (!use_slow_dot && is_quant(t->type)) return vdot_row(t, r, xq);
    float buf[QX];
    deq_row(t, r, buf);
    return dot(buf, x, t->ne0);
}

// Ask the kernel to start reading rows [r0, r0 + n) from storage now (async), so later page faults hit RAM.
static void qt_prefetch(const QT *t, int64_t r0, int64_t n) {
    static uintptr_t page;
    if (!page) page = (uintptr_t)sysconf(_SC_PAGESIZE);
    uintptr_t a = (uintptr_t)(t->data + (size_t)r0 * t->row_bytes), b = a + (size_t)n * t->row_bytes;
    a &= ~(page - 1);
    madvise((void *)a, b - a, MADV_WILLNEED);
}

// out[r] = row (row0 + r) of w . x, for r < n
static void qmv(float *out, const QT *w, int64_t row0, int n, const float *x) {
    if (!use_slow_dot && is_quant(w->type)) {
        static XQ xq;  // ponytail: one shared buffer; qmv is never called from two threads at once
        quant_x(&xq, x, w->ne0);
#pragma omp parallel for schedule(static)
        for (int r = 0; r < n; r++) out[r] = vdot_row(w, row0 + r, &xq);
        return;
    }
#pragma omp parallel for schedule(static)
    for (int r = 0; r < n; r++) {
        float buf[QX];
        deq_row(w, row0 + r, buf);
        out[r] = dot(buf, x, w->ne0);
    }
}

static double now_s(void);
static void qwen_dsp_setup(Qwen *q);

static void qwen_load(Qwen *q, const char *path, int ctx) {
    memset(q, 0, sizeof *q);
    gguf_open(&q->g[0], path);
    q->n_files = (int)gguf_i64(&q->g[0], "split.count", 1);
    if (q->n_files < 1 || q->n_files > 4) die("qwen: bad split count");
    for (int f = 1; f < q->n_files; f++) {  // ...-00001-of-0000N.gguf -> -0000(f+1)-
        char *p = xcalloc(strlen(path) + 1, 1), *at;
        strcpy(p, path);
        if (!(at = strstr(p, "-00001-of-"))) die("qwen: first file name must contain -00001-of-");
        char num[6];
        snprintf(num, sizeof num, "%05d", f + 1);
        memcpy(at + 1, num, 5);
        gguf_open(&q->g[f], p);
    }
    const Gguf *g = &q->g[0];
    const GKV *arch = gguf_kv(g, "general.architecture");
    if (!arch || arch->type != GT_STR || memcmp(arch->val + 8, "qwen4exp", 8)) die("qwen: architecture is not qwen4exp");
    if (gguf_i64(g, "qwen4exp.embedding_length", 0) != QH || gguf_i64(g, "qwen4exp.hyper_connection.count", 0) != QHC ||
        gguf_i64(g, "qwen4exp.expert_count", 0) != QEXP || gguf_i64(g, "qwen4exp.expert_used_count", 0) != QTOP ||
        gguf_i64(g, "qwen4exp.attention.head_count", 0) != FA_H || gguf_i64(g, "qwen4exp.attention.head_count_kv", 0) != FA_KV ||
        gguf_i64(g, "qwen4exp.attention.key_length", 0) != FA_D || gguf_i64(g, "qwen4exp.ssm.state_size", 0) != DN_D ||
        gguf_i64(g, "qwen4exp.ssm.group_count", 0) != DN_KH || gguf_i64(g, "qwen4exp.ssm.time_step_rank", 0) != DN_VH ||
        gguf_i64(g, "qwen4exp.rope.dimension_count", 0) != FA_D / 4)
        die("qwen: model sizes differ from the ones this engine is written for");
    q->n_layers = (int)(gguf_i64(g, "qwen4exp.block_count", 0) - gguf_i64(g, "qwen4exp.nextn_predict_layers", 0));
    q->ctx = ctx;
    q->tok_embd = qt_need(q, "token_embd.weight");
    q->output = qt_need(q, "output.weight");
    q->vocab = (int)q->output.rows;
    q->out_down = qt_need(q, "output_hc_down.weight");
    q->out_up = qt_need(q, "output_hc_up.weight");
    QT on = qt_need(q, "output_hc_norm.weight");
    q->out_norm = qt_floats(&on);
    q->ple_embd = qt_find(q, "per_layer_token_embd.weight");
    if (q->ple_embd.data) {
        if (gguf_i64_arr(g, "qwen4exp.ple.layer_multipliers", q->ple_mult, 3) != 3 ||
            gguf_i64_arr(g, "qwen4exp.ple.head_vocab_sizes", q->ple_size, 16) != 16 ||
            gguf_i64_arr(g, "qwen4exp.ple.head_offsets", q->ple_off, 16) != 16)
            die("qwen: bad PLE metadata");
        for (int h = 0; h < 16; h++)
            if (q->ple_size[h] <= 0 || q->ple_off[h] < 0 || q->ple_off[h] + q->ple_size[h] > q->ple_embd.rows) die("qwen: bad PLE table");
    }
    for (int i = 0; i < FA_D / 8; i++) q->rope_inv[i] = 1.0f / powf(10000000.0f, (float)(2 * i) / (FA_D / 4));

    int has_mtp = blk(q, q->n_layers, "nextn.eh_proj.weight", 0).data != NULL;
    q->L = xcalloc(q->n_layers + has_mtp, sizeof(QLayer));
    for (int l = 0; l < q->n_layers + has_mtp; l++) {
        QLayer *L = &q->L[l];
        const char *part[2] = {"hc_attn", "hc_ffn"};
        for (int k = 0; k < 2; k++) {
            char s[64];
            snprintf(s, sizeof s, "%s_down_inject.weight", part[k]); L->hc_down[k] = blk(q, l, s, 1);
            snprintf(s, sizeof s, "%s_up.weight", part[k]);          L->hc_up[k] = blk(q, l, s, 1);
            snprintf(s, sizeof s, "%s_norm.weight", part[k]);        L->hc_norm[k] = blk_floats(q, l, s);
        }
        L->full = blk(q, l, "attn_q.weight", 0).data != NULL;
        if (L->full) {
            L->wq = blk(q, l, "attn_q.weight", 1);
            L->wk = blk(q, l, "attn_k.weight", 1);
            L->wv = blk(q, l, "attn_v.weight", 1);
            L->wo = blk(q, l, "attn_output.weight", 1);
            L->q_norm = blk_floats(q, l, "attn_q_norm.weight");
            L->k_norm = blk_floats(q, l, "attn_k_norm.weight");
            L->kc = xcalloc((size_t)ctx * FA_KV * FA_D, sizeof(float));
            L->vc = xcalloc((size_t)ctx * FA_KV * FA_D, sizeof(float));
        } else {
            L->qkvz = blk(q, l, "attn_qkv_gate.weight", 1);
            L->ba = blk(q, l, "ssm_beta_alpha.weight", 1);
            L->ssm_out = blk(q, l, "ssm_out.weight", 1);
            L->conv = blk_floats(q, l, "ssm_conv1d.weight");
            L->ssm_a = blk_floats(q, l, "ssm_a");
            L->dt = blk_floats(q, l, "ssm_dt.bias");
            L->ssm_norm = blk_floats(q, l, "ssm_norm.weight");
            L->conv_st = xcalloc(3 * 8192, sizeof(float));
            L->S = xcalloc((size_t)DN_VH * DN_D * DN_D, sizeof(float));
        }
        L->router = blk(q, l, "ffn_gate_inp.weight", 1);
        L->shg = blk(q, l, "ffn_gate_inp_shexp.weight", 1);
        L->gate_e = blk(q, l, "ffn_gate_exps.weight", 1);
        L->up_e = blk(q, l, "ffn_up_exps.weight", 1);
        L->down_e = blk(q, l, "ffn_down_exps.weight", 1);
        L->gate_s = blk(q, l, "ffn_gate_shexp.weight", 1);
        L->up_s = blk(q, l, "ffn_up_shexp.weight", 1);
        L->down_s = blk(q, l, "ffn_down_shexp.weight", 1);
        L->ple = blk(q, l, "ple_key.weight", 0).data != NULL;
        if (L->ple) {
            if (!q->ple_embd.data) die("qwen: PLE layer but no per_layer_token_embd (second file missing?)");
            L->ple_key = blk(q, l, "ple_key.weight", 1);
            L->ple_val = blk(q, l, "ple_value.weight", 1);
            L->ple_conv = blk_floats(q, l, "ple_conv1d.weight");
            L->ple_nk = blk_floats(q, l, "ple_norm_key.weight");
            L->ple_nq = blk_floats(q, l, "ple_norm_query.weight");
            L->ple_nc = blk_floats(q, l, "ple_norm_conv.weight");
            L->ple_st = xcalloc(9 * QX, sizeof(float));
            L->p1 = L->p2 = QEOS;
        }
    }
    if (has_mtp) {
        int l = q->n_layers;
        q->mtp = &q->L[l];
        q->mtp->rope_off = 1;  // entry (h_p, token p+1) sits in cache slot p at RoPE position p+1 (as HF)
        q->mtp_eh = blk(q, l, "nextn.eh_proj.weight", 1);
        q->mtp_down = blk(q, l, "nextn.hc_head_down.weight", 1);
        q->mtp_up = blk(q, l, "nextn.hc_head_up.weight", 1);
        q->mtp_enorm = blk_floats(q, l, "nextn.enorm.weight");
        q->mtp_hnorm = blk_floats(q, l, "nextn.hnorm.weight");
        q->mtp_norm = blk_floats(q, l, "nextn.hc_head_norm.weight");
        if (q->mtp->ple || !q->mtp->full || q->mtp_eh.ne0 != 2 * QH) die("qwen: unexpected MTP layer");
    }
    if (getenv("GALAXY_DSP")) qwen_dsp_setup(q);
    q->mark_pos = -1;
    q->X = xcalloc((size_t)QB * QX, sizeof(float));
    q->Xn = xcalloc((size_t)QB * QX, sizeof(float));
    q->m = xcalloc((size_t)QB * QH, sizeof(float));
    q->y = xcalloc((size_t)QB * QH, sizeof(float));
    q->inj = xcalloc((size_t)QB * QHC, sizeof(float));
    q->big = xcalloc((size_t)QB * 12288, sizeof(float));
    q->big2 = xcalloc((size_t)QB * 12288, sizeof(float));
    q->att = xcalloc((size_t)FA_H * ctx, sizeof(float));
    q->logits = xcalloc((size_t)QB * q->vocab, sizeof(float));
}

// Enable state snapshots for rollback (speculative decoding). Costs ~66 MB per slot.
static void qwen_enable_snap(Qwen *q) {
    q->snap = 1;
    for (int l = 0; l < q->n_layers; l++) {
        QLayer *L = &q->L[l];
        if (!L->full) {
            L->snap_conv = xcalloc((size_t)QSNAP_MAX * 3 * 8192, sizeof(float));
            L->snap_S = xcalloc((size_t)QSNAP_MAX * DN_VH * DN_D * DN_D, sizeof(float));
        }
        if (L->ple) L->snap_ple = xcalloc((size_t)QSNAP_MAX * 9 * QX, sizeof(float));
    }
}

// Base point: save the recurrent state at position pos (e.g. after the system + tools turn). KV caches need no
// copy: positions below pos are never rewritten when going on from pos.
static void qwen_mark(Qwen *q, int pos) {
    for (int l = 0; l < q->n_layers; l++) {
        QLayer *L = &q->L[l];
        if (!L->full) {
            if (!L->mark_conv) L->mark_conv = xcalloc(3 * 8192, sizeof(float)), L->mark_S = xcalloc((size_t)DN_VH * DN_D * DN_D, sizeof(float));
            memcpy(L->mark_conv, L->conv_st, 3 * 8192 * sizeof(float));
            memcpy(L->mark_S, L->S, (size_t)DN_VH * DN_D * DN_D * sizeof(float));
        }
        if (L->ple) {
            if (!L->mark_ple) L->mark_ple = xcalloc(9 * QX, sizeof(float));
            memcpy(L->mark_ple, L->ple_st, 9 * QX * sizeof(float));
            L->mark_p[0] = L->p1, L->mark_p[1] = L->p2;
        }
    }
    q->mark_pos = pos;
}

// State file (Galaxy app: fast start). Layout, little-endian: "GLXS", u32 version 2, u64 size of the first model
// file, char[24] engine build id (__DATE__ __TIME__: a rebuilt engine re-reads the prompt), i32 vocab, n_layers, ctx at save time, pos; then per main layer: full attention -> K and V rows [0, pos);
// DeltaNet -> conv state, S; PLE -> PLE conv state, i32 p1, p2. Written to <path>.tmp, then renamed.
#define STATE_MAGIC "GLXS"
static const char STATE_BUILD[24] = __DATE__ " " __TIME__;
static void qwen_reset(Qwen *q);
static int qwen_save(Qwen *q, int pos, const char *path) {
    char tmp[4200];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    uint32_t ver = 2;
    uint64_t size = q->g[0].size;
    int32_t hdr[4] = {q->vocab, q->n_layers, q->ctx, pos};
    int ok = fwrite(STATE_MAGIC, 1, 4, f) == 4 && fwrite(&ver, 4, 1, f) == 1 && fwrite(&size, 8, 1, f) == 1 &&
             fwrite(STATE_BUILD, 1, 24, f) == 24 && fwrite(hdr, 4, 4, f) == 4;
    const size_t KV = FA_KV * FA_D;
    for (int l = 0; ok && l < q->n_layers; l++) {
        QLayer *L = &q->L[l];
        if (L->full) {
            ok = fwrite(L->kc, sizeof(float), (size_t)pos * KV, f) == (size_t)pos * KV &&
                 fwrite(L->vc, sizeof(float), (size_t)pos * KV, f) == (size_t)pos * KV;
        } else {
            ok = fwrite(L->conv_st, sizeof(float), 3 * 8192, f) == 3 * 8192 &&
                 fwrite(L->S, sizeof(float), (size_t)DN_VH * DN_D * DN_D, f) == (size_t)DN_VH * DN_D * DN_D;
        }
        if (ok && L->ple) {
            int32_t p[2] = {L->p1, L->p2};
            ok = fwrite(L->ple_st, sizeof(float), 9 * QX, f) == 9 * QX && fwrite(p, 4, 2, f) == 2;
        }
    }
    ok = (fclose(f) == 0) && ok;
    if (!ok || rename(tmp, path)) {
        remove(tmp);
        return -1;
    }
    return 0;
}

// Loads a state file and makes it the base point. Returns pos, -1 if the file cannot be read (state then
// cleared), -2 if it belongs to another model or does not fit (nothing changed).
static int qwen_load_state(Qwen *q, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char magic[4];
    uint32_t ver;
    uint64_t size;
    int32_t hdr[4];
    char build[24];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, STATE_MAGIC, 4) || fread(&ver, 4, 1, f) != 1 || ver != 2 ||
        fread(&size, 8, 1, f) != 1 || fread(build, 1, 24, f) != 24 || memcmp(build, STATE_BUILD, 24) ||
        fread(hdr, 4, 4, f) != 4 || size != q->g[0].size || hdr[0] != q->vocab ||
        hdr[1] != q->n_layers || hdr[3] < 0 || hdr[3] > q->ctx) {
        fclose(f);
        return -2;
    }
    int pos = hdr[3], ok = 1;
    const size_t KV = FA_KV * FA_D;
    for (int l = 0; ok && l < q->n_layers; l++) {
        QLayer *L = &q->L[l];
        if (L->full) {
            ok = fread(L->kc, sizeof(float), (size_t)pos * KV, f) == (size_t)pos * KV &&
                 fread(L->vc, sizeof(float), (size_t)pos * KV, f) == (size_t)pos * KV;
        } else {
            ok = fread(L->conv_st, sizeof(float), 3 * 8192, f) == 3 * 8192 &&
                 fread(L->S, sizeof(float), (size_t)DN_VH * DN_D * DN_D, f) == (size_t)DN_VH * DN_D * DN_D;
        }
        if (ok && L->ple) {
            int32_t p[2];
            ok = fread(L->ple_st, sizeof(float), 9 * QX, f) == 9 * QX && fread(p, 4, 2, f) == 2;
            L->p1 = p[0], L->p2 = p[1];
        }
    }
    fclose(f);
    if (!ok) {  // a short file: the state is half overwritten, so start clean
        qwen_reset(q);
        q->mark_pos = -1;
        return -1;
    }
    qwen_mark(q, pos);
    return pos;
}

// Back to the base point; returns its position (-1 if there is none).
static int qwen_restore_mark(Qwen *q) {
    if (q->mark_pos < 0) return -1;
    for (int l = 0; l < q->n_layers; l++) {
        QLayer *L = &q->L[l];
        if (!L->full) {
            memcpy(L->conv_st, L->mark_conv, 3 * 8192 * sizeof(float));
            memcpy(L->S, L->mark_S, (size_t)DN_VH * DN_D * DN_D * sizeof(float));
        }
        if (L->ple) {
            memcpy(L->ple_st, L->mark_ple, 9 * QX * sizeof(float));
            L->p1 = L->mark_p[0], L->p2 = L->mark_p[1];
        }
    }
    return q->mark_pos;
}

// Go back to the state right after token t of the last batch (t < QSNAP_MAX). KV caches need no rollback.
static void qwen_restore(Qwen *q, int t) {
    for (int l = 0; l < q->n_layers; l++) {
        QLayer *L = &q->L[l];
        if (!L->full) {
            memcpy(L->conv_st, L->snap_conv + (size_t)t * 3 * 8192, 3 * 8192 * sizeof(float));
            memcpy(L->S, L->snap_S + (size_t)t * DN_VH * DN_D * DN_D, (size_t)DN_VH * DN_D * DN_D * sizeof(float));
        }
        if (L->ple) {
            memcpy(L->ple_st, L->snap_ple + (size_t)t * 9 * QX, 9 * QX * sizeof(float));
            L->p1 = L->snap_p[t][0], L->p2 = L->snap_p[t][1];
        }
    }
}

static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static float silu_f(float x) { return x * sigm(x); }
static float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

static void rms_w(float *out, const float *x, const float *w, int n) {  // x * rsqrt(mean(x^2) + 1e-6) * w
    float r = 1.0f / sqrtf(dot(x, x, n) / n + 1e-6f);
    for (int i = 0; i < n; i++) out[i] = x[i] * r * w[i];
}

static void grp_norm(float *out, const float *x, const float *w) {  // rms_w on each of the QHC slices
    for (int k = 0; k < QHC; k++) rms_w(out + k * QH, x + k * QH, w + k * QH, QH);
}

// ---------------------------------------------------------------- AI chip (Hexagon cDSP) offload (stage 5)
// GALAXY_DSP=1: Q8_0 tensors are repacked at load into shared memory (int8 values, 128-aligned rows, + one float
// scale per 32) and their matvecs run on the cDSP (probe/libgalaxy_skel.so, method 7), split over 2 DSP threads.
// Calling rules and measurements: SPEC.md stage 5.

typedef struct { void *pv; size_t len; } DRbuf;
typedef union { DRbuf buf; uint32_t h; uint64_t h64; uint64_t pad[2]; } DRarg;
#define DSC(m, in, out) ((((uint32_t)(m) & 0x1f) << 24) | (((in) & 0xff) << 16) | (((out) & 0xff) << 8))
#define DSP_ARENA ((size_t)256 << 20)

static struct {
    int on, nslot, threads;
    uint64_t h;
    int (*invoke)(uint64_t, uint32_t, DRarg *);
    int (*map)(int, int, void *, int, size_t, int);
    void *(*alloc)(int, uint32_t, int);
    int (*to_fd)(void *);
    unsigned char *arena;
    size_t arena_size, arena_used, total;
    int arena_slot;
} D;

static void dsp_init(void) {
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!lib) die("dsp: cannot load libcdsprpc.so");
    int (*ctl)(uint32_t, void *, uint32_t) = (int (*)(uint32_t, void *, uint32_t))dlsym(lib, "remote_session_control");
    int (*hopen)(const char *, uint64_t *) = (int (*)(const char *, uint64_t *))dlsym(lib, "remote_handle64_open");
    D.invoke = (int (*)(uint64_t, uint32_t, DRarg *))dlsym(lib, "remote_handle64_invoke");
    D.map = (int (*)(int, int, void *, int, size_t, int))dlsym(lib, "fastrpc_mmap");
    D.alloc = (void *(*)(int, uint32_t, int))dlsym(lib, "rpcmem_alloc");
    D.to_fd = (int (*)(void *))dlsym(lib, "rpcmem_to_fd");
    if (!ctl || !hopen || !D.invoke || !D.map || !D.alloc || !D.to_fd) die("dsp: FastRPC symbols missing");
    struct { int domain, enable; } u = {3, 1};  // cDSP, unsigned protection domain
    if (ctl(2, &u, sizeof u)) die("dsp: unsigned PD request failed");
    if (hopen("file:///libgalaxy_skel.so?galaxy_skel_handle_invoke&_modver=1.0&_dom=cdsp", &D.h))
        die("dsp: cannot open libgalaxy_skel.so (set ADSP_LIBRARY_PATH to its folder)");
    int corner = getenv("GALAXY_CORNER") ? atoi(getenv("GALAXY_CORNER")) : 0;  // 0 = DSP default clock control
    if (corner) {
        int32_t pv[3] = {corner, 0, 100}, rc = -1;
        DRarg a[2] = {{{pv, sizeof pv}}, {{&rc, sizeof rc}}};
        if (D.invoke(D.h, DSC(6, 1, 1), a) || rc) die("dsp: power vote failed");
    }
    D.threads = 2;
    D.on = 1;
}

static int dsp_register(void *p, size_t len) {  // map once, tell the DSP its slot
    int fd = D.to_fd(p);
    if (fd < 0 || D.map(3, fd, p, 0, len, 2 /* FASTRPC_MAP_FD */)) die("dsp: fastrpc_mmap failed (DSP address space full?)");
    int32_t pv[3] = {D.nslot, fd, (int32_t)len}, rc = -1;
    DRarg a[2] = {{{pv, sizeof pv}}, {{&rc, sizeof rc}}};
    if (D.invoke(D.h, DSC(4, 1, 1), a) || rc) die("dsp: HAP_mmap_get failed");
    return D.nslot++;
}

static void *dsp_take(size_t n, int *slot, uint32_t *off) {  // n bytes, 128-aligned, from a mapped arena
    n = (n + 127) & ~(size_t)127;
    if (!D.arena || D.arena_used + n > D.arena_size) {
        size_t sz = n > DSP_ARENA ? n : DSP_ARENA;
        if (sz > (size_t)INT_MAX) die("dsp: tensor too big for one arena");
        D.arena = D.alloc(25 /* system heap */, 1 /* cached */, (int)sz);
        if (!D.arena) die("dsp: rpcmem_alloc failed");
        D.arena_size = sz, D.arena_used = 0;
        D.arena_slot = dsp_register(D.arena, sz);
    }
    *slot = D.arena_slot, *off = (uint32_t)D.arena_used;
    void *p = D.arena + D.arena_used;
    D.arena_used += n;
    D.total += n;
    return p;
}

// Copy a Q8_0 tensor into DSP shared memory in the row-group layout of galaxy_dsp.c q8g_rows: rows in groups of
// 32 (zero padded); per group K/4 vectors of 32 rows x 4 bytes (w + 128), then K/32 vectors of 32 float scales.
static void dsp_upload(QT *t) {
    if (!D.on || t->type != GG_Q8_0 || t->ne0 % 128 || t->ne0 > 8192 || t->dsp) return;
    int K = t->ne0, nb = K / 32;
    int64_t groups = (t->rows + 31) / 32;
    size_t nv = (size_t)groups * 32 * K, ns = (size_t)groups * 32 * nb * sizeof(float);
    int slot;
    uint32_t off;
    unsigned char *p = dsp_take(nv + ns, &slot, &off);
    float *sc = (float *)(p + nv);
    memset(p, 128, nv);  // padding rows: weight 0
    memset(sc, 0, ns);
#pragma omp parallel for
    for (int64_t r = 0; r < t->rows; r++) {
        const unsigned char *s = t->data + (size_t)r * t->row_bytes;
        int64_t g = r / 32, l = r % 32;
        for (int b = 0; b < nb; b++, s += 34) {
            sc[((size_t)g * nb + b) * 32 + l] = h2f(s);
            for (int i = 0; i < 32; i++) {
                int k = b * 32 + i;
                p[(((size_t)g * (K / 4) + k / 4) * 32 + l) * 4 + k % 4] = (unsigned char)((int8_t)s[2 + i] + 128);
            }
        }
    }
    t->dsp = 1, t->dslot = slot, t->dv = off, t->ds = off + (uint32_t)nv;
}

// out[r] = row (row0 + r) of w . x for r < n, on the DSP; x given quantized (XQ, same as the CPU kernels).
// row0 must be a multiple of 32 (row groups). Groups are split over D.threads DSP threads.
static void dsp_mv(float *out, const QT *w, int64_t row0, int n, const XQ *x) {
    static float tmp[4][248320 + 32];
    if (row0 % 32) die("dsp: row0 not a multiple of 32");
    int K = w->ne0, g0 = (int)(row0 / 32), ng = (n + 31) / 32, nt = ng < 8 ? 1 : D.threads, err = 0;
#pragma omp parallel for num_threads(nt) reduction(| : err)
    for (int k = 0; k < nt; k++) {
        int a0 = ng * k / nt, a1 = ng * (k + 1) / nt, g = g0 + a0;
        int32_t pv[6] = {w->dslot, (int32_t)(w->dv + (size_t)g * 32 * K), (int32_t)(w->ds + (size_t)g * 32 * (K / 32) * 4),
                         a1 - a0, K, k};
        DRarg a[4] = {{{pv, sizeof pv}}, {{(void *)x->q, (size_t)K}}, {{(void *)x->d, (size_t)(K / 32) * 4}},
                      {{tmp[k], (size_t)(a1 - a0) * 32 * 4}}};
        err |= D.invoke(D.h, DSC(8, 3, 1), a);
        int r0 = a0 * 32, r1 = a1 * 32 < n ? a1 * 32 : n;
        if (r1 > r0) memcpy(out + r0, tmp[k], (size_t)(r1 - r0) * sizeof(float));
    }
    if (err) die("dsp: matvec call failed");
}

// Move the Q8_0 non-expert tensors of q to the AI chip (GALAXY_DSP=1).
static void qwen_dsp_setup(Qwen *q) {
    double t0 = now_s();
    dsp_init();
    for (int l = 0; l < q->n_layers; l++) {
        QLayer *L = &q->L[l];
        QT *ts[] = {&L->hc_down[0], &L->hc_down[1], &L->hc_up[0], &L->hc_up[1], &L->qkvz, &L->ba, &L->ssm_out,
                    &L->wq, &L->wk, &L->wv, &L->wo};
        for (size_t i = 0; i < sizeof ts / sizeof *ts; i++) if (ts[i]->data) dsp_upload(ts[i]);
    }
    dsp_upload(&q->out_down);
    dsp_upload(&q->out_up);
    if (!getenv("GALAXY_DSP_NOHEAD")) dsp_upload(&q->output);
    fprintf(stderr, "dsp: %.2f GB of Q8_0 weights in shared memory, %d slots, %.1f s\n", D.total / 1e9, D.nslot, now_s() - t0);
}

// out[t*ld + r] = row (row0 + r) of w . x_t, x_t = x + t*xs, for r < n and t < nt. Each weight row is read once.
static void qmm(float *out, int ld, const QT *w, int64_t row0, int n, const float *x, int xs, int nt) {
    static XQ xq[QB];  // ponytail: shared buffers; qmm is never called from two threads at once
    int fast = !use_slow_dot && is_quant(w->type);
    if (fast) for (int t = 0; t < nt; t++) quant_x(&xq[t], x + (size_t)t * xs, w->ne0);
    if (fast && w->dsp) {
        for (int t = 0; t < nt; t++) dsp_mv(out + (size_t)t * ld, w, row0, n, &xq[t]);
        return;
    }
#pragma omp parallel for schedule(static)
    for (int r = 0; r < n; r++) {
        if (fast) {
            for (int t = 0; t < nt; t++) out[(size_t)t * ld + r] = vdot_row(w, row0 + r, &xq[t]);
        } else {
            float buf[QX];
            deq_row(w, row0 + r, buf);
            for (int t = 0; t < nt; t++) out[(size_t)t * ld + r] = dot(buf, x + (size_t)t * xs, w->ne0);
        }
    }
}

// Hyper-connection read for nt tokens: q->m = mix of the normed streams; inject: q->inj = per-stream write weights.
static void gated_res(Qwen *q, int nt, const float *norm, const QT *down, const QT *up, int inject) {
    static float tl[QB][QLOW];
    for (int t = 0; t < nt; t++) grp_norm(q->Xn + (size_t)t * QX, q->X + (size_t)t * QX, norm);
    qmm(&tl[0][0], QLOW, down, 0, QLOW, q->Xn, QX, nt);
    for (int t = 0; t < nt; t++) for (int i = 0; i < QLOW; i++) tl[t][i] = silu_f(tl[t][i] / QHC);
    qmm(q->big, 12288, up, 0, QX, &tl[0][0], QLOW, nt);
    for (int t = 0; t < nt; t++) {
        const float *s = q->big + (size_t)t * 12288, *xn = q->Xn + (size_t)t * QX;
        for (int i = 0; i < QH; i++) {
            float a = 0.0f;
            for (int k = 0; k < QHC; k++) a += sigm(s[k * QH + i]) * xn[k * QH + i];
            q->m[(size_t)t * QH + i] = a / QHC;
        }
    }
    if (inject) {
        qmm(q->inj, QHC, down, QLOW, QHC, q->Xn, QX, nt);
        for (int i = 0; i < nt * QHC; i++) q->inj[i] = 2.0f * sigm(q->inj[i] / QHC);
    }
}

static void deltanet(Qwen *q, QLayer *L, int nt) {
    static float ba_all[QB][2 * DN_VH];
    qmm(q->big, 12288, &L->qkvz, 0, 12288, q->m, QH, nt);
    qmm(&ba_all[0][0], 2 * DN_VH, &L->ba, 0, 2 * DN_VH, q->m, QH, nt);
    for (int t = 0; t < nt; t++) {  // the recurrence is sequential over tokens
        float *qkvz = q->big + (size_t)t * 12288, *c = q->big2 + (size_t)t * 12288, *ba = ba_all[t];
        float *st = L->conv_st;  // previous 3 inputs, oldest first
        for (int ch = 0; ch < 8192; ch++) {
            const float *w = L->conv + ch * 4;
            c[ch] = silu_f(w[0] * st[ch] + w[1] * st[8192 + ch] + w[2] * st[16384 + ch] + w[3] * qkvz[ch]);
            st[ch] = st[8192 + ch], st[8192 + ch] = st[16384 + ch], st[16384 + ch] = qkvz[ch];
        }
        float *qq = c, *kk = c + DN_KH * DN_D, *vv = c + 2 * DN_KH * DN_D, *z = qkvz + 8192, *o = qkvz;  // o reuses qkv
        for (int h = 0; h < DN_KH; h++) {
            float *a = qq + h * DN_D, *b = kk + h * DN_D;
            float ra = 1.0f / sqrtf(dot(a, a, DN_D) + 1e-6f) / sqrtf((float)DN_D), rb = 1.0f / sqrtf(dot(b, b, DN_D) + 1e-6f);
            for (int i = 0; i < DN_D; i++) a[i] *= ra, b[i] *= rb;
        }
#pragma omp parallel for
        for (int h = 0; h < DN_VH; h++) {  // GGUF tiled order: v head h uses q/k head h % 16
            const float *kh = kk + (h % DN_KH) * DN_D, *qh = qq + (h % DN_KH) * DN_D, *vh = vv + h * DN_D;
            float *S = L->S + (size_t)h * DN_D * DN_D, mem[DN_D] = {0}, d[DN_D], out[DN_D] = {0};
            float beta = sigm(ba[h]), decay = expf(L->ssm_a[h] * softplus_f(ba[DN_VH + h] + L->dt[h]));
            for (int i = 0; i < DN_D; i++)
                for (int j = 0; j < DN_D; j++) S[i * DN_D + j] *= decay, mem[j] += S[i * DN_D + j] * kh[i];
            for (int j = 0; j < DN_D; j++) d[j] = (vh[j] - mem[j]) * beta;
            for (int i = 0; i < DN_D; i++)
                for (int j = 0; j < DN_D; j++) S[i * DN_D + j] += kh[i] * d[j], out[j] += S[i * DN_D + j] * qh[i];
            float r = 1.0f / sqrtf(dot(out, out, DN_D) / DN_D + 1e-6f);
            for (int j = 0; j < DN_D; j++) o[h * DN_D + j] = out[j] * r * L->ssm_norm[j] * sigm(z[h * DN_D + j]);
        }
        if (q->snap && t < QSNAP_MAX) {
            memcpy(L->snap_conv + (size_t)t * 3 * 8192, L->conv_st, 3 * 8192 * sizeof(float));
            memcpy(L->snap_S + (size_t)t * DN_VH * DN_D * DN_D, L->S, (size_t)DN_VH * DN_D * DN_D * sizeof(float));
        }
    }
    qmm(q->y, QH, &L->ssm_out, 0, QH, q->big, 12288, nt);
}

static void rope_head(const Qwen *q, float *x, int pos) {  // rotate-half on the first 64 dims
    for (int i = 0; i < FA_D / 8; i++) {
        float a = pos * q->rope_inv[i], cr = cosf(a), sr = sinf(a), x0 = x[i], x1 = x[i + FA_D / 8];
        x[i] = x0 * cr - x1 * sr;
        x[i + FA_D / 8] = x1 * cr + x0 * sr;
    }
}

// ponytail: full causal attention; the QSA indexer only matters past 2048 tokens (see SPEC).
static void full_attn(Qwen *q, QLayer *L, int nt, int pos0) {
    const int KV = FA_KV * FA_D;
    float *kc0 = L->kc + (size_t)pos0 * KV, *vc0 = L->vc + (size_t)pos0 * KV;
    qmm(q->big, 12288, &L->wq, 0, FA_H * 2 * FA_D, q->m, QH, nt);
    qmm(kc0, KV, &L->wk, 0, KV, q->m, QH, nt);
    qmm(vc0, KV, &L->wv, 0, KV, q->m, QH, nt);
    for (int t = 0; t < nt; t++) {
        int pos = pos0 + t, rp = pos + L->rope_off;  // pos = cache slot, rp = RoPE position
        float *qg = q->big + (size_t)t * 12288, *kc = kc0 + (size_t)t * KV, *out = q->big2 + (size_t)t * 12288;
        for (int h = 0; h < FA_H; h++) rms_w(qg + h * 2 * FA_D, qg + h * 2 * FA_D, L->q_norm, FA_D), rope_head(q, qg + h * 2 * FA_D, rp);
        for (int h = 0; h < FA_KV; h++) rms_w(kc + h * FA_D, kc + h * FA_D, L->k_norm, FA_D), rope_head(q, kc + h * FA_D, rp);
#pragma omp parallel for
        for (int h = 0; h < FA_H; h++) {
            const float *qh = qg + h * 2 * FA_D, *gate = qh + FA_D;
            float *att = q->att + (size_t)h * q->ctx, *o = out + h * FA_D;
            size_t kvo = (size_t)(h / (FA_H / FA_KV)) * FA_D;
            for (int s = 0; s <= pos; s++) att[s] = dot(qh, L->kc + (size_t)s * KV + kvo, FA_D) / sqrtf((float)FA_D);
            softmax(att, pos + 1);
            memset(o, 0, FA_D * sizeof(float));
            for (int s = 0; s <= pos; s++) {
                const float *v = L->vc + (size_t)s * KV + kvo;
                for (int i = 0; i < FA_D; i++) o[i] += att[s] * v[i];
            }
            for (int i = 0; i < FA_D; i++) o[i] *= sigm(gate[i]);
        }
    }
    qmm(q->y, QH, &L->wo, 0, QH, q->big2, 12288, nt);
}

// Cache-aware routing (CECAR-style, GALAXY_CACHE_BIAS=b, default 0 = exact model): among each token's top
// CACHE_CAND experts, pick by log p + b * (share of the expert's pages already in RAM). Mixing weights stay the
// model's own p, renormalised over the picked 8. Trades a little quality for fewer storage reads (measure: --qwen-ppl).
#define CACHE_CAND 16
static float cache_bias;
static int cache_keep;  // GALAXY_CACHE_KEEP=n: the model's own top n experts are always kept (default 0)
static long cache_hit, cache_all;  // picked experts fully in RAM / all picked (printed with the profile)
static double miss_mb, load_s;     // expert MB not in RAM when picked; seconds in the expert-load step

static float ram_share(const QT *t, int64_t r0, int64_t n) {
    static uintptr_t page;
    static unsigned char vec[4096];
    if (!page) page = (uintptr_t)sysconf(_SC_PAGESIZE);
    uintptr_t a = (uintptr_t)(t->data + (size_t)r0 * t->row_bytes), b = a + (size_t)n * t->row_bytes;
    a &= ~(page - 1);
    size_t np = (b - a + page - 1) / page, in = 0;
    if (np > sizeof vec || mincore((void *)a, b - a, vec)) return 0.0f;
    for (size_t i = 0; i < np; i++) in += vec[i] & 1;
    return (float)in / np;
}

static float expert_ram(const QLayer *L, int e) {
    return (ram_share(&L->gate_e, (int64_t)e * QFF, QFF) + ram_share(&L->up_e, (int64_t)e * QFF, QFF) +
            ram_share(&L->down_e, (int64_t)e * QH, QH)) / 3.0f;
}

// MoE for nt tokens. Each token: its 8 routed experts + the shared expert (slot QTOP). The union of the
// tokens' experts is computed in two parallel loops (gate/up, down); every expert row is read once.
static void moe(Qwen *q, QLayer *L, int nt) {
    static float p[QB][QEXP], sg[QB], wt[QB][QTOP + 1], gu[QB][QTOP + 1][2 * QFF], od[QB][QTOP + 1][QH], h[QFF];
    static int top[QB][QTOP];
    static XQ xm[QB], xh[QB][QTOP + 1];
    // unit u: expert ue[u] (-1 = shared), used by nmem[u] (token, slot) pairs
    static int ue[QB * QTOP + 1], nmem[QB * QTOP + 1], mt[QB * QTOP + 1][QB], mk[QB * QTOP + 1][QB];
    qmm(&p[0][0], QEXP, &L->router, 0, QEXP, q->m, QH, nt);
    qmm(sg, 1, &L->shg, 0, 1, q->m, QH, nt);
    int nu = 0;
    for (int t = 0; t < nt; t++) {
        softmax(p[t], QEXP);
        int nc = cache_bias > 0 ? CACHE_CAND : QTOP, cand[CACHE_CAND];
        float score[CACHE_CAND], ram[CACHE_CAND];
        for (int k = 0; k < nc; k++) {  // top nc by p, highest first
            int best = -1;
            for (int e = 0; e < QEXP; e++) {
                int used = 0;
                for (int j = 0; j < k; j++) used |= cand[j] == e;
                if (!used && (best < 0 || p[t][e] > p[t][best])) best = e;
            }
            cand[k] = best;
            ram[k] = cache_bias > 0 ? expert_ram(L, best) : 1.0f;
            score[k] = k < cache_keep ? 1e30f - k : logf(p[t][best] + 1e-30f) + cache_bias * ram[k];
        }
        float sum = 0.0f;
        for (int k = 0; k < QTOP; k++) {  // top 8 by score (= by p when the bias is 0)
            int best = k;
            for (int j = k + 1; j < nc; j++)
                if (score[j] > score[best]) best = j;
            int c = cand[best];
            float sc = score[best], r = ram[best];
            cand[best] = cand[k], score[best] = score[k], ram[best] = ram[k];
            cand[k] = c, score[k] = sc, ram[k] = r;
            top[t][k] = c;
            sum += p[t][c];
            cache_hit += r >= 0.999f, cache_all++;
            miss_mb += (1.0f - r) * ((double)QFF * (L->gate_e.row_bytes + L->up_e.row_bytes) + (double)QH * L->down_e.row_bytes) / 1e6;
        }
        for (int k = 0; k < QTOP; k++) {
            wt[t][k] = p[t][top[t][k]] / sum;
            int u = 0;
            while (u < nu && ue[u] != top[t][k]) u++;
            if (u == nu) ue[nu] = top[t][k], nmem[nu++] = 0;
            mt[u][nmem[u]] = t, mk[u][nmem[u]++] = k;
        }
        wt[t][QTOP] = sigm(sg[t]);
        quant_x(&xm[t], q->m + (size_t)t * QH, QH);
    }
    ue[nu] = -1, nmem[nu] = nt;  // shared expert, all tokens
    for (int t = 0; t < nt; t++) mt[nu][t] = t, mk[nu][t] = QTOP;
    nu++;
    double tl = now_s();
    for (int u = 0; u < nu - 1; u++) {  // start reading all routed experts from storage at once
        qt_prefetch(&L->gate_e, (int64_t)ue[u] * QFF, QFF);
        qt_prefetch(&L->up_e, (int64_t)ue[u] * QFF, QFF);
        qt_prefetch(&L->down_e, (int64_t)ue[u] * QH, QH);
    }
    load_s += now_s() - tl;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < nu * 2 * QFF; i++) {
        int u = i / (2 * QFF), r = i % (2 * QFF), sh = ue[u] < 0;
        const QT *w = r < QFF ? (sh ? &L->gate_s : &L->gate_e) : (sh ? &L->up_s : &L->up_e);
        int64_t row = (sh ? 0 : (int64_t)ue[u] * QFF) + r % QFF;
        for (int j = 0; j < nmem[u]; j++) gu[mt[u][j]][mk[u][j]][r] = row_dot(w, row, q->m + (size_t)mt[u][j] * QH, &xm[mt[u][j]]);
    }
    for (int t = 0; t < nt; t++)
        for (int k = 0; k <= QTOP; k++) {
            for (int i = 0; i < QFF; i++) h[i] = silu_f(gu[t][k][i]) * gu[t][k][QFF + i];
            memcpy(gu[t][k], h, sizeof h);  // keep h for the slow path (row_dot needs the floats)
            quant_x(&xh[t][k], h, QFF);
        }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < nu * QH; i++) {
        int u = i / QH, r = i % QH, sh = ue[u] < 0;
        const QT *w = sh ? &L->down_s : &L->down_e;
        int64_t row = (sh ? 0 : (int64_t)ue[u] * QH) + r;
        for (int j = 0; j < nmem[u]; j++) {
            int t = mt[u][j], k = mk[u][j];
            od[t][k][r] = row_dot(w, row, gu[t][k], &xh[t][k]);
        }
    }
    for (int t = 0; t < nt; t++)
        for (int i = 0; i < QH; i++) {
            float a = 0.0f;
            for (int k = 0; k <= QTOP; k++) a += wt[t][k] * od[t][k][i];
            q->y[(size_t)t * QH + i] = a;
        }
}

static void ple(Qwen *q, QLayer *L, int tok, int t) {
    float *X = q->X + (size_t)t * QX;
    int64_t hist[3] = {tok, L->p1, L->p1 == QEOS ? QEOS : L->p2};  // eos once the walk back crosses an eos
    L->p2 = L->p1, L->p1 = tok;
    float E[QH], *key = q->big + (size_t)t * 12288, *gv = q->Xn + (size_t)t * QX, *gvn = q->big2 + (size_t)t * 12288, val[QH];
    for (int n = 2, head = 0; n <= 3; n++) {
        uint64_t mix = (uint64_t)hist[0] * (uint64_t)q->ple_mult[0];  // int64 wraparound, as torch.long
        for (int j = 1; j < n; j++) mix ^= (uint64_t)hist[j] * (uint64_t)q->ple_mult[j];
        for (int k = 0; k < 8; k++, head++) {
            int64_t r = (int64_t)mix % q->ple_size[head];
            if (r < 0) r += q->ple_size[head];
            deq_row(&q->ple_embd, q->ple_off[head] + r, E + head * 128);
        }
    }
    qmv(key, &L->ple_key, 0, QX, E);
    grp_norm(key, key, L->ple_nk);
    qmv(val, &L->ple_val, 0, QH, E);
    float qn[QX];
    grp_norm(qn, X, L->ple_nq);
    for (int k = 0; k < QHC; k++) {
        float gt = dot(key + k * QH, qn + k * QH, QH) / sqrtf((float)QH);
        gt = (gt > 0 ? 1.0f : gt < 0 ? -1.0f : 0.0f) * sqrtf(fmaxf(fabsf(gt), 1e-6f));
        for (int i = 0; i < QH; i++) gv[k * QH + i] = sigm(gt) * val[i];
    }
    grp_norm(gvn, gv, L->ple_nc);
    float *st = L->ple_st;  // previous 9 normed values, oldest first; taps t-9, t-6, t-3, t
    for (int i = 0; i < QX; i++) {
        const float *w = L->ple_conv + i * 4;
        float c = w[0] * st[i] + w[1] * st[3 * QX + i] + w[2] * st[6 * QX + i] + w[3] * gvn[i];
        X[i] += gv[i] + silu_f(c);
    }
    memmove(st, st + QX, 8 * QX * sizeof(float));
    memcpy(st + 8 * QX, gvn, QX * sizeof(float));
    if (q->snap && t < QSNAP_MAX) {
        memcpy(L->snap_ple + (size_t)t * 9 * QX, st, 9 * QX * sizeof(float));
        L->snap_p[t][0] = L->p1, L->snap_p[t][1] = L->p2;
    }
}

// Tried 2026-12-10: prefetching the next layer's guessed experts (its router on this layer's input) made it slower
// (5.0 -> 3.5 tok/s): wrong guesses waste storage reads and evict useful experts. Removed.
// Tried: MADV_RANDOM on the whole mapping: no clear change (run-to-run noise 4.4-5.5 tok/s). Removed.
// Tried 2026-12-11: 8 threads MADV_POPULATE_READ on the picked experts instead of WILLNEED: slower (avg 4.6 vs 6.6 tok/s,
// 3 pairs of 128 tokens), more experts pushed out of RAM; both read ~1 GB/s from storage. Removed.

static double now_s(void);
static double prof[6];  // seconds: ple, hc, deltanet, attention, moe, head
static const char *PROF_NAME[6] = {"ple", "hc", "deltanet", "attention", "moe", "head"};
#define PROF(i, stmt) do { double t_ = now_s(); stmt; prof[i] += now_s() - t_; } while (0)

static void add_inj(Qwen *q, int nt) {  // X_t += inj_t[k] * y_t on each stream k
    for (int t = 0; t < nt; t++)
        for (int k = 0; k < QHC; k++)
            for (int i = 0; i < QH; i++) q->X[(size_t)t * QX + k * QH + i] += q->inj[t * QHC + k] * q->y[(size_t)t * QH + i];
}

// One decoder layer for the nt tokens in q->X (positions pos0..).
static void qwen_layer(Qwen *q, QLayer *L, const int *toks, int nt, int pos0) {
    if (L->ple) for (int t = 0; t < nt; t++) PROF(0, ple(q, L, toks[t], t));
    PROF(1, gated_res(q, nt, L->hc_norm[0], &L->hc_down[0], &L->hc_up[0], 1));
    if (L->full) PROF(3, full_attn(q, L, nt, pos0));
    else PROF(2, deltanet(q, L, nt));
    add_inj(q, nt);
    PROF(1, gated_res(q, nt, L->hc_norm[1], &L->hc_down[1], &L->hc_up[1], 1));
    PROF(4, moe(q, L, nt));
    add_inj(q, nt);
}

static void dump_floats(const char *dir, const char *name, const float *x, size_t n) {
    char p[512];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "wb");
    if (!f || fwrite(x, sizeof(float), n, f) != n) die("cannot write dump");
    fclose(f);
}

// nt tokens (nt <= QB) at positions pos0..pos0+nt-1. Logits of the last nlog tokens go to q->logits
// (row i = token nt-nlog+i). After the call q->X holds each token's wide residual (input of MTP).
// dump_dir: write the last token's X after each layer and its logits (for checks).
static float *qwen_forward(Qwen *q, const int *toks, int nt, int pos0, int nlog, const char *dump_dir) {
    if (nt < 1 || nt > QB || nlog < 0 || nlog > nt) die("qwen: bad batch");
    if (pos0 + nt > q->ctx) die("qwen: context full");
    for (int t = 0; t < nt; t++) {
        if (toks[t] < 0 || toks[t] >= q->tok_embd.rows) die("qwen: token id out of range");
        float *X = q->X + (size_t)t * QX;
        deq_row(&q->tok_embd, toks[t], X);
        for (int k = 1; k < QHC; k++) memcpy(X + k * QH, X, QH * sizeof(float));
    }
    for (int l = 0; l < q->n_layers; l++) {
        qwen_layer(q, &q->L[l], toks, nt, pos0);
        if (dump_dir) {
            char name[32];
            snprintf(name, sizeof name, "x_%d.bin", l);
            dump_floats(dump_dir, name, q->X + (size_t)(nt - 1) * QX, QX);
        }
    }
    if (nlog) {
        PROF(5, gated_res(q, nt, q->out_norm, &q->out_down, &q->out_up, 0);
             qmm(q->logits, q->vocab, &q->output, 0, q->vocab, q->m + (size_t)(nt - nlog) * QH, QH, nlog));
        if (dump_dir) dump_floats(dump_dir, "logits.bin", q->logits + (size_t)(nlog - 1) * q->vocab, q->vocab);
    }
    return q->logits;
}

static float *qwen_step(Qwen *q, int tok, int pos, const char *dump_dir) { return qwen_forward(q, &tok, 1, pos, 1, dump_dir); }

// ---------------------------------------------------------------- MTP + speculative decoding (stage 5)

static double spec_t[5];  // seconds: drafts, verify, restore, mtp catch-up, other
// Measured 2026-12-10 (phone, 2 drafts): exact (same tokens as plain greedy), 1.1-1.3 drafts accepted per step, but
// SLOWER than plain decoding: verifying 3 tokens costs ~570 ms vs ~250 ms for one, because each token routes to its own
// 8 experts and expert reads from storage are the bottleneck. RoPE slot+1 vs slot+0 and per-stream vs whole hnorm
// gave the same acceptance; kept HF's choices (slot+1, per stream). So -d is off by default.

// MTP layer for nt entries: entry t = (wide residual h[t] of the main model at position slot0+t, token toks[t]
// at position slot0+t+1). Writes MTP cache slots slot0.. . After the call q->X holds each entry's MTP residual
// (the h of the next draft step). nlog: logits of the last nlog entries in q->logits.
static float *mtp_forward(Qwen *q, const float *h, const int *toks, int nt, int slot0, int nlog) {
    static float cat[QB][QHC][2 * QH];
    if (slot0 + nt > q->ctx) die("qwen: context full");
    for (int t = 0; t < nt; t++) {
        float e[QH], hn[QX];
        deq_row(&q->tok_embd, toks[t], e);
        rms_w(e, e, q->mtp_enorm, QH);
        grp_norm(hn, h + (size_t)t * QX, q->mtp_hnorm);  // per stream, as HF MtpLayerHC
        for (int k = 0; k < QHC; k++) {
            memcpy(cat[t][k], e, QH * sizeof(float));
            memcpy(cat[t][k] + QH, hn + k * QH, QH * sizeof(float));
        }
    }
    qmm(q->X, QH, &q->mtp_eh, 0, QH, &cat[0][0][0], 2 * QH, nt * QHC);  // row t*4+k lands at X[t*QX + k*QH]
    qwen_layer(q, q->mtp, toks, nt, slot0);
    if (nlog) {
        gated_res(q, nt, q->mtp_norm, &q->mtp_down, &q->mtp_up, 0);
        qmm(q->logits, q->vocab, &q->output, 0, q->vocab, q->m + (size_t)(nt - nlog) * QH, QH, nlog);
    }
    return q->logits;
}

static int argmax_f(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

// Greedy generation with MTP drafts. Writes up to max_out tokens to out; returns the count.
// Output is the same as plain greedy decoding (the main model checks every draft).
// stats[0] = steps, stats[1] = drafts accepted.
static int qwen_generate_spec(Qwen *q, const int *ids, int n, int max_out, int ndraft, int *out, int stop1, int stop2,
                              int *stats, void (*emit)(int)) {
    static float hbuf[QB + 1][QX];
    if (!q->mtp) die("qwen: no MTP layer in the model file");
    if (ndraft < 1 || ndraft + 1 > QSNAP_MAX || ndraft + 1 > QB) die("qwen: bad draft count");
    float *lg = NULL;
    for (int p0 = 0; p0 < n; p0 += QB) {  // prompt: main model, then the MTP cache entries (h_p, x_{p+1})
        int nt = n - p0 < QB ? n - p0 : QB;
        lg = qwen_forward(q, ids + p0, nt, p0, p0 + nt == n, NULL);
        memcpy(hbuf, q->X, (size_t)nt * QX * sizeof(float));
        int ne = p0 + nt == n ? nt - 1 : nt;  // the last prompt position pairs with the first new token
        if (ne > 0) mtp_forward(q, &hbuf[0][0], ids + p0 + 1, ne, p0, 0);
        if (p0 + nt == n) memcpy(hbuf[0], hbuf[nt - 1], QX * sizeof(float));
    }
    int x = argmax_f(lg, q->vocab), pos = n, nout = 0;  // x sits at position pos; hbuf[0] = h at pos - 1
    out[nout++] = x;
    if (emit) emit(x);
    stats[0] = stats[1] = 0;
    while (nout < max_out && x != stop1 && x != stop2) {
        if (pos + ndraft + 1 > q->ctx) break;
        int batch[QB], d = 0;
        batch[0] = x;
        // drafts: MTP(h_{pos-1}, x) -> d_1, then chain on the MTP residual
        float hcur[QX];
        memcpy(hcur, hbuf[0], sizeof hcur);
        double ta = now_s();
        for (d = 0; d < ndraft; d++) {
            float *dl = mtp_forward(q, hcur, &batch[d], 1, pos - 1 + d, 1);
            batch[d + 1] = argmax_f(dl, q->vocab);
            memcpy(hcur, q->X, sizeof hcur);
        }
        double tb = now_s();
        // verify: main model on [x, d_1..d_k] at positions pos..pos+k, logits for all
        float *vl = qwen_forward(q, batch, ndraft + 1, pos, ndraft + 1, NULL);
        double tc = now_s();
        memcpy(hbuf, q->X, (size_t)(ndraft + 1) * QX * sizeof(float));
        int j = 0, a = 0;
        for (;;) {
            a = argmax_f(vl + (size_t)j * q->vocab, q->vocab);  // main model's token after batch[j]
            if (j < ndraft && a == batch[j + 1]) j++;
            else break;
        }
        stats[0]++, stats[1] += j;
        if (j < ndraft) qwen_restore(q, j);  // drop the state of the rejected drafts
        double td = now_s();
        // MTP cache: real entries (h of batch i, token batch i+1) for i < j (draft entries used MTP's own h)
        if (j > 0) mtp_forward(q, &hbuf[0][0], batch + 1, j, pos, 0);
        double te = now_s();
        spec_t[0] += tb - ta, spec_t[1] += tc - tb, spec_t[2] += td - tc, spec_t[3] += te - td;
        for (int i = 1; i <= j && nout < max_out; i++) {
            out[nout++] = batch[i];
            if (emit) emit(batch[i]);
            if (batch[i] == stop1 || batch[i] == stop2) return nout;
        }
        if (nout >= max_out) break;
        out[nout++] = a;
        if (emit) emit(a);
        memcpy(hbuf[0], hbuf[j], QX * sizeof(float));  // h at the position of the last accepted token
        x = a;
        pos += j + 1;
    }
    return nout;
}

// ---------------------------------------------------------------- sampling

static unsigned long long rng_state = 42;

static float rng_f32(void) {  // xorshift64*
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return ((rng_state * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
}

// ponytail: temperature only, no top-p. Add top-p if output rambles at temp > 0.
static int sample(float *logits, int n, float temp) {
    int best = 0;
    if (temp <= 0.0f) {
        for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
    for (int i = 0; i < n; i++) logits[i] /= temp;
    softmax(logits, n);
    float r = rng_f32(), cdf = 0.0f;
    for (int i = 0; i < n; i++) { cdf += logits[i]; if (r < cdf) return i; }
    return n - 1;
}

// Qwen-style sampling, in Hugging Face order: presence penalty, temperature, top-k, top-p.
// Defaults from Qwen4 generation_config.json: temp 1.0, top_k 20, top_p 0.95.
typedef struct { float temp, top_p, presence; int top_k; } SampleCfg;
#define TOPK_MAX 256

// seen: 1 byte per vocab entry, nonzero = already generated (presence penalty); may be NULL.
static int sample_qwen(const float *logits, int n, const SampleCfg *c, const unsigned char *seen) {
    int k = c->top_k <= 0 || c->top_k > TOPK_MAX ? TOPK_MAX : c->top_k;
    if (k > n) k = n;
    int id[TOPK_MAX];
    float v[TOPK_MAX];
    int m = 0;  // top-k kept sorted, highest first
    for (int i = 0; i < n; i++) {
        float x = logits[i] - (seen && seen[i] ? c->presence : 0.0f);
        if (m == k && x <= v[m - 1]) continue;
        int j = m < k ? m++ : m - 1;
        while (j > 0 && v[j - 1] < x) v[j] = v[j - 1], id[j] = id[j - 1], j--;
        v[j] = x, id[j] = i;
    }
    if (c->temp <= 0.0f || k == 1) return id[0];
    double p[TOPK_MAX], sum = 0;
    for (int j = 0; j < m; j++) sum += p[j] = exp((v[j] - v[0]) / c->temp);
    double keep = 0;
    int cut = m;
    for (int j = 0; j < m; j++) {  // smallest prefix whose probability reaches top_p
        keep += p[j] / sum;
        if (keep >= c->top_p) { cut = j + 1; break; }
    }
    double tot = 0;
    for (int j = 0; j < cut; j++) tot += p[j];
    double r = rng_f32() * tot, acc = 0;
    for (int j = 0; j < cut; j++) if ((acc += p[j]) > r) return id[j];
    return id[cut - 1];
}

// ---------------------------------------------------------------- Qwen4 chat format (encoding_qwen4.py)
// <|im_start|>system\nReasoning effort is set to E.<|im_end|>\n   (first turn only)
// <|im_start|>user\n TEXT <|im_end|>\n<|im_start|>assistant\n<think>   (+ </think> when E = off)
// TEXT is data (special-looking text stays plain); the rest is protocol (specials recognized).

static int chat_seg(const QTok *t, const char *text, int allow_special, int *out) { return qtok_encode(t, text, allow_special, out); }

// Token ids for one user turn. first: also the system line. ids needs room for strlen(user) + 64.
static int chat_turn(const QTok *t, const char *effort, const char *user, int first, int *ids) {
    int n = 0;
    char sys[96];
    if (first) {
        n += chat_seg(t, "<|im_start|>system\n", 1, ids + n);
        snprintf(sys, sizeof sys, "Reasoning effort is set to %s.", effort);
        n += chat_seg(t, sys, 0, ids + n);
        n += chat_seg(t, "<|im_end|>\n", 1, ids + n);
    }
    n += chat_seg(t, "<|im_start|>user\n", 1, ids + n);
    n += chat_seg(t, user, 0, ids + n);
    n += chat_seg(t, "<|im_end|>\n<|im_start|>assistant\n<think>", 1, ids + n);
    if (!strcmp(effort, "off")) n += chat_seg(t, "</think>", 1, ids + n);
    return n;
}

// ---------------------------------------------------------------- self-test

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "selftest FAIL: %s (line %d)\n", #cond, __LINE__); return 1; } } while (0)

static int selftest(const char *tok_path) {
    float a[37], b[37];
    for (int i = 0; i < 37; i++) { a[i] = (float)i; b[i] = 1.0f; }
    CHECK(fabsf(dot(a, b, 37) - 666.0f) < 1e-3f);  // NEON body + scalar tail

    float w[6] = {1, 2, 3, 4, 5, 6}, x[3] = {1, 1, 1}, y[2];
    matmul(y, x, w, 3, 2);
    CHECK(y[0] == 6.0f && y[1] == 15.0f);

    float v[2] = {3, 4}, ones[2] = {1, 1}, r[2];
    rmsnorm(r, v, ones, 2);
    CHECK(fabsf(r[0] - 3.0f / sqrtf(12.5f)) < 1e-4f && fabsf(r[1] - 4.0f / sqrtf(12.5f)) < 1e-4f);

    float sm[3] = {1, 2, 3};
    softmax(sm, 3);
    CHECK(fabsf(sm[0] + sm[1] + sm[2] - 1.0f) < 1e-5f && sm[0] < sm[1] && sm[1] < sm[2]);

    float q[4] = {1, 2, 3, 4};
    rope(q, 4, 4, 7);
    CHECK(fabsf(q[0] * q[0] + q[1] * q[1] - 5.0f) < 1e-4f);    // rotation keeps length
    CHECK(fabsf(q[2] * q[2] + q[3] * q[3] - 25.0f) < 1e-3f);

    if (tok_path) {
        Tokenizer t;
        tokenizer_load(&t, tok_path, 32000);
        const char *text = "I believe the meaning of life is";
        int ids[64], expect[] = {1, 306, 4658, 278, 6593, 310, 2834, 338};
        int n = encode(&t, text, ids);
        printf("tokens:");
        for (int i = 0; i < n; i++) printf(" %d", ids[i]);
        printf("\n");
        CHECK(n == 8 && memcmp(ids, expect, sizeof(expect)) == 0);  // known Llama-2 tokenizer ids
        char back[128] = "";
        for (int i = 1; i < n; i++) strcat(back, decode(&t, ids[i - 1], ids[i]));
        CHECK(strcmp(back, text) == 0);
    }
    printf("selftest OK\n");
    return 0;
}

static int expect_ids(const QTok *t, const char *text, int allow_special, const int *want, int nw) {
    int *ids = xcalloc(strlen(text) + 1, sizeof(int));
    int n = qtok_encode(t, text, allow_special, ids);
    int ok = n == nw && !memcmp(ids, want, nw * sizeof(int));
    if (!ok) {
        fprintf(stderr, "got:");
        for (int i = 0; i < n; i++) fprintf(stderr, " %d", ids[i]);
        fprintf(stderr, "\n");
    }
    free(ids);
    return ok;
}

#define WANT(text, allow, ...) do { static const int w_[] = {__VA_ARGS__}; \
    CHECK(expect_ids(&t, text, allow, w_, (int)(sizeof w_ / sizeof *w_))); } while (0)

// Expected ids come from the official Qwen4 README-tokenizer.md, except the last two (hand-derived from the regex).
static int selftest_qwen(const char *gguf_path) {
    Gguf g;
    gguf_open(&g, gguf_path);
    QTok t;
    qtok_load(&t, &g);
    CHECK(t.n == 248320 && t.n_base == 248044);
    WANT("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n", 1,
         248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198);
    WANT("Write a Python function to merge two sorted linked lists. <think>", 0,
         7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29);
    WANT("<|im_end|>\n<|im_start|>assistant\n<think>", 1, 248046, 198, 248045, 74455, 198, 248068);
    WANT("lists. <think>", 1, 17051, 13, 220, 248068);  // "lists" without a space is 17051
    WANT(" 12345", 0, 220, 16, 17, 18, 19, 20);
    const char *rt = "Hello 世界! café\r\n\n\tx  y 'LL don't ÀÉ 😀 \xff end  ";
    int ids[256];
    int n = qtok_encode(&t, rt, 0, ids);
    char *back = qtok_decode(&t, ids, n);
    CHECK(strcmp(back, rt) == 0);
    free(back);
    // chat format: the official README-tokenizer.md example (reasoning effort high, one user turn)
    {
        int ids[128];
        int n = chat_turn(&t, "high", "Write a Python function to merge two sorted linked lists. <think>", 1, ids);
        static const int want[] = {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
                                   198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
                                   248046, 198, 248045, 74455, 198, 248068};
        CHECK(n == (int)(sizeof want / sizeof *want) && !memcmp(ids, want, sizeof want));
    }
    // sampler: greedy cases, then the odds of a top-k / top-p draw
    {
        static float lg[1000];
        for (int i = 0; i < 1000; i++) lg[i] = -20.0f;
        lg[7] = logf(0.5f), lg[3] = logf(0.3f), lg[9] = logf(0.2f);
        SampleCfg g = {1.0f, 1.0f, 0.0f, 1};
        CHECK(sample_qwen(lg, 1000, &g, NULL) == 7);
        SampleCfg cold = {0.0f, 0.95f, 0.0f, 20};
        CHECK(sample_qwen(lg, 1000, &cold, NULL) == 7);
        unsigned char seen[1000] = {0};
        seen[7] = 1;
        SampleCfg pen = {0.0f, 0.95f, 2.0f, 20};
        CHECK(sample_qwen(lg, 1000, &pen, seen) == 3);  // presence penalty moves the top token down
        SampleCfg tp = {1.0f, 0.75f, 0.0f, 20};          // top_p 0.75 keeps ids 7 and 3: odds 0.625 / 0.375
        int cnt[1000] = {0};
        for (int i = 0; i < 20000; i++) cnt[sample_qwen(lg, 1000, &tp, NULL)]++;
        CHECK(cnt[9] == 0 && fabsf(cnt[7] / 20000.0f - 0.625f) < 0.02f && fabsf(cnt[3] / 20000.0f - 0.375f) < 0.02f);
        SampleCfg tk = {1.0f, 1.0f, 0.0f, 2};            // top_k 2: same two tokens
        for (int i = 0; i < 1000; i++) cnt[i] = 0;
        for (int i = 0; i < 20000; i++) cnt[sample_qwen(lg, 1000, &tk, NULL)]++;
        CHECK(cnt[9] == 0 && fabsf(cnt[7] / 20000.0f - 0.625f) < 0.02f);
    }
    printf("selftest-qwen OK\n");
    return 0;
}

// ---------------------------------------------------------------- main

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static void usage(void) {
    fprintf(stderr,
            "usage: engine <model.bin> <tokenizer.bin> [-t temp] [-n steps] [-i prompt] [-s seed]\n"
            "       engine --selftest [tokenizer.bin]\n"
            "       engine --selftest-qwen <model.gguf>\n"
            "       engine --gguf <model.gguf>             (print header)\n"
            "       engine --qtok <model.gguf> <text>      (Qwen token ids, specials allowed)\n"
            "       engine --qwen <first.gguf> [-i prompt] [-n steps] [-t temp] [-s seed] [-d drafts]\n"
            "       engine --serve <first.gguf> [-c 2048]      (line protocol for the assistant service)\n"
            "       engine --chat <first.gguf> [-r off|low|high|xhigh] [-t 1.0] [-k 20] [-p 0.95] [-pp 0] [-n 1024] [-c 2048] [-s seed]\n"
            "       engine --qwen-dump <first.gguf> <dir> id...  (X after each layer + logits, last token)\n"
            "       engine --qwen-deq <first.gguf> <tensor> <row> (first 8 values and sum)\n");
    exit(1);
}

// Back to an empty conversation: clear the recurrent states (KV caches are overwritten from position 0).
static void qwen_reset(Qwen *q) {
    for (int l = 0; l < q->n_layers; l++) {
        QLayer *L = &q->L[l];
        if (!L->full) {
            memset(L->conv_st, 0, 3 * 8192 * sizeof(float));
            memset(L->S, 0, (size_t)DN_VH * DN_D * DN_D * sizeof(float));
        }
        if (L->ple) memset(L->ple_st, 0, 9 * QX * sizeof(float)), L->p1 = L->p2 = QEOS;
    }
}

static void unescape_nl(char *s) {  // "\n" typed as two characters -> newline
    char *o = s;
    for (; *s; s++) *o++ = s[0] == '\\' && s[1] == 'n' ? (s++, '\n') : *s;
    *o = 0;
}

// Interactive chat on stdin/stdout. Thinking goes to stderr (dim), the answer to stdout.
static int chat_main(int argc, char **argv) {
    const char *effort = "low";
    SampleCfg cfg = {1.0f, 0.95f, 0.0f, 20};
    int max_new = 1024, ctx = 2048;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-r")) effort = argv[i + 1];
        else if (!strcmp(argv[i], "-t")) cfg.temp = (float)atof(argv[i + 1]);
        else if (!strcmp(argv[i], "-k")) cfg.top_k = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-p")) cfg.top_p = (float)atof(argv[i + 1]);
        else if (!strcmp(argv[i], "-pp")) cfg.presence = (float)atof(argv[i + 1]);
        else if (!strcmp(argv[i], "-n")) max_new = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-c")) ctx = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-s")) rng_state = strtoull(argv[i + 1], NULL, 10) | 1;
        else usage();
    }
    if (strcmp(effort, "off") && strcmp(effort, "low") && strcmp(effort, "high") && strcmp(effort, "xhigh"))
        die("-r must be off, low, high or xhigh");
    if (ctx > 2048) fprintf(stderr, "note: past 2048 tokens Qwen4 uses sparse attention, which this engine skips\n");
    Qwen q;
    qwen_load(&q, argv[2], ctx);
    QTok t;
    qtok_load(&t, &q.g[0]);
    int think_end, tmp[8];
    if (qtok_encode(&t, "</think>", 1, tmp) != 1) die("chat: </think> is not one token");
    think_end = tmp[0];
    unsigned char *seen = xcalloc(q.vocab, 1);
    static char line[8192];
    int pos = 0, first = 1, open_turn = 0;  // open_turn: the last answer still needs its <|im_end|>
    int color = !getenv("NO_COLOR");     // NO_COLOR=1: no escape codes, thinking in [brackets] (old Windows consoles)
    const char *dim = color ? "\033[2m" : "[thinking] ", *undim = color ? "\033[0m" : " [/thinking]";
    int *ids = xcalloc(sizeof line + 128, sizeof(int));
    fprintf(stderr, "Galaxy chat (Qwen4-35B-A3B, reasoning %s). Type a message and press Enter.\n"
                    "/reset = new chat, /quit = exit.\n", effort);
    for (;;) {
        fprintf(stderr, "\n> ");
        fflush(stderr);
        if (!fgets(line, sizeof line, stdin)) break;
        line[strcspn(line, "\r\n")] = 0;
        if (!line[0]) continue;
        if (!strcmp(line, "/quit")) break;
        if (!strcmp(line, "/reset")) {
            qwen_reset(&q);
            pos = 0, first = 1, open_turn = 0;
            fprintf(stderr, "(new chat)\n");
            continue;
        }
        int n = 0;
        if (open_turn) ids[n++] = 248046;  // <|im_end|>
        if (!first) n += chat_seg(&t, "\n", 1, ids + n);
        n += chat_turn(&t, effort, line, first, ids + n);
        if (pos + n + max_new > ctx) {
            fprintf(stderr, "(conversation is full: type /reset to start a new chat)\n");
            continue;
        }
        float *logits = NULL;
        double t0 = now_s();
        for (int p0 = 0; p0 < n; p0 += QB) {
            int nt = n - p0 < QB ? n - p0 : QB;
            logits = qwen_forward(&q, ids + p0, nt, pos + p0, p0 + nt == n, NULL);
        }
        pos += n, first = 0, open_turn = 1;
        int thinking = strcmp(effort, "off") != 0, gen = 0;
        memset(seen, 0, q.vocab);
        if (thinking) fputs(dim, stderr);
        double t1 = now_s();
        while (gen < max_new) {
            int tok = sample_qwen(logits, q.vocab, &cfg, seen);
            if (tok == 248046 || tok == QEOS) break;  // the answer ends; <|im_end|> is added before the next turn
            seen[tok] = 1;
            gen++;
            if (tok == think_end && thinking) {
                thinking = 0;
                fprintf(stderr, "%s\n", undim);
            } else {
                char *s = qtok_decode(&t, &tok, 1);
                fputs(s, thinking ? stderr : stdout);
                fflush(thinking ? stderr : stdout);
                free(s);
            }
            logits = qwen_step(&q, tok, pos++, NULL);
        }
        if (thinking) fputs(undim, stderr);
        double t2 = now_s();
        fprintf(stderr, "\n%s[%d tokens in, %.1f s; %d tokens out, %.2f tok/s; %d of %d context used]%s\n", color ? "\033[2m" : "",
                n, t1 - t0, gen, gen / (t2 - t1 + 1e-9), pos, ctx, color ? "\033[0m" : "");
    }
    return 0;
}

// Line protocol on stdin/stdout for the assistant service (docs/plans/2026-12-10-assistant.md, Task 3).
// in : seg <special 0|1> <n>\n<n bytes> | run | gen <max> <temp> <top_k> <top_p> <presence> <seed> | mark | restore
//      | save <path> | load <path> (load also sets the base point; err stale = other model or does not fit)
//      | reset | status | quit
// out: ready <ctx> | ok ... | err <text> (err full = context would overflow) | t <id> <piece bytes as hex> ... done <reason> <count> <pos>
static int serve_main(int argc, char **argv) {
    int ctx = 2048;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-c")) ctx = atoi(argv[i + 1]);
        else usage();
    }
    if (ctx < 16) die("serve: -c too small");
    Qwen q;
    qwen_load(&q, argv[2], ctx);
    QTok t;
    qtok_load(&t, &q.g[0]);
    int pos = 0, npend = 0, cap = 4096, have_logits = 0;
    int *pend = xcalloc(cap, sizeof(int));
    unsigned char *seen = xcalloc(q.vocab, 1);
    float *logits = NULL;
    char line[256];
    printf("ready %d\n", ctx);
    fflush(stdout);
    while (fgets(line, sizeof line, stdin)) {
        char cmd[16] = "";
        sscanf(line, "%15s", cmd);
        if (!strcmp(cmd, "seg")) {
            int special, n;
            if (sscanf(line, "seg %d %d", &special, &n) != 2 || n < 0 || n > (1 << 24)) { printf("err bad seg\n"); fflush(stdout); continue; }
            char *buf = xcalloc(n + 1, 1);
            if (n && fread(buf, 1, n, stdin) != (size_t)n) die("serve: input ended inside a segment");
            int *ids = xcalloc(n + 3, sizeof(int)), k = qtok_encode(&t, buf, special != 0, ids);
            if (npend + k > cap) {
                while (npend + k > cap) cap *= 2;
                pend = realloc(pend, cap * sizeof(int));
                if (!pend) die("out of memory");
            }
            memcpy(pend + npend, ids, k * sizeof(int));
            npend += k;
            free(ids), free(buf);
            printf("ok %d\n", npend);
        } else if (!strcmp(cmd, "run")) {
            if (pos + npend > ctx) {
                npend = 0;
                printf("err full\n");
            } else {
                for (int p0 = 0; p0 < npend; p0 += QB) {
                    int nt = npend - p0 < QB ? npend - p0 : QB;
                    logits = qwen_forward(&q, pend + p0, nt, pos + p0, p0 + nt == npend, NULL);
                }
                if (npend) have_logits = 1;
                pos += npend, npend = 0;
                printf("ok %d\n", pos);
            }
        } else if (!strcmp(cmd, "gen")) {
            int max;
            unsigned long long seed;
            SampleCfg c;
            if (sscanf(line, "gen %d %f %d %f %f %llu", &max, &c.temp, &c.top_k, &c.top_p, &c.presence, &seed) != 6) {
                printf("err bad gen\n");
            } else if (!have_logits) {
                printf("err nothing to answer: append and run first\n");
            } else {
                if (seed) rng_state = seed | 1;
                memset(seen, 0, q.vocab);
                int count = 0;
                const char *reason = "length";
                while (count < max) {
                    int tok = sample_qwen(logits, q.vocab, &c, seen);
                    if (tok == 248046 || tok == QEOS) { reason = "stop"; break; }
                    if (pos >= ctx) break;
                    seen[tok] = 1;
                    char *s = qtok_decode(&t, &tok, 1);
                    size_t n = strlen(s);
                    printf("t %d ", tok);  // hex: survives any line-ending translation (adb on Windows)
                    for (size_t i = 0; i < n; i++) printf("%02x", (unsigned char)s[i]);
                    printf("\n");
                    fflush(stdout);
                    free(s);
                    logits = qwen_step(&q, tok, pos++, NULL);
                    count++;
                }
                have_logits = 0;  // the stop token is not fed; the caller appends the turn end and runs again
                printf("done %s %d %d\n", reason, count, pos);
            }
        } else if (!strcmp(cmd, "mark")) {
            qwen_mark(&q, pos);
            printf("ok %d\n", pos);
        } else if (!strcmp(cmd, "save") || !strcmp(cmd, "load")) {
            char path[4096];
            if (sscanf(line + 4, " %4095s", path) != 1) {
                printf("err missing path\n");
            } else if (cmd[0] == 's') {
                printf(qwen_save(&q, pos, path) ? "err cannot write\n" : "ok %d\n", pos);
            } else {
                int r = qwen_load_state(&q, path);
                if (r == -2) {
                    printf("err stale\n");
                } else if (r < 0) {
                    pos = 0, npend = 0, have_logits = 0;
                    printf("err cannot read\n");
                } else {
                    pos = r, npend = 0, have_logits = 0;
                    printf("ok %d\n", pos);
                }
            }
        } else if (!strcmp(cmd, "restore")) {
            int r = qwen_restore_mark(&q);
            if (r < 0) {
                printf("err no base point\n");
            } else {
                pos = r, npend = 0, have_logits = 0;
                printf("ok %d\n", pos);
            }
        } else if (!strcmp(cmd, "reset")) {
            qwen_reset(&q);
            pos = 0, npend = 0, have_logits = 0;
            printf("ok 0\n");
        } else if (!strcmp(cmd, "status")) {
            printf("ok %d %d\n", pos, ctx);
        } else if (!strcmp(cmd, "quit")) {
            break;
        } else {
            printf("err unknown command\n");
        }
        fflush(stdout);
    }
    return 0;
}

static QTok *emit_tok;
static void emit_token(int id) {
    if (id == 248046 || id == QEOS) return;
    char *s = qtok_decode(emit_tok, &id, 1);
    fputs(s, stdout);
    fflush(stdout);
    free(s);
}

static int qwen_main(int argc, char **argv) {
    float temp = 0.0f;
    int steps = 64, ctx = 2048, ndraft = 0;
    const char *prompt = "The capital of France is";
    for (int i = 3; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "-t") == 0) temp = (float)atof(argv[i + 1]);
        else if (strcmp(argv[i], "-d") == 0) ndraft = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "-n") == 0) steps = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "-i") == 0) unescape_nl(argv[i + 1]), prompt = argv[i + 1];
        else if (strcmp(argv[i], "-s") == 0) rng_state = strtoull(argv[i + 1], NULL, 10) | 1;
        else usage();
    }
    Qwen q;
    qwen_load(&q, argv[2], ctx);
    QTok t;
    qtok_load(&t, &q.g[0]);
    emit_tok = &t;
    int *ids = xcalloc(strlen(prompt) + 1, sizeof(int));
    int n = qtok_encode(&t, prompt, 1, ids);
    if (n == 0 || n + steps + 8 > ctx) die("prompt empty or too long");
    fputs(prompt, stdout);
    fflush(stdout);
    if (ndraft > 0) {  // greedy with MTP drafts
        if (temp > 0) die("-d needs greedy decoding (-t 0)");
        qwen_enable_snap(&q);
        int *out = xcalloc(steps, sizeof(int)), st[2];
        double ts = now_s();
        int got = qwen_generate_spec(&q, ids, n, steps, ndraft, out, 248046, QEOS, st, emit_token);
        double te = now_s();
        fprintf(stderr, "\n%d tokens in %.1f s (prompt included) = %.2f tok/s; %d steps, %.2f drafts accepted per step\n",
                got, te - ts, got / (te - ts), st[0], st[0] ? (double)st[1] / st[0] : 0.0);
        return 0;
    }
    double t0 = now_s(), t1 = 0;
    int tok = 0, gen = 0;
    float *logits = NULL;
    for (int p0 = 0; p0 < n; p0 += QB) {  // prompt in batches of QB tokens
        int nt = n - p0 < QB ? n - p0 : QB;
        logits = qwen_forward(&q, ids + p0, nt, p0, p0 + nt == n, NULL);
    }
    t1 = now_s();
    for (int pos = n; pos < n + steps; pos++) {
        if (pos > n) logits = qwen_step(&q, tok, pos - 1, NULL);
        tok = sample(logits, q.vocab, temp);
        if (tok == 248046 || tok == QEOS) break;  // <|im_end|>, <|endoftext|>
        char *s = qtok_decode(&t, &tok, 1);
        fputs(s, stdout);
        fflush(stdout);
        free(s);
        gen++;
    }
    double t2 = now_s();
    fprintf(stderr, "\nprompt %d tokens %.1f s; generated %d tokens at %.2f tok/s\n", n, t1 - t0, gen, gen / (t2 - t1));
    fprintf(stderr, "ms per token:");
    for (int i = 0; i < 6; i++) fprintf(stderr, " %s %.0f", PROF_NAME[i], 1000 * prof[i] / (n + gen));
    fprintf(stderr, "\n");
    if (cache_bias > 0) fprintf(stderr, "cache bias %.2f: %.0f%% of picked experts were in RAM; %.1f MB per token not in RAM; load step %.0f ms per token\n",
                                cache_bias, 100.0 * cache_hit / cache_all, miss_mb / (n + gen), 1000 * load_s / (n + gen));
    return 0;
}

int main(int argc, char **argv) {
    use_slow_dot = getenv("GALAXY_SLOW") != NULL;  // stage-3 fp32 path, for checking the fast kernels
    // Measured 2026-12-10 (SPEC stage 4): 4 threads beat 8 on this phone: 4.5 vs 3.9 tok/s, ~1.2 vs ~1.9 J/token.
    if (!getenv("OMP_NUM_THREADS")) omp_set_num_threads(4);
    cache_bias = getenv("GALAXY_CACHE_BIAS") ? (float)atof(getenv("GALAXY_CACHE_BIAS")) : 0.0f;
    cache_keep = getenv("GALAXY_CACHE_KEEP") ? atoi(getenv("GALAXY_CACHE_KEEP")) : 0;
    if (argc >= 2 && strcmp(argv[1], "--selftest") == 0) return selftest(argc >= 3 ? argv[2] : NULL);
    if (argc == 3 && strcmp(argv[1], "--selftest-qwen") == 0) return selftest_qwen(argv[2]);
    if (argc >= 3 && strcmp(argv[1], "--qwen") == 0) return qwen_main(argc, argv);
    if (argc >= 3 && strcmp(argv[1], "--chat") == 0) return chat_main(argc, argv);
    if (argc >= 3 && strcmp(argv[1], "--serve") == 0) return serve_main(argc, argv);
    if (argc == 6 && strcmp(argv[1], "--qwen-spectest") == 0) {  // <first.gguf> <prompt> <steps> <ndraft>
        Qwen a, b;
        qwen_load(&a, argv[2], 1024);
        qwen_load(&b, argv[2], 1024);
        qwen_enable_snap(&b);
        QTok t;
        qtok_load(&t, &a.g[0]);
        int *ids = xcalloc(strlen(argv[3]) + 1, sizeof(int)), steps = atoi(argv[4]), nd = atoi(argv[5]);
        int n = qtok_encode(&t, argv[3], 1, ids), *ref = xcalloc(steps, sizeof(int)), *got = xcalloc(steps, sizeof(int)), st[2];
        double t0 = now_s();
        float *lg = NULL;
        for (int i = 0; i < n; i++) lg = qwen_step(&a, ids[i], i, NULL);
        for (int i = 0; i < steps; i++) {
            ref[i] = argmax_f(lg, a.vocab);
            if (i + 1 < steps) lg = qwen_step(&a, ref[i], n + i, NULL);
        }
        double t1 = now_s();
        int ng = qwen_generate_spec(&b, ids, n, steps, nd, got, -1, -1, st, NULL);
        double t2 = now_s();
        int same = ng == steps && !memcmp(ref, got, steps * sizeof(int));
        char *s = qtok_decode(&t, got, ng);
        printf("%s\n", s);
        printf("plain %.2f s, spec %.2f s; %d steps, %.2f drafts accepted per step; %s\n", t1 - t0, t2 - t1, st[0],
               st[0] ? (double)st[1] / st[0] : 0.0, same ? "spectest OK (same tokens)" : "spectest FAIL (tokens differ)");
        printf("spec ms per step: drafts %.0f verify %.0f restore %.0f mtp-catchup %.0f\n", 1e3 * spec_t[0] / st[0],
               1e3 * spec_t[1] / st[0], 1e3 * spec_t[2] / st[0], 1e3 * spec_t[3] / st[0]);
        // plain again with warm caches, for a fair time
        Qwen c;
        qwen_load(&c, argv[2], 1024);
        double t3 = now_s();
        for (int i = 0; i < n; i++) lg = qwen_step(&c, ids[i], i, NULL);
        for (int i = 0; i + 1 < steps; i++) lg = qwen_step(&c, ref[i], n + i, NULL);
        printf("plain again %.2f s\n", now_s() - t3);
        return !same;
    }
    if ((argc == 4 || argc == 5) && strcmp(argv[1], "--qwen-ppl") == 0) {  // perplexity of a text file [ctx]: quality check
        FILE *f = fopen(argv[3], "rb");
        if (!f) die("cannot open text file");
        static char text[1 << 16];
        size_t len = fread(text, 1, sizeof text - 1, f);
        fclose(f);
        text[len] = 0;
        Qwen q;
        int ctx = argc == 5 ? atoi(argv[4]) : 2048;  // past 2048: plain causal attention (no QSA indexer)
        qwen_load(&q, argv[2], ctx);
        QTok t;
        qtok_load(&t, &q.g[0]);
        int *ids = xcalloc(len + 1, sizeof(int));
        int n = qtok_encode(&t, text, 0, ids);
        if (n > ctx) n = ctx;
        double nll = 0, bnll = 0;  // whole text, and the current 512-token stretch
        for (int p0 = 0; p0 + 1 < n; p0 += QB) {
          int nt = n - 1 - p0 < QB ? n - 1 - p0 : QB;
          qwen_forward(&q, ids + p0, nt, p0, nt, NULL);
          for (int t = 0; t < nt; t++) {
            int pos = p0 + t;
            float *lg = q.logits + (size_t)t * q.vocab;
            float mx = lg[0];
            for (int i = 1; i < q.vocab; i++) mx = fmaxf(mx, lg[i]);
            double z = 0;
            for (int i = 0; i < q.vocab; i++) z += exp(lg[i] - mx);
            double l = log(z) + mx - lg[ids[pos + 1]];
            nll += l, bnll += l;
            if ((pos + 1) % 512 == 0 || pos + 2 == n) {
              int b0 = pos / 512 * 512;
              printf("tokens %5d-%5d perplexity %.4f\n", b0, pos + 1, exp(bnll / (pos + 1 - b0)));
              fflush(stdout);
              bnll = 0;
            }
          }
        }
        printf("tokens %d perplexity %.4f\n", n, exp(nll / (n - 1)));
        if (cache_bias > 0) printf("cache bias %.2f: %.0f%% of picked experts were in RAM\n", cache_bias, 100.0 * cache_hit / cache_all);
        return 0;
    }
    if (argc >= 5 && strcmp(argv[1], "--qwen-dump") == 0) {
        Qwen q;
        qwen_load(&q, argv[2], 512);
        int ids[64], n = 0;
        for (int i = 4; i < argc && n < 64; i++) ids[n++] = atoi(argv[i]);
        if (getenv("GALAXY_BATCH")) {  // batched forward in chunks of QB (must match the per-token run)
            for (int p0 = 0; p0 < n; p0 += QB) {
                int nt = n - p0 < QB ? n - p0 : QB;
                qwen_forward(&q, ids + p0, nt, p0, p0 + nt == n, p0 + nt == n ? argv[3] : NULL);
            }
        } else {
            for (int i = 0; i < n; i++) qwen_step(&q, ids[i], i, i == n - 1 ? argv[3] : NULL);
        }
        printf("dumped %d layers; ms per token:", q.n_layers);
        for (int i = 0; i < 6; i++) printf(" %s %.0f", PROF_NAME[i], 1000 * prof[i] / (argc - 4));
        printf("\n");
        return 0;
    }
    if (argc == 3 && strcmp(argv[1], "--qwen-marktest") == 0) {  // base point: restore must give identical logits
        Qwen q;
        qwen_load(&q, argv[2], 64);
        int prefix[3] = {760, 6511, 314}, cont[2] = {9338, 369}, junk[2] = {11751, 13};
        qwen_forward(&q, prefix, 3, 0, 1, NULL);
        qwen_mark(&q, 3);
        float *a = xcalloc(q.vocab, sizeof(float));
        memcpy(a, qwen_forward(&q, cont, 2, 3, 1, NULL), q.vocab * sizeof(float));
        qwen_forward(&q, junk, 2, 5, 1, NULL);
        int pos = qwen_restore_mark(&q);
        float *b = qwen_forward(&q, cont, 2, pos, 1, NULL);
        int same = pos == 3 && !memcmp(a, b, q.vocab * sizeof(float));
        printf(same ? "marktest OK\n" : "marktest FAIL (pos %d)\n", pos);
        return !same;
    }
    if (argc == 3 && strcmp(argv[1], "--qwen-dsptest") == 0) {  // AI chip matvec vs CPU kernel, same int8 input
        if (!getenv("GALAXY_DSP")) die("set GALAXY_DSP=1");
        Qwen q;
        qwen_load(&q, argv[2], 16);
        const QT *ts[] = {&q.L[0].qkvz, &q.L[0].ba, &q.L[0].ssm_out, &q.L[3].wq, &q.L[3].wk, &q.L[0].hc_down[0], &q.L[0].hc_up[0], &q.output};
        static float x[QX], a[248320], b[248320];
        for (int i = 0; i < QX; i++) x[i] = sinf(i * 0.37f) + 0.3f * cosf(i * 1.91f);
        int bad = 0;
        for (size_t k = 0; k < sizeof ts / sizeof *ts; k++) {
            const QT *w = ts[k];
            int n = w->rows > 248320 ? 248320 : (int)w->rows;
            XQ xq;
            quant_x(&xq, x, w->ne0);
            double t0 = now_s();
            dsp_mv(a, w, 0, n, &xq);
            double t1 = now_s();
#pragma omp parallel for
            for (int r = 0; r < n; r++) b[r] = vdot_row(w, r, &xq);
            double t2 = now_s(), num = 0, den = 0;
            for (int r = 0; r < n; r++) num += (a[r] - b[r]) * (double)(a[r] - b[r]), den += (double)b[r] * b[r];
            double e = sqrt(num / den);
            bad += !w->dsp || e > 1e-4;
            printf("%s rows %6d x %4d: DSP %.2f ms, CPU 8 threads %.2f ms, rel diff %.1e %s\n", w->dsp ? "dsp" : "CPU!", n, w->ne0,
                   (t1 - t0) * 1e3, (t2 - t1) * 1e3, e, !w->dsp || e > 1e-4 ? "BAD" : "ok");
        }
        printf(bad ? "dsptest FAIL\n" : "dsptest OK\n");
        return bad != 0;
    }
    if (argc == 3 && strcmp(argv[1], "--qwen-dottest") == 0) {  // fast kernel vs dequant + fp32 dot, per type
        Qwen q;
        qwen_load(&q, argv[2], 16);
        QLayer *L = &q.L[0], *L10 = &q.L[10], *L32 = &q.L[32];
        const QT *ts[] = {&L->ssm_out, &L->gate_e, &L->down_e, &L10->gate_e, &L32->down_e, &q.ple_embd, &q.output};
        float x[QX], buf[QX];
        for (int i = 0; i < QX; i++) x[i] = sinf(i * 0.37f) + 0.3f * cosf(i * 1.91f);
        int bad = 0;
        for (size_t k = 0; k < sizeof ts / sizeof *ts; k++) {
            XQ xq;
            quant_x(&xq, x, ts[k]->ne0);
            double num = 0, den = 0;
            for (int64_t r = 0; r < 64; r++) {
                deq_row(ts[k], r * 7, buf);
                double a = dot(buf, x, ts[k]->ne0), b = vdot_row(ts[k], r * 7, &xq);
                num += (a - b) * (a - b), den += a * a;
            }
            double e = sqrt(num / den);
            bad += e > 0.02;
            printf("type %2d ne0 %4d rel err %.2e %s\n", ts[k]->type, ts[k]->ne0, e, e > 0.02 ? "BAD" : "ok");
        }
        for (size_t k = 0; k < sizeof ts / sizeof *ts - 2; k++) {  // speed: 2048 rows (or all), warm cache
            int n = ts[k]->rows < 2048 ? (int)ts[k]->rows : 2048;
            float *out = xcalloc(n, sizeof(float));
            qmv(out, ts[k], 0, n, x);
            double t0 = now_s();
            for (int it = 0; it < 20; it++) qmv(out, ts[k], 0, n, x);
            double sec = (now_s() - t0) / 20;
            printf("type %2d: %d rows x %d in %.3f ms = %.1f GB/s of weights\n", ts[k]->type, n, ts[k]->ne0, sec * 1e3,
                   n * ts[k]->row_bytes / sec / 1e9);
            free(out);
        }
        printf(bad ? "dottest FAIL\n" : "dottest OK\n");
        return bad != 0;
    }
    if (argc == 5 && strcmp(argv[1], "--qwen-deq") == 0) {
        Qwen q;
        memset(&q, 0, sizeof q);
        gguf_open(&q.g[0], argv[2]);
        q.n_files = 1;
        QT w = qt_need(&q, argv[3]);
        float *y = xcalloc(w.ne0, sizeof(float));
        deq_row(&w, atoll(argv[4]), y);
        double sum = 0;
        for (int i = 0; i < w.ne0; i++) sum += y[i];
        printf("type %d:", w.type);
        for (int i = 0; i < 8 && i < w.ne0; i++) printf(" %.6g", y[i]);
        printf(" sum %.6g\n", sum);
        return 0;
    }
    if (argc == 3 && strcmp(argv[1], "--gguf") == 0) {
        Gguf g;
        gguf_open(&g, argv[2]);
        gguf_print(&g);
        return 0;
    }
    if (argc == 4 && strcmp(argv[1], "--qtok") == 0) {
        Gguf g;
        gguf_open(&g, argv[2]);
        QTok t;
        qtok_load(&t, &g);
        int *ids = xcalloc(strlen(argv[3]) + 1, sizeof(int));
        int n = qtok_encode(&t, argv[3], 1, ids);
        for (int i = 0; i < n; i++) printf("%d ", ids[i]);
        char *back = qtok_decode(&t, ids, n);
        printf("\n[%s]\n", back);
        return 0;
    }
    if (argc < 3) usage();

    float temp = 0.8f;
    int steps = 256;
    const char *prompt = "";
    for (int i = 3; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "-t") == 0) temp = (float)atof(argv[i + 1]);
        else if (strcmp(argv[i], "-n") == 0) steps = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "-i") == 0) prompt = argv[i + 1];
        else if (strcmp(argv[i], "-s") == 0) rng_state = strtoull(argv[i + 1], NULL, 10) | 1;
        else usage();
    }

    Model m;
    model_load(&m, argv[1]);
    Tokenizer t;
    tokenizer_load(&t, argv[2], m.c.vocab_size);
    if (steps <= 0 || steps > m.c.seq_len) steps = m.c.seq_len;

    int *toks = xcalloc(strlen(prompt) + 3, sizeof(int));
    int nt = encode(&t, prompt, toks);
    if (nt > steps) die("prompt longer than steps");

    int token = toks[0], pos = 0;
    double t0 = 0;
    while (pos < steps) {
        float *logits = forward(&m, token, pos);
        int next = pos < nt - 1 ? toks[pos + 1] : sample(logits, m.c.vocab_size, temp);
        pos++;
        if (next == 1) break;  // BOS = end of story
        print_piece(decode(&t, token, next));
        fflush(stdout);
        token = next;
        if (pos == 1) t0 = now_s();  // skip first step (cold mmap) in the timing
    }
    printf("\n");
    if (pos > 1) fprintf(stderr, "%.1f tok/s\n", (pos - 1) / (now_s() - t0));
    return 0;
}
