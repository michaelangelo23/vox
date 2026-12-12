#define _POSIX_C_SOURCE 200809L
#include "dfn3.h"

#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define dfnFft 960
#define dfnHop 480
#define dfnBins 481
#define dfnErb 32
#define dfnDfBins 96
#define dfnDfOrder 5
#define dfnCh 64
#define dfnH 256
#define dfnPi 3.14159265358979323846f

#ifdef _WIN32
#include <windows.h>
#include <malloc.h>
static void *voxAlignedAlloc(size_t align, size_t size) { return _aligned_malloc(size, align); }
static void voxAlignedFree(void *p) { _aligned_free(p); }
#else
#include <sched.h>
static void *voxAlignedAlloc(size_t align, size_t size) { return aligned_alloc(align, (size + align - 1u) & ~(align - 1u)); }
static void voxAlignedFree(void *p) { free(p); }
#endif

static double nowMs(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    const float *wIh; // [768, 256] (onnx gate order: z, r, h)
    const float *wHh; // [768, 256]
    const float *b;   // [1536] = [bIz(256), bIr(256), bIh(256), bHz(256), bHr(256), bHh(256)]
} gruWeights;

struct voxDfnModel {
    uint8_t *rawBlob;
    size_t rawBytes;

    // encoder
    const float *encErb0W, *encErb0B;               // [64, 1, 3, 3], [64]
    const float *encErb1Dw, *encErb1Pw, *encErb1B;  // [64, 1, 1, 3], [64, 64], [64]
    const float *encErb2Dw, *encErb2Pw, *encErb2B;
    const float *encErb3Dw, *encErb3Pw, *encErb3B;
    const float *encDf0W, *encDf0Pw, *encDf0B;      // [64, 1, 3, 3] (g=2), [64, 64], [64]
    const float *encDf1Dw, *encDf1Pw, *encDf1B;
    const float *encDfFcEmb;                        // [32, 96, 16]
    const float *encGruLinIn, *encGruLinOut;        // [16, 32, 16], [16, 16, 32]
    gruWeights encGru0;
    const float *encLsnrW, *encLsnrB;               // [512, 1], [1]

    // erb decoder
    const float *erbGruLinIn, *erbGruLinOut;
    gruWeights erbGru1, erbGru2;
    const float *erbConv3pW, *erbConv3pB;           // [64], [64]
    const float *erbConvt3Dw, *erbConvt3Pw, *erbConvt3B;
    const float *erbConv2pW, *erbConv2pB;
    const float *erbConvt2Dw, *erbConvt2Pw, *erbConvt2B;
    const float *erbConv1pW, *erbConv1pB;
    const float *erbConvt1Dw, *erbConvt1Pw, *erbConvt1B;
    const float *erbConv0pW, *erbConv0pB;
    const float *erbConv0OutW, *erbConv0OutB;       // [1, 64, 1, 3], [1]

    // df decoder
    const float *dfGruLinIn;                        // [8, 64, 32]
    gruWeights dfGru3, dfGru4;
    const float *dfSkipW;                           // [16, 32, 16]
    const float *dfOutW;                            // [16, 16, 60]
    const float *dfConvpW, *dfConvpPw, *dfConvpB;   // [10, 32, 5, 1] (g=2), [10, 10], [10]

    int erbWidths[dfnErb];
};

static void computeErbWidths(int erbOut[dfnErb]) {
    const float nyq = 24000.0f;
    const float freqWidth = 48000.0f / 960.0f;
    const float erbLow = 0.0f;
    const float erbHigh = 9.265f * log1pf(nyq / (24.7f * 9.265f));
    const float step = (erbHigh - erbLow) / (float)dfnErb;
    int prevFreq = 0, freqOver = 0;
    for (int i = 1; i <= dfnErb; ++i) {
        float f = 24.7f * 9.265f * (expf((erbLow + (float)i * step) / 9.265f) - 1.0f);
        int fb = (int)lrintf(f / freqWidth);
        int nb = fb - prevFreq - freqOver;
        if (nb < 2) {
            freqOver = 2 - nb;
            nb = 2;
        } else {
            freqOver = 0;
        }
        erbOut[i - 1] = nb;
        prevFreq = fb;
    }
    erbOut[dfnErb - 1] += 1;
    int sum = 0;
    for (int i = 0; i < dfnErb; ++i) sum += erbOut[i];
    if (sum > dfnBins) erbOut[dfnErb - 1] -= (sum - dfnBins);
}

static const float *findTensor(const uint8_t *blob, uint32_t count, const char *name, size_t expectedFloats) {
    const uint8_t *tbl = blob + 16;
    for (uint32_t i = 0; i < count; ++i) {
        const char *recName = (const char *)(tbl + (size_t)i * 112);
        if (strcmp(recName, name) == 0) {
            uint64_t off = 0, fc = 0;
            memcpy(&off, tbl + (size_t)i * 112 + 96, 8);
            memcpy(&fc,  tbl + (size_t)i * 112 + 104, 8);
            if (fc != expectedFloats) {
                fprintf(stderr, "dfw tensor %s size mismatch: got %llu expected %zu\n",
                        name, (unsigned long long)fc, expectedFloats);
                return NULL;
            }
            return (const float *)(blob + off);
        }
    }
    fprintf(stderr, "dfw missing tensor: %s\n", name);
    return NULL;
}

#define reqTensor(field, tname, cnt) do { \
    m->field = findTensor(blob, count, tname, cnt); \
    if (!m->field) { voxDfnFree(m); return NULL; } \
} while (0)

voxDfnModel *voxDfnLoad(const char *dfwPath) {
    FILE *f = fopen(dfwPath, "rb");
    if (!f) { perror(dfwPath); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 16) { fclose(f); return NULL; }

    uint8_t *blob = (uint8_t *)voxAlignedAlloc(64, ((size_t)sz + 63u) & ~63u);
    if (!blob || fread(blob, 1, (size_t)sz, f) != (size_t)sz) {
        voxAlignedFree(blob); fclose(f); return NULL;
    }
    fclose(f);

    if (memcmp(blob, "VOXDFW01", 8) != 0) {
        fprintf(stderr, "invalid dfw magic in %s\n", dfwPath);
        voxAlignedFree(blob);
        return NULL;
    }
    uint32_t count = 0;
    memcpy(&count, blob + 8, 4);

    voxDfnModel *m = (voxDfnModel *)calloc(1, sizeof(*m));
    m->rawBlob = blob;
    m->rawBytes = (size_t)sz;
    computeErbWidths(m->erbWidths);

    // encoder tensors
    reqTensor(encErb0W,     "enc/onnx::Conv_282",               576);
    reqTensor(encErb0B,     "enc/onnx::Conv_283",               64);
    reqTensor(encErb1Dw,    "enc/erb_conv1.0.weight",           192);
    reqTensor(encErb1Pw,    "enc/onnx::Conv_285",               4096);
    reqTensor(encErb1B,     "enc/onnx::Conv_286",               64);
    reqTensor(encErb2Dw,    "enc/erb_conv2.0.weight",           192);
    reqTensor(encErb2Pw,    "enc/onnx::Conv_288",               4096);
    reqTensor(encErb2B,     "enc/onnx::Conv_289",               64);
    reqTensor(encErb3Dw,    "enc/erb_conv3.0.weight",           192);
    reqTensor(encErb3Pw,    "enc/onnx::Conv_291",               4096);
    reqTensor(encErb3B,     "enc/onnx::Conv_292",               64);
    reqTensor(encDf0W,      "enc/df_conv0.1.weight",            576);
    reqTensor(encDf0Pw,     "enc/onnx::Conv_294",               4096);
    reqTensor(encDf0B,      "enc/onnx::Conv_295",               64);
    reqTensor(encDf1Dw,     "enc/df_conv1.0.weight",            192);
    reqTensor(encDf1Pw,     "enc/onnx::Conv_297",               4096);
    reqTensor(encDf1B,      "enc/onnx::Conv_298",               64);
    reqTensor(encDfFcEmb,   "enc/df_fc_emb.0.weight",           49152);
    reqTensor(encGruLinIn,  "enc/emb_gru.linear_in.0.weight",   8192);
    reqTensor(encGruLinOut, "enc/emb_gru.linear_out.0.weight",  8192);
    reqTensor(encGru0.wIh,  "enc//emb_gru/Constant_3_output_0", 196608);
    reqTensor(encGru0.wHh,  "enc//emb_gru/Constant_4_output_0", 196608);
    reqTensor(encGru0.b,    "enc//emb_gru/Constant_5_output_0", 1536);
    reqTensor(encLsnrW,     "enc/onnx::MatMul_337",             512);
    reqTensor(encLsnrB,     "enc/lsnr_fc.0.bias",               1);

    // erb decoder tensors
    reqTensor(erbGruLinIn,  "erb/emb_gru.linear_in.0.weight",    8192);
    reqTensor(erbGruLinOut, "erb/emb_gru.linear_out.0.weight",   8192);
    reqTensor(erbGru1.wIh,  "erb//emb_gru/Constant_3_output_0",  196608);
    reqTensor(erbGru1.wHh,  "erb//emb_gru/Constant_4_output_0",  196608);
    reqTensor(erbGru1.b,    "erb//emb_gru/Constant_5_output_0",  1536);
    reqTensor(erbGru2.wIh,  "erb//emb_gru/Constant_9_output_0",  196608);
    reqTensor(erbGru2.wHh,  "erb//emb_gru/Constant_10_output_0", 196608);
    reqTensor(erbGru2.b,    "erb//emb_gru/Constant_11_output_0", 1536);
    reqTensor(erbConv3pW,   "erb/onnx::Conv_288",                64);
    reqTensor(erbConv3pB,   "erb/onnx::Conv_289",                64);
    reqTensor(erbConvt3Dw,  "erb/convt3.0.weight",               192);
    reqTensor(erbConvt3Pw,  "erb/onnx::Conv_291",                4096);
    reqTensor(erbConvt3B,   "erb/onnx::Conv_292",                64);
    reqTensor(erbConv2pW,   "erb/onnx::Conv_294",                64);
    reqTensor(erbConv2pB,   "erb/onnx::Conv_295",                64);
    reqTensor(erbConvt2Dw,  "erb/convt2.0.weight",               192);
    reqTensor(erbConvt2Pw,  "erb/onnx::Conv_297",                4096);
    reqTensor(erbConvt2B,   "erb/onnx::Conv_298",                64);
    reqTensor(erbConv1pW,   "erb/onnx::Conv_300",                64);
    reqTensor(erbConv1pB,   "erb/onnx::Conv_301",                64);
    reqTensor(erbConvt1Dw,  "erb/convt1.0.weight",               192);
    reqTensor(erbConvt1Pw,  "erb/onnx::Conv_303",                4096);
    reqTensor(erbConvt1B,   "erb/onnx::Conv_304",                64);
    reqTensor(erbConv0pW,   "erb/onnx::Conv_306",                64);
    reqTensor(erbConv0pB,   "erb/onnx::Conv_307",                64);
    reqTensor(erbConv0OutW, "erb/onnx::Conv_309",                192);
    reqTensor(erbConv0OutB, "erb/onnx::Conv_310",                1);

    // df decoder tensors
    reqTensor(dfGruLinIn,   "df/df_gru.linear_in.0.weight", 16384);
    reqTensor(dfGru3.wIh,   "df/onnx::GRU_291",             196608);
    reqTensor(dfGru3.wHh,   "df/onnx::GRU_292",             196608);
    reqTensor(dfGru3.b,     "df/onnx::GRU_293",             1536);
    reqTensor(dfGru4.wIh,   "df/onnx::GRU_311",             196608);
    reqTensor(dfGru4.wHh,   "df/onnx::GRU_312",             196608);
    reqTensor(dfGru4.b,     "df/onnx::GRU_313",             1536);
    reqTensor(dfSkipW,      "df/df_skip.weight",            8192);
    reqTensor(dfOutW,       "df/df_out.0.weight",           15360);
    reqTensor(dfConvpW,     "df/df_convp.1.weight",         1600);
    reqTensor(dfConvpPw,    "df/onnx::Conv_268",            100);
    reqTensor(dfConvpB,     "df/onnx::Conv_269",            10);

    return m;
}

void voxDfnFree(voxDfnModel *model) {
    if (!model) return;
    voxAlignedFree(model->rawBlob);
    free(model);
}

// --- avx2 helpers (all conv tensors stored time-major [t, f, c] with c=64 contiguous) ---

static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline float dotAvx2(const float *a, const float *b, int k) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < k; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 7 < k; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = hsum256(acc0);
    for (; i < k; ++i) sum += a[i] * b[i];
    return sum;
}

typedef struct {
    const float *a;
    const float *b;
    const float *bias;
    float *c;
    int rStart, rEnd, n, k, applyRelu;
} cpuGemmTask;

static void *cpuGemmWorker(void *arg) {
    cpuGemmTask *t = (cpuGemmTask *)arg;
    _mm_setcsr(_mm_getcsr() | 0x8040u);
    int r = t->rStart;
    // 4-row register-blocked avx2 gemm: 4x weight reuse per cache load
    for (; r + 3 < t->rEnd; r += 4) {
        const float *a0 = t->a + (size_t)(r + 0) * t->k;
        const float *a1 = t->a + (size_t)(r + 1) * t->k;
        const float *a2 = t->a + (size_t)(r + 2) * t->k;
        const float *a3 = t->a + (size_t)(r + 3) * t->k;
        float *c0 = t->c + (size_t)(r + 0) * t->n;
        float *c1 = t->c + (size_t)(r + 1) * t->n;
        float *c2 = t->c + (size_t)(r + 2) * t->n;
        float *c3 = t->c + (size_t)(r + 3) * t->n;
        for (int o = 0; o < t->n; ++o) {
            const float *wo = t->b + (size_t)o * t->k;
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            int i = 0;
            for (; i + 7 < t->k; i += 8) {
                __m256 wv = _mm256_loadu_ps(wo + i);
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + i), wv, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + i), wv, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + i), wv, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + i), wv, s3);
            }
            float bv = t->bias ? t->bias[o] : 0.0f;
            float v0 = hsum256(s0) + bv, v1 = hsum256(s1) + bv;
            float v2 = hsum256(s2) + bv, v3 = hsum256(s3) + bv;
            for (; i < t->k; ++i) {
                float w = wo[i];
                v0 += a0[i] * w; v1 += a1[i] * w; v2 += a2[i] * w; v3 += a3[i] * w;
            }
            if (t->applyRelu) {
                if (v0 < 0.0f) v0 = 0.0f;
                if (v1 < 0.0f) v1 = 0.0f;
                if (v2 < 0.0f) v2 = 0.0f;
                if (v3 < 0.0f) v3 = 0.0f;
            }
            c0[o] = v0; c1[o] = v1; c2[o] = v2; c3[o] = v3;
        }
    }
    for (; r < t->rEnd; ++r) {
        const float *x = t->a + (size_t)r * t->k;
        float *y = t->c + (size_t)r * t->n;
        for (int o = 0; o < t->n; ++o) {
            float v = dotAvx2(x, t->b + (size_t)o * t->k, t->k) + (t->bias ? t->bias[o] : 0.0f);
            y[o] = (t->applyRelu && v < 0.0f) ? 0.0f : v;
        }
    }
    return NULL;
}

static void runCpuGemmNtMt(const float *a, const float *b, const float *bias, float *c, int m, int n, int k, int applyRelu, int nThreads) {
    if (nThreads <= 1 || m < 64) {
        cpuGemmTask t = { a, b, bias, c, 0, m, n, k, applyRelu };
        cpuGemmWorker(&t);
        return;
    }
    // allow env VOX_THREADS override (up to 8 on 4c/8t hosts)
    const char *envTh = getenv("VOX_THREADS");
    int maxTh = 4;
    if (envTh) {
        int v = atoi(envTh);
        if (v >= 1 && v <= 8) maxTh = v;
    }
    if (nThreads > maxTh) nThreads = maxTh;
    pthread_t th[8];
    cpuGemmTask tasks[8];
    int chunk = (m + nThreads - 1) / nThreads;
    for (int i = 0; i < nThreads; ++i) {
        int s = i * chunk;
        int e = s + chunk;
        if (s > m) s = m;
        if (e > m) e = m;
        tasks[i] = (cpuGemmTask){ a, b, bias, c, s, e, n, k, applyRelu };
    }
    for (int i = 1; i < nThreads; ++i) pthread_create(&th[i], NULL, cpuGemmWorker, &tasks[i]);
    cpuGemmWorker(&tasks[0]);
    for (int i = 1; i < nThreads; ++i) pthread_join(th[i], NULL);
}

static void pointwiseConv64(
    voxClContext *clCtx,
    const float *in,  // [nRows, 64]
    const float *w,   // [64, 64]
    const float *b,   // [64]
    float *out,       // [nRows, 64]
    int nRows,
    int applyRelu) {
    // 4t register-blocked avx2 keeps small 64x64 weights hot in l2/l3 without host memcpy
    (void)clCtx;
    const char *envTh = getenv("VOX_THREADS");
    int thCount = 4;
    if (envTh) {
        int v = atoi(envTh);
        if (v >= 1 && v <= 8) thCount = v;
    }
    runCpuGemmNtMt(in, w, b, out, nRows, 64, 64, applyRelu, thCount);
}

// depthwise 1x3 conv along freq axis: in [T, fIn, 64] -> out [T, fOut, 64]
static void dwConv1x3Freq(const float *in, const float *w, float *out, int T, int fIn, int strideF) {
    int fOut = (strideF == 2) ? (fIn / 2) : fIn;
    // transpose w[64, 3] -> wT[3, 64] so all 64 channels run in 8 avx2 fmas
    float wT[3][64] __attribute__((aligned(32)));
    for (int c = 0; c < 64; ++c) {
        wT[0][c] = w[c * 3 + 0];
        wT[1][c] = w[c * 3 + 1];
        wT[2][c] = w[c * 3 + 2];
    }
    for (int t = 0; t < T; ++t) {
        const float *inT = in + (size_t)t * fIn * 64;
        float *outT = out + (size_t)t * fOut * 64;
        for (int fo = 0; fo < fOut; ++fo) {
            int fc = fo * strideF;
            float *dst = outT + (size_t)fo * 64;
            const float *pMid = inT + (size_t)fc * 64;
            const float *pL = (fc > 0) ? (pMid - 64) : NULL;
            const float *pR = (fc + 1 < fIn) ? (pMid + 64) : NULL;
            for (int c = 0; c < 64; c += 8) {
                __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(pMid + c), _mm256_load_ps(wT[1] + c));
                if (pL) acc = _mm256_fmadd_ps(_mm256_loadu_ps(pL + c), _mm256_load_ps(wT[0] + c), acc);
                if (pR) acc = _mm256_fmadd_ps(_mm256_loadu_ps(pR + c), _mm256_load_ps(wT[2] + c), acc);
                _mm256_storeu_ps(dst + c, acc);
            }
        }
    }
}

// depthwise 1x3 convTranspose along freq axis (stride=2, pad=1, out_pad=1): in [T, fIn, 64] -> out [T, 2*fIn, 64]
static void dwConvT1x3Freq(const float *in, const float *w, float *out, int T, int fIn) {
    int fOut = fIn * 2;
    memset(out, 0, (size_t)T * fOut * 64 * sizeof(float));
    float wT[3][64] __attribute__((aligned(32)));
    for (int c = 0; c < 64; ++c) {
        wT[0][c] = w[c * 3 + 0];
        wT[1][c] = w[c * 3 + 1];
        wT[2][c] = w[c * 3 + 2];
    }
    for (int t = 0; t < T; ++t) {
        const float *inT = in + (size_t)t * fIn * 64;
        float *outT = out + (size_t)t * fOut * 64;
        for (int fi = 0; fi < fIn; ++fi) {
            const float *src = inT + (size_t)fi * 64;
            for (int k = 0; k < 3; ++k) {
                int fo = fi * 2 + k - 1;
                if (fo < 0 || fo >= fOut) continue;
                float *dst = outT + (size_t)fo * 64;
                for (int c = 0; c < 64; c += 8) {
                    __m256 cur = _mm256_loadu_ps(dst + c);
                    cur = _mm256_fmadd_ps(_mm256_loadu_ps(src + c), _mm256_load_ps(wT[k] + c), cur);
                    _mm256_storeu_ps(dst + c, cur);
                }
            }
        }
    }
}

typedef struct {
    const float *in;
    const float *wT;
    float *out;
    int tStart, tEnd, G, inG, outG, applyRelu;
} grpLinTask;

static void *grpLinWorker(void *arg) {
    grpLinTask *p = (grpLinTask *)arg;
    _mm_setcsr(_mm_getcsr() | 0x8040u);
    int inDim = p->G * p->inG;
    int outDim = p->G * p->outG;
    for (int t = p->tStart; t < p->tEnd; ++t) {
        const float *xT = p->in + (size_t)t * inDim;
        float *yT = p->out + (size_t)t * outDim;
        for (int g = 0; g < p->G; ++g) {
            const float *xg = xT + g * p->inG;
            const float *wtg = p->wT + (size_t)g * p->outG * p->inG;
            float *yg = yT + g * p->outG;
            for (int o = 0; o < p->outG; ++o) {
                float v = dotAvx2(xg, wtg + (size_t)o * p->inG, p->inG);
                yg[o] = (p->applyRelu && v < 0.0f) ? 0.0f : v;
            }
        }
    }
    return NULL;
}

// grouped linear: in [T, G*inPerG], w [G, inPerG, outPerG] -> out [T, G*outPerG]
static void groupedLinear(const float *in, const float *w, float *out, int T, int G, int inG, int outG, int applyRelu) {
    float *wT = (float *)malloc((size_t)G * outG * inG * sizeof(float));
    for (int g = 0; g < G; ++g) {
        const float *wg = w + (size_t)g * inG * outG;
        float *wtg = wT + (size_t)g * outG * inG;
        for (int i = 0; i < inG; ++i) {
            for (int o = 0; o < outG; ++o) {
                wtg[(size_t)o * inG + i] = wg[(size_t)i * outG + o];
            }
        }
    }
    int nThreads = (T >= 128) ? 4 : 1;
    const char *envTh = getenv("VOX_THREADS");
    if (envTh && T >= 128) {
        int v = atoi(envTh);
        if (v >= 1 && v <= 8) nThreads = v;
    }
    pthread_t th[8];
    grpLinTask tasks[8];
    int chunk = (T + nThreads - 1) / nThreads;
    for (int i = 0; i < nThreads; ++i) {
        int s = i * chunk, e = s + chunk;
        if (s > T) s = T;
        if (e > T) e = T;
        tasks[i] = (grpLinTask){ in, wT, out, s, e, G, inG, outG, applyRelu };
    }
    for (int i = 1; i < nThreads; ++i) pthread_create(&th[i], NULL, grpLinWorker, &tasks[i]);
    grpLinWorker(&tasks[0]);
    for (int i = 1; i < nThreads; ++i) pthread_join(th[i], NULL);
    free(wT);
}

// --- 4-thread avx2 exact continuous gru (h=256, onnx z/r/h order, linear_before_reset=1) ---

typedef struct {
    atomic_int remaining;
    atomic_int sense;
    int parties;
} spinBarrier;

static void barrierInit(spinBarrier *b, int parties) {
    atomic_init(&b->remaining, parties);
    atomic_init(&b->sense, 0);
    b->parties = parties;
}

static inline void barrierWait(spinBarrier *b, int *localSense) {
    *localSense = !*localSense;
    if (atomic_fetch_sub_explicit(&b->remaining, 1, memory_order_acq_rel) == 1) {
        atomic_store_explicit(&b->remaining, b->parties, memory_order_relaxed);
        atomic_store_explicit(&b->sense, *localSense, memory_order_release);
    } else {
        int spins = 0;
        while (atomic_load_explicit(&b->sense, memory_order_acquire) != *localSense) {
            if (++spins < 2000) _mm_pause();
            else {
#ifdef _WIN32
                SwitchToThread();
#else
                sched_yield();
#endif
                spins = 0;
            }
        }
    }
}

typedef struct {
    int tid;
    int nThreads;
    int T;
    const float *preX; // [T, 768] = W_ih * x + b_ih
    const float *wHh;  // [768, 256] (z: 0..255, r: 256..511, h: 512..767)
    const float *bHh;  // [768] (bHz, bHr, bHh)
    float *hSeq;       // [T, 256] output
    float *hBuf[2];    // shared 256-float double buffer
    spinBarrier *bar;
} gruTaskCtx;

static inline float sigmoidF(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void *gruWorkerThread(void *arg) {
    gruTaskCtx *ctx = (gruTaskCtx *)arg;
    // enable ftz/daz to avoid denormal stalls in recurrent states
    _mm_setcsr(_mm_getcsr() | 0x8040u);

    int chunk = dfnH / ctx->nThreads;
    int oStart = ctx->tid * chunk;
    int oEnd = (ctx->tid == ctx->nThreads - 1) ? dfnH : (oStart + chunk);
    int localSense = 0;

    const float *wZ = ctx->wHh + 0 * dfnH * dfnH;
    const float *wR = ctx->wHh + 1 * dfnH * dfnH;
    const float *wN = ctx->wHh + 2 * dfnH * dfnH;
    const float *bHz = ctx->bHh + 0 * dfnH;
    const float *bHr = ctx->bHh + 1 * dfnH;
    const float *bHn = ctx->bHh + 2 * dfnH;

    for (int t = 0; t < ctx->T; ++t) {
        const float *hPrev = ctx->hBuf[t & 1];
        float *hNext = ctx->hBuf[(t & 1) ^ 1];
        const float *px = ctx->preX + (size_t)t * 768;
        float *outRow = ctx->hSeq + (size_t)t * dfnH;

        for (int o = oStart; o < oEnd; ++o) {
            const float *wz = wZ + (size_t)o * dfnH;
            const float *wr = wR + (size_t)o * dfnH;
            const float *wn = wN + (size_t)o * dfnH;

            __m256 sz = _mm256_setzero_ps();
            __m256 sr = _mm256_setzero_ps();
            __m256 sn = _mm256_setzero_ps();
            for (int k = 0; k < dfnH; k += 8) {
                __m256 hv = _mm256_load_ps(hPrev + k);
                sz = _mm256_fmadd_ps(_mm256_loadu_ps(wz + k), hv, sz);
                sr = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), hv, sr);
                sn = _mm256_fmadd_ps(_mm256_loadu_ps(wn + k), hv, sn);
            }
            float z = sigmoidF(px[o] + bHz[o] + hsum256(sz));
            float r = sigmoidF(px[dfnH + o] + bHr[o] + hsum256(sr));
            float n = tanhf(px[2 * dfnH + o] + r * (hsum256(sn) + bHn[o]));
            float hvNew = (1.0f - z) * n + z * hPrev[o];
            hNext[o] = hvNew;
            outRow[o] = hvNew;
        }
        barrierWait(ctx->bar, &localSense);
    }
    return NULL;
}

static void runGruLayer(
    voxClContext *clCtx,
    const gruWeights *gw,
    const float *xSeq, // [T, 256]
    float *hSeq,       // [T, 256]
    int T,
    int nThreads) {
    if (T <= 0) return;
    if (nThreads < 1) nThreads = 1;
    if (nThreads > 8) nThreads = 8;

    // step 1: precompute preX[T, 768] = xSeq[T, 256] @ W_ih^T[768, 256] + b_ih[768]
    // keep l3-hot gru projections on avx2 (zero host-gpu staging copy); gpu runs stft/istft + de-esser
    (void)clCtx;
    float *preX = (float *)malloc((size_t)T * 768 * sizeof(float));
    runCpuGemmNtMt(xSeq, gw->wIh, gw->b, preX, T, 768, dfnH, 0, nThreads);

    // step 2: exact continuous recurrence on cpu avx2
    float hA[dfnH] __attribute__((aligned(32)));
    float hB[dfnH] __attribute__((aligned(32)));
    memset(hA, 0, sizeof(hA));
    memset(hB, 0, sizeof(hB));

    spinBarrier bar;
    barrierInit(&bar, nThreads);
    gruTaskCtx ctxs[8];
    pthread_t ths[8];

    for (int i = 0; i < nThreads; ++i) {
        ctxs[i].tid = i;
        ctxs[i].nThreads = nThreads;
        ctxs[i].T = T;
        ctxs[i].preX = preX;
        ctxs[i].wHh = gw->wHh;
        ctxs[i].bHh = gw->b + 768;
        ctxs[i].hSeq = hSeq;
        ctxs[i].hBuf[0] = hA;
        ctxs[i].hBuf[1] = hB;
        ctxs[i].bar = &bar;
    }
    for (int i = 1; i < nThreads; ++i) {
        pthread_create(&ths[i], NULL, gruWorkerThread, &ctxs[i]);
    }
    gruWorkerThread(&ctxs[0]);
    for (int i = 1; i < nThreads; ++i) {
        pthread_join(ths[i], NULL);
    }

    free(preX);
}

// --- exact libDF post_filter (chunks_exact(4) over 481 bins -> bins 0..479) ---

static void applyDfnPostFilter(const float *noisyBin, float *enhBin, float beta) {
    if (beta <= 0.0f) return;
    const float betaP1 = beta + 1.0f;
    const float eps = 1e-12f;
    for (int k = 0; k < 480; ++k) {
        float nRe = noisyBin[k * 2 + 0], nIm = noisyBin[k * 2 + 1];
        float eRe = enhBin[k * 2 + 0], eIm = enhBin[k * 2 + 1];
        float nNorm = sqrtf(nRe * nRe + nIm * nIm);
        float eNorm = sqrtf(eRe * eRe + eIm * eIm);
        float g = eNorm / (nNorm + eps);
        if (g > 1.0f) g = 1.0f;
        if (g < eps) g = eps;
        float gSin = g * sinf(g * dfnPi * 0.5f);
        float ratio = g / (gSin + eps);
        float pf = (betaP1 / (1.0f + beta * ratio * ratio));
        enhBin[k * 2 + 0] = eRe * pf;
        enhBin[k * 2 + 1] = eIm * pf;
    }
}

int voxDfnProcessMono(
    const voxDfnModel *m,
    voxClContext *clCtx,
    const float *inMono,
    size_t sampleCount,
    const voxDfnConfig *cfg,
    float *outMono,
    voxDfnStats *stats) {
    if (!m || !inMono || !outMono || sampleCount == 0) return -1;
    voxDfnStats st;
    memset(&st, 0, sizeof(st));
    double tAll0 = nowMs();

    int nThreads = (cfg && cfg->threads > 0) ? cfg->threads : 4;
    const char *envTh = getenv("VOX_THREADS");
    if (envTh) {
        int v = atoi(envTh);
        if (v >= 1 && v <= 8) nThreads = v;
    }
    float pfBeta = cfg ? cfg->postFilterBeta : 0.016f;
    float attenLimDb = cfg ? cfg->attenLimDb : 52.0f;
    float minDb = cfg ? cfg->minDbThresh : -15.0f;
    float maxErbDb = cfg ? cfg->maxDbErbThresh : 35.0f;
    float maxDfDb = cfg ? cfg->maxDbDfThresh : 35.0f;

    // 1. stft forward matching libDF framing + 2 lookahead tail frames (padded zeros)
    double t0 = nowMs();
    size_t origFrames = (sampleCount + dfnHop - 1) / dfnHop + 1;
    size_t totalHops = origFrames + 2; // +2 for conv_lookahead / df_lookahead = 2

    float *rawSpec = NULL;
    size_t rawFrames = 0;
    if (!clCtx || voxClStft960Forward(clCtx, inMono, sampleCount, &rawSpec, &rawFrames) != 0) {
        stft960ForwardCpu(inMono, sampleCount, &rawSpec, &rawFrames);
    }
    if (!rawSpec) return -2;

    // scale to libDF wnorm = 1 / 960 and build padded spec [totalHops, 481, 2]
    const float wnorm = 1.0f / 960.0f;
    float *spec = (float *)calloc(totalHops * dfnBins * 2, sizeof(float));
    for (size_t i = 0; i < rawFrames * dfnBins * 2; ++i) {
        spec[i] = rawSpec[i] * wnorm;
    }
    free(rawSpec);

    // 2. detect silent hops (rms < 1e-7 matching tract.rs) and compute continuous erb/complex features
    uint8_t *hopActive = (uint8_t *)calloc(totalHops, 1);
    int *activeToOrig = (int *)malloc(totalHops * sizeof(int));
    int activeT = 0;

    float meanState[dfnErb];
    float unitState[dfnDfBins];
    for (int i = 0; i < dfnErb; ++i) meanState[i] = -60.0f + (-30.0f) * (float)i / (float)(dfnErb - 1);
    for (int i = 0; i < dfnDfBins; ++i) unitState[i] = 0.001f + (-0.0009f) * (float)i / (float)(dfnDfBins - 1);
    const float normAlpha = 0.99f;

    float *featErb = (float *)calloc(totalHops * dfnErb, sizeof(float));
    float *featSpec = (float *)calloc(totalHops * 2 * dfnDfBins, sizeof(float)); // [activeT, 2, 96]

    for (size_t h = 0; h < totalHops; ++h) {
        // check hop rms matching tract.rs (hop h reads inMono[h*480 .. h*480+479])
        double e = 0.0;
        size_t s0 = h * dfnHop;
        for (size_t k = 0; k < dfnHop; ++k) {
            float v = (s0 + k < sampleCount) ? inMono[s0 + k] : 0.0f;
            e += (double)v * (double)v;
        }
        if ((float)(e / (double)dfnHop) < 1e-7f) {
            hopActive[h] = 0;
            continue;
        }
        hopActive[h] = 1;
        int t = activeT++;
        activeToOrig[t] = (int)h;

        const float *sp = spec + h * dfnBins * 2;
        float *fe = featErb + (size_t)t * dfnErb;
        int binOff = 0;
        for (int b = 0; b < dfnErb; ++b) {
            int w = m->erbWidths[b];
            float invW = 1.0f / (float)w;
            float p = 0.0f;
            for (int j = 0; j < w; ++j) {
                float re = sp[(binOff + j) * 2 + 0];
                float im = sp[(binOff + j) * 2 + 1];
                p += (re * re + im * im) * invW;
            }
            binOff += w;
            float db = log10f(p + 1e-10f) * 10.0f;
            meanState[b] = db * (1.0f - normAlpha) + meanState[b] * normAlpha;
            fe[b] = (db - meanState[b]) * (1.0f / 40.0f);
        }

        float *fsRe = featSpec + (size_t)t * 2 * dfnDfBins;
        float *fsIm = fsRe + dfnDfBins;
        for (int k = 0; k < dfnDfBins; ++k) {
            float re = sp[k * 2 + 0];
            float im = sp[k * 2 + 1];
            float mag = sqrtf(re * re + im * im);
            unitState[k] = mag * (1.0f - normAlpha) + unitState[k] * normAlpha;
            float invS = 1.0f / sqrtf(unitState[k]);
            fsRe[k] = re * invS;
            fsIm[k] = im * invS;
        }
    }
    st.stftMs = nowMs() - t0;
    st.frameCount = totalHops;

    if (activeT == 0) {
        memset(outMono, 0, sampleCount * sizeof(float));
        free(spec); free(hopActive); free(activeToOrig); free(featErb); free(featSpec);
        st.totalMs = nowMs() - tAll0;
        if (stats) *stats = st;
        return 0;
    }

    // 3. encoder (time-major [T, F, 64])
    t0 = nowMs();
    int T = activeT;
    float *e0 = (float *)malloc((size_t)T * 32 * 64 * sizeof(float));
    float *e1 = (float *)malloc((size_t)T * 16 * 64 * sizeof(float));
    float *e2 = (float *)malloc((size_t)T * 8  * 64 * sizeof(float));
    float *e3 = (float *)malloc((size_t)T * 8  * 64 * sizeof(float));
    float *c0 = (float *)malloc((size_t)T * 96 * 64 * sizeof(float));
    float *tmpConv = (float *)malloc((size_t)T * 96 * 64 * sizeof(float));

    // erb_conv0: causal pad (left=2 in t, pad=1 in f), Conv2d(1->64, k=3x3) + bias + relu
    for (int t = 0; t < T; ++t) {
        for (int f = 0; f < 32; ++f) {
            float patch[9];
            for (int dt = 0; dt < 3; ++dt) {
                int tt = t - 2 + dt;
                for (int df = 0; df < 3; ++df) {
                    int ff = f - 1 + df;
                    patch[dt * 3 + df] = (tt >= 0 && ff >= 0 && ff < 32) ? featErb[(size_t)tt * 32 + ff] : 0.0f;
                }
            }
            float *dst = e0 + ((size_t)t * 32 + f) * 64;
            for (int c = 0; c < 64; ++c) {
                const float *wc = m->encErb0W + c * 9;
                float s = m->encErb0B[c];
                for (int k = 0; k < 9; ++k) s += patch[k] * wc[k];
                dst[c] = (s > 0.0f) ? s : 0.0f;
            }
        }
    }

    // erb_conv1 (32->16), erb_conv2 (16->8), erb_conv3 (8->8)
    dwConv1x3Freq(e0, m->encErb1Dw, tmpConv, T, 32, 2);
    pointwiseConv64(clCtx, tmpConv, m->encErb1Pw, m->encErb1B, e1, T * 16, 1);
    dwConv1x3Freq(e1, m->encErb2Dw, tmpConv, T, 16, 2);
    pointwiseConv64(clCtx, tmpConv, m->encErb2Pw, m->encErb2B, e2, T * 8, 1);
    dwConv1x3Freq(e2, m->encErb3Dw, tmpConv, T, 8, 1);
    pointwiseConv64(clCtx, tmpConv, m->encErb3Pw, m->encErb3B, e3, T * 8, 1);

    // df_conv0: causal pad (left=2 in t, pad=1 in f), grouped Conv2d(2->64, g=2, k=3x3) -> PW 64->64 + bias + relu
    for (int t = 0; t < T; ++t) {
        for (int f = 0; f < 96; ++f) {
            float p0[9], p1[9];
            for (int dt = 0; dt < 3; ++dt) {
                int tt = t - 2 + dt;
                for (int df = 0; df < 3; ++df) {
                    int ff = f - 1 + df;
                    if (tt >= 0 && ff >= 0 && ff < 96) {
                        p0[dt * 3 + df] = featSpec[(size_t)tt * 2 * 96 + ff];
                        p1[dt * 3 + df] = featSpec[(size_t)tt * 2 * 96 + 96 + ff];
                    } else {
                        p0[dt * 3 + df] = 0.0f;
                        p1[dt * 3 + df] = 0.0f;
                    }
                }
            }
            float *dst = tmpConv + ((size_t)t * 96 + f) * 64;
            for (int c = 0; c < 32; ++c) {
                const float *wc = m->encDf0W + c * 9;
                float s = 0.0f;
                for (int k = 0; k < 9; ++k) s += p0[k] * wc[k];
                dst[c] = s;
            }
            for (int c = 32; c < 64; ++c) {
                const float *wc = m->encDf0W + c * 9;
                float s = 0.0f;
                for (int k = 0; k < 9; ++k) s += p1[k] * wc[k];
                dst[c] = s;
            }
        }
    }
    pointwiseConv64(clCtx, tmpConv, m->encDf0Pw, m->encDf0B, c0, T * 96, 1);

    // df_conv1: c0 [T, 96, 64] -> [T, 48, 64]
    float *dfC1 = (float *)malloc((size_t)T * 48 * 64 * sizeof(float));
    dwConv1x3Freq(c0, m->encDf1Dw, tmpConv, T, 96, 2);
    pointwiseConv64(clCtx, tmpConv, m->encDf1Pw, m->encDf1B, dfC1, T * 48, 1);

    // df_fc_emb: [T, 48*64=3072] groupedLinear(G=32, in=96, out=16) + relu + e3[T, 512]
    float *comb = (float *)malloc((size_t)T * 512 * sizeof(float));
    groupedLinear(dfC1, m->encDfFcEmb, comb, T, 32, 96, 16, 1);
    free(dfC1);
    for (size_t i = 0; i < (size_t)T * 512; ++i) comb[i] += e3[i];

    // enc emb_gru (linear_in -> gru L0 -> linear_out) -> emb [T, 512] + lsnr [T]
    float *gruIn = (float *)malloc((size_t)T * 256 * sizeof(float));
    float *gruOut = (float *)malloc((size_t)T * 256 * sizeof(float));
    float *emb = (float *)malloc((size_t)T * 512 * sizeof(float));
    float *lsnr = (float *)malloc((size_t)T * sizeof(float));

    groupedLinear(comb, m->encGruLinIn, gruIn, T, 16, 32, 16, 1);
    runGruLayer(clCtx, &m->encGru0, gruIn, gruOut, T, nThreads);
    groupedLinear(gruOut, m->encGruLinOut, emb, T, 16, 16, 32, 1);
    free(comb);

    for (int t = 0; t < T; ++t) {
        float v = dotAvx2(emb + (size_t)t * 512, m->encLsnrW, 512) + m->encLsnrB[0];
        lsnr[t] = sigmoidF(v) * 50.0f - 15.0f;
    }
    st.encMs = nowMs() - t0;

    // build active frame maps for erb_dec and df_dec (exact tract.rs apply_stages state semantics!)
    int *erbIdx = (int *)malloc((size_t)T * sizeof(int));
    int *dfIdx = (int *)malloc((size_t)T * sizeof(int));
    int nErbAct = 0, nDfAct = 0;
    for (int t = 0; t < T; ++t) {
        if (lsnr[t] >= minDb && lsnr[t] <= maxErbDb) erbIdx[nErbAct++] = t;
        if (lsnr[t] >= minDb && lsnr[t] <= maxDfDb)  dfIdx[nDfAct++] = t;
    }
    st.activeErbFrames = (size_t)nErbAct;
    st.activeDfFrames = (size_t)nDfAct;

    // 4. erb decoder (only over active erb frames)
    t0 = nowMs();
    float *erbMaskAct = NULL;
    if (nErbAct > 0) {
        float *embSub = (float *)malloc((size_t)nErbAct * 512 * sizeof(float));
        for (int i = 0; i < nErbAct; ++i) {
            memcpy(embSub + (size_t)i * 512, emb + (size_t)erbIdx[i] * 512, 512 * sizeof(float));
        }
        float *g0 = (float *)malloc((size_t)nErbAct * 256 * sizeof(float));
        float *g1 = (float *)malloc((size_t)nErbAct * 256 * sizeof(float));
        float *g2 = (float *)malloc((size_t)nErbAct * 256 * sizeof(float));
        float *dec = (float *)malloc((size_t)nErbAct * 8 * 64 * sizeof(float));

        groupedLinear(embSub, m->erbGruLinIn, g0, nErbAct, 16, 32, 16, 1);
        runGruLayer(clCtx, &m->erbGru1, g0, g1, nErbAct, nThreads);
        runGruLayer(clCtx, &m->erbGru2, g1, g2, nErbAct, nThreads);
        groupedLinear(g2, m->erbGruLinOut, dec, nErbAct, 16, 16, 32, 1);
        free(embSub); free(g0); free(g1); free(g2);

        // conv3p(e3) + dec -> convt3 [8]
        for (int i = 0; i < nErbAct; ++i) {
            const float *srcE3 = e3 + (size_t)erbIdx[i] * 8 * 64;
            float *dst = dec + (size_t)i * 8 * 64;
            for (int f = 0; f < 8; ++f) {
                for (int c = 0; c < 64; ++c) {
                    float s = srcE3[f * 64 + c] * m->erbConv3pW[c] + m->erbConv3pB[c];
                    dst[f * 64 + c] += (s > 0.0f) ? s : 0.0f;
                }
            }
        }
        float *d3 = (float *)malloc((size_t)nErbAct * 8 * 64 * sizeof(float));
        dwConv1x3Freq(dec, m->erbConvt3Dw, tmpConv, nErbAct, 8, 1);
        pointwiseConv64(clCtx, tmpConv, m->erbConvt3Pw, m->erbConvt3B, d3, nErbAct * 8, 1);
        free(dec);

        // conv2p(e2) + d3 -> convt2 [8 -> 16]
        for (int i = 0; i < nErbAct; ++i) {
            const float *srcE2 = e2 + (size_t)erbIdx[i] * 8 * 64;
            float *dst = d3 + (size_t)i * 8 * 64;
            for (int f = 0; f < 8; ++f) {
                for (int c = 0; c < 64; ++c) {
                    float s = srcE2[f * 64 + c] * m->erbConv2pW[c] + m->erbConv2pB[c];
                    dst[f * 64 + c] += (s > 0.0f) ? s : 0.0f;
                }
            }
        }
        float *d2 = (float *)malloc((size_t)nErbAct * 16 * 64 * sizeof(float));
        dwConvT1x3Freq(d3, m->erbConvt2Dw, tmpConv, nErbAct, 8);
        pointwiseConv64(clCtx, tmpConv, m->erbConvt2Pw, m->erbConvt2B, d2, nErbAct * 16, 1);
        free(d3);

        // conv1p(e1) + d2 -> convt1 [16 -> 32]
        for (int i = 0; i < nErbAct; ++i) {
            const float *srcE1 = e1 + (size_t)erbIdx[i] * 16 * 64;
            float *dst = d2 + (size_t)i * 16 * 64;
            for (int f = 0; f < 16; ++f) {
                for (int c = 0; c < 64; ++c) {
                    float s = srcE1[f * 64 + c] * m->erbConv1pW[c] + m->erbConv1pB[c];
                    dst[f * 64 + c] += (s > 0.0f) ? s : 0.0f;
                }
            }
        }
        float *d1 = (float *)malloc((size_t)nErbAct * 32 * 64 * sizeof(float));
        dwConvT1x3Freq(d2, m->erbConvt1Dw, tmpConv, nErbAct, 16);
        pointwiseConv64(clCtx, tmpConv, m->erbConvt1Pw, m->erbConvt1B, d1, nErbAct * 32, 1);
        free(d2);

        // conv0p(e0) + d1 -> conv0_out (64->1, k=1x3, pad=1) + bias + sigmoid -> erbMaskAct [nErbAct, 32]
        for (int i = 0; i < nErbAct; ++i) {
            const float *srcE0 = e0 + (size_t)erbIdx[i] * 32 * 64;
            float *dst = d1 + (size_t)i * 32 * 64;
            for (int f = 0; f < 32; ++f) {
                for (int c = 0; c < 64; ++c) {
                    float s = srcE0[f * 64 + c] * m->erbConv0pW[c] + m->erbConv0pB[c];
                    dst[f * 64 + c] += (s > 0.0f) ? s : 0.0f;
                }
            }
        }
        erbMaskAct = (float *)malloc((size_t)nErbAct * 32 * sizeof(float));
        float wOutT[3][64] __attribute__((aligned(32)));
        for (int c = 0; c < 64; ++c) {
            wOutT[0][c] = m->erbConv0OutW[c * 3 + 0];
            wOutT[1][c] = m->erbConv0OutW[c * 3 + 1];
            wOutT[2][c] = m->erbConv0OutW[c * 3 + 2];
        }
        for (int i = 0; i < nErbAct; ++i) {
            const float *inT = d1 + (size_t)i * 32 * 64;
            float *mOut = erbMaskAct + (size_t)i * 32;
            for (int f = 0; f < 32; ++f) {
                float s = m->erbConv0OutB[0] + dotAvx2(inT + f * 64, wOutT[1], 64);
                if (f > 0)  s += dotAvx2(inT + (f - 1) * 64, wOutT[0], 64);
                if (f < 31) s += dotAvx2(inT + (f + 1) * 64, wOutT[2], 64);
                mOut[f] = sigmoidF(s);
            }
        }
        free(d1);
    }
    st.erbDecMs = nowMs() - t0;

    // 5. df decoder (only over active df frames)
    t0 = nowMs();
    float *dfCoefsAct = NULL;
    if (nDfAct > 0) {
        float *embSub = (float *)malloc((size_t)nDfAct * 512 * sizeof(float));
        for (int i = 0; i < nDfAct; ++i) {
            memcpy(embSub + (size_t)i * 512, emb + (size_t)dfIdx[i] * 512, 512 * sizeof(float));
        }
        float *g0 = (float *)malloc((size_t)nDfAct * 256 * sizeof(float));
        float *g1 = (float *)malloc((size_t)nDfAct * 256 * sizeof(float));
        float *g2 = (float *)malloc((size_t)nDfAct * 256 * sizeof(float));
        float *skip = (float *)malloc((size_t)nDfAct * 256 * sizeof(float));

        groupedLinear(embSub, m->dfGruLinIn, g0, nDfAct, 8, 64, 32, 1);
        runGruLayer(clCtx, &m->dfGru3, g0, g1, nDfAct, nThreads);
        runGruLayer(clCtx, &m->dfGru4, g1, g2, nDfAct, nThreads);
        groupedLinear(embSub, m->dfSkipW, skip, nDfAct, 16, 32, 16, 0);
        for (size_t i = 0; i < (size_t)nDfAct * 256; ++i) g2[i] += skip[i];
        free(embSub); free(g0); free(g1); free(skip);

        // df_out [nDfAct, 960] -> tanh
        dfCoefsAct = (float *)malloc((size_t)nDfAct * 960 * sizeof(float));
        groupedLinear(g2, m->dfOutW, dfCoefsAct, nDfAct, 16, 16, 60, 0);
        free(g2);
        for (size_t i = 0; i < (size_t)nDfAct * 960; ++i) dfCoefsAct[i] = tanhf(dfCoefsAct[i]);

        // df_convp: c0 causal time-pad 4 (over active df sequence matching pulsed tract!), group=2 k=(5,1) -> PW 10->10 + bias + relu
        // transpose dfConvpW [10, 32, 5, 1] -> wP[10, 5, 32] for contiguous avx2 dot across 32 ch
        float wP[10][5][32] __attribute__((aligned(32)));
        for (int o = 0; o < 10; ++o) {
            for (int c = 0; c < 32; ++c) {
                for (int dt = 0; dt < 5; ++dt) {
                    wP[o][dt][c] = m->dfConvpW[((o * 32) + c) * 5 + dt];
                }
            }
        }
        for (int i = 0; i < nDfAct; ++i) {
            float *dstCoef = dfCoefsAct + (size_t)i * 960;
            for (int f = 0; f < 96; ++f) {
                float mid[10];
                for (int o = 0; o < 10; ++o) {
                    int chOff = (o < 5) ? 0 : 32;
                    float s = 0.0f;
                    for (int dt = 0; dt < 5; ++dt) {
                        int ii = i - 4 + dt;
                        if (ii < 0) continue;
                        const float *cRow = c0 + ((size_t)dfIdx[ii] * 96 + f) * 64 + chOff;
                        s += dotAvx2(cRow, wP[o][dt], 32);
                    }
                    mid[o] = s;
                }
                for (int o = 0; o < 10; ++o) {
                    float s = m->dfConvpB[o];
                    const float *pw = m->dfConvpPw + o * 10;
                    for (int k = 0; k < 10; ++k) s += mid[k] * pw[k];
                    dstCoef[f * 10 + o] += (s > 0.0f) ? s : 0.0f;
                }
            }
        }
    }
    st.dfDecMs = nowMs() - t0;

    // 6. apply erb mask + 5-tap complex df + post_filter + atten_lim + 0-delay istft
    t0 = nowMs();
    float *enhSpec = (float *)calloc(origFrames * dfnBins * 2, sizeof(float));
    const float attenLim = (attenLimDb >= 100.0f) ? 0.0f : powf(10.0f, -fabsf(attenLimDb) / 20.0f);

    // map original hop index h -> active index t, erb index, df index
    int *hopToT = (int *)malloc(totalHops * sizeof(int));
    int *tToErb = (int *)malloc((size_t)T * sizeof(int));
    int *tToDf = (int *)malloc((size_t)T * sizeof(int));
    for (size_t h = 0; h < totalHops; ++h) hopToT[h] = -1;
    for (int t = 0; t < T; ++t) { hopToT[activeToOrig[t]] = t; tToErb[t] = -1; tToDf[t] = -1; }
    for (int i = 0; i < nErbAct; ++i) tToErb[erbIdx[i]] = i;
    for (int i = 0; i < nDfAct; ++i)  tToDf[dfIdx[i]] = i;

    for (size_t f = 0; f < origFrames; ++f) {
        size_t hEnc = f + 2; // lookahead = 2: encoder hop hEnc predicts frame f = hEnc - 2
        float *outBin = enhSpec + f * dfnBins * 2;
        const float *noisyBin = spec + f * dfnBins * 2;
        int t = (hEnc < totalHops) ? hopToT[hEnc] : -1;

        if (t < 0) {
            // silent hop (rms < 1e-7) -> exact zero output matching tract.rs
            continue;
        }

        float frameLsnr = lsnr[t];
        int applyGains = (frameLsnr >= minDb && frameLsnr <= maxErbDb);
        int applyZeros = (frameLsnr < minDb);
        int applyDf = (frameLsnr >= minDb && frameLsnr <= maxDfDb);

        // start from noisy frame f (or masked frame f)
        if (applyZeros) {
            memset(outBin, 0, dfnBins * 2 * sizeof(float));
        } else {
            memcpy(outBin, noisyBin, dfnBins * 2 * sizeof(float));
            if (applyGains && tToErb[t] >= 0) {
                const float *mask = erbMaskAct + (size_t)tToErb[t] * dfnErb;
                int binOff = 0;
                for (int b = 0; b < dfnErb; ++b) {
                    float g = mask[b];
                    int w = m->erbWidths[b];
                    for (int j = 0; j < w; ++j) {
                        outBin[(binOff + j) * 2 + 0] *= g;
                        outBin[(binOff + j) * 2 + 1] *= g;
                    }
                    binOff += w;
                }
            }
        }

        // overwrite low 96 bins with 5-tap complex deep filter over noisy frames [f-2 .. f+2]
        if (applyDf && tToDf[t] >= 0) {
            const float *coefs = dfCoefsAct + (size_t)tToDf[t] * 960;
            for (int k = 0; k < dfnDfBins; ++k) {
                float accRe = 0.0f, accIm = 0.0f;
                for (int tap = 0; tap < dfnDfOrder; ++tap) {
                    long fTap = (long)f - 2 + tap;
                    if (fTap < 0 || (size_t)fTap >= totalHops) continue;
                    const float *sBin = spec + (size_t)fTap * dfnBins * 2 + k * 2;
                    float cRe = coefs[k * 10 + tap * 2 + 0];
                    float cIm = coefs[k * 10 + tap * 2 + 1];
                    accRe += sBin[0] * cRe - sBin[1] * cIm;
                    accIm += sBin[0] * cIm + sBin[1] * cRe;
                }
                outBin[k * 2 + 0] = accRe;
                outBin[k * 2 + 1] = accIm;
            }
        }

        if (applyGains && pfBeta > 0.0f) {
            applyDfnPostFilter(noisyBin, outBin, pfBeta);
        }

        if (attenLim > 0.0f) {
            float keep = 1.0f - attenLim;
            for (int k = 0; k < dfnBins * 2; ++k) {
                outBin[k] = outBin[k] * keep + noisyBin[k] * attenLim;
            }
        }

        // undo wnorm = 1/960 before our normalized stft960InverseCpu
        for (int k = 0; k < dfnBins * 2; ++k) {
            outBin[k] *= 960.0f;
        }
    }

    if (!clCtx || voxClStft960Inverse(clCtx, enhSpec, origFrames, sampleCount, outMono) != 0) {
        stft960InverseCpu(enhSpec, origFrames, sampleCount, outMono);
    }
    st.synthMs = nowMs() - t0;
    st.totalMs = nowMs() - tAll0;
    st.usedOpenCl = (clCtx != NULL);
    if (stats) *stats = st;

    free(enhSpec); free(spec); free(hopActive); free(activeToOrig);
    free(featErb); free(featSpec); free(e0); free(e1); free(e2); free(e3); free(c0);
    free(tmpConv); free(gruIn); free(gruOut); free(emb); free(lsnr);
    free(erbIdx); free(dfIdx); free(erbMaskAct); free(dfCoefsAct);
    free(hopToT); free(tToErb); free(tToDf);
    return 0;
}
