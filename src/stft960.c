#include "vox.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define voxFftSize 960
#define voxHopSize 480
#define voxBins 481
#define voxPi 3.14159265358979323846

static float vorbisWindow[voxFftSize];
static int windowReady = 0;

static void initVorbisWindow(void) {
    if (windowReady) return;
    for (int n = 0; n < voxFftSize; ++n) {
        double s = sin(voxPi * ((double)n + 0.5) / (double)voxFftSize);
        vorbisWindow[n] = (float)sin(0.5 * voxPi * s * s);
    }
    windowReady = 1;
}

typedef struct { float re, im; } cpx32;

static inline cpx32 cpxAdd(cpx32 a, cpx32 b) { return (cpx32){ a.re + b.re, a.im + b.im }; }
static inline cpx32 cpxSub(cpx32 a, cpx32 b) { return (cpx32){ a.re - b.re, a.im - b.im }; }
static inline cpx32 cpxMul(cpx32 a, cpx32 b) {
    return (cpx32){ a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re };
}

static void stockhamStage(const cpx32 *in, cpx32 *out, int n, int s, int radix, float dir) {
    int q = n / (radix * s);
    double baseAng = (double)dir * 2.0 * voxPi / (double)(radix * s);
    double radAng = (double)dir * 2.0 * voxPi / (double)radix;

    cpx32 rTw[5][5];
    for (int r = 0; r < radix; ++r) {
        for (int p = 0; p < radix; ++p) {
            double ang = radAng * (double)(r * p);
            rTw[r][p] = (cpx32){ (float)cos(ang), (float)sin(ang) };
        }
    }

    for (int j = 0; j < q; ++j) {
        for (int k = 0; k < s; ++k) {
            cpx32 b[5];
            b[0] = in[j * s + k];
            for (int p = 1; p < radix; ++p) {
                double ang = baseAng * (double)(p * k);
                cpx32 tw = { (float)cos(ang), (float)sin(ang) };
                b[p] = cpxMul(in[(p * q + j) * s + k], tw);
            }
            for (int r = 0; r < radix; ++r) {
                cpx32 acc = b[0];
                for (int p = 1; p < radix; ++p) {
                    acc = cpxAdd(acc, cpxMul(b[p], rTw[r][p]));
                }
                out[(j * radix + r) * s + k] = acc;
            }
        }
    }
}

static void fft480Cpu(cpx32 *bufA, cpx32 *bufB, float dir) {
    // 480 = 5 * 3 * 2 * 4 * 4 (5 stages: A->B->A->B->A->B, copy back to A)
    stockhamStage(bufA, bufB, 480, 1,   5, dir);
    stockhamStage(bufB, bufA, 480, 5,   3, dir);
    stockhamStage(bufA, bufB, 480, 15,  2, dir);
    stockhamStage(bufB, bufA, 480, 30,  4, dir);
    stockhamStage(bufA, bufB, 480, 120, 4, dir);
    memcpy(bufA, bufB, 480 * sizeof(cpx32));
}

void stft960ForwardCpu(const float *mono, size_t sampleCount, float **outSpec, size_t *outFrames) {
    initVorbisWindow();
    // pad 480 zeros at start and enough at end for exact 0-sample overlap-add recovery
    size_t frameCount = (sampleCount + voxHopSize - 1) / voxHopSize + 1;
    float *spec = (float *)calloc(frameCount * voxBins * 2, sizeof(float));
    *outSpec = spec;
    *outFrames = frameCount;
    if (!spec) return;

    cpx32 bufA[480], bufB[480];
    for (size_t f = 0; f < frameCount; ++f) {
        long base = (long)f * voxHopSize - voxHopSize;
        for (int k = 0; k < 480; ++k) {
            long i0 = base + 2 * k;
            long i1 = base + 2 * k + 1;
            float s0 = (i0 >= 0 && (size_t)i0 < sampleCount) ? mono[i0] : 0.0f;
            float s1 = (i1 >= 0 && (size_t)i1 < sampleCount) ? mono[i1] : 0.0f;
            bufA[k].re = s0 * vorbisWindow[2 * k];
            bufA[k].im = s1 * vorbisWindow[2 * k + 1];
        }
        fft480Cpu(bufA, bufB, -1.0f);

        float *dst = spec + f * voxBins * 2;
        dst[0] = bufA[0].re + bufA[0].im;
        dst[1] = 0.0f;
        dst[480 * 2 + 0] = bufA[0].re - bufA[0].im;
        dst[480 * 2 + 1] = 0.0f;
        for (int k = 1; k < 480; ++k) {
            cpx32 a = bufA[k];
            cpx32 b = { bufA[480 - k].re, -bufA[480 - k].im };
            cpx32 even = { 0.5f * (a.re + b.re), 0.5f * (a.im + b.im) };
            cpx32 odd = { 0.5f * (a.im - b.im), -0.5f * (a.re - b.re) };
            double ang = -2.0 * voxPi * (double)k / (double)voxFftSize;
            cpx32 w = { (float)cos(ang), (float)sin(ang) };
            cpx32 xk = cpxAdd(even, cpxMul(w, odd));
            dst[k * 2 + 0] = xk.re;
            dst[k * 2 + 1] = xk.im;
        }
    }
}

void stft960InverseCpu(const float *spec, size_t frameCount, size_t targetSamples, float *outMono) {
    initVorbisWindow();
    memset(outMono, 0, targetSamples * sizeof(float));
    cpx32 bufA[480], bufB[480];
    const float invN = 1.0f / 480.0f;

    for (size_t f = 0; f < frameCount; ++f) {
        const float *src = spec + f * voxBins * 2;
        bufA[0].re = 0.5f * (src[0] + src[480 * 2]);
        bufA[0].im = 0.5f * (src[0] - src[480 * 2]);
        for (int k = 1; k < 480; ++k) {
            cpx32 a = { src[k * 2], src[k * 2 + 1] };
            cpx32 b = { src[(480 - k) * 2], -src[(480 - k) * 2 + 1] };
            cpx32 even = { 0.5f * (a.re + b.re), 0.5f * (a.im + b.im) };
            cpx32 diff = { 0.5f * (a.re - b.re), 0.5f * (a.im - b.im) };
            double ang = 2.0 * voxPi * (double)k / (double)voxFftSize;
            cpx32 wInv = { (float)cos(ang), (float)sin(ang) };
            cpx32 odd = cpxMul(wInv, diff);
            bufA[k].re = even.re - odd.im;
            bufA[k].im = even.im + odd.re;
        }
        fft480Cpu(bufA, bufB, 1.0f);

        long base = (long)f * voxHopSize - voxHopSize;
        for (int k = 0; k < 480; ++k) {
            long i0 = base + 2 * k;
            long i1 = base + 2 * k + 1;
            if (i0 >= 0 && (size_t)i0 < targetSamples) {
                outMono[i0] += (bufA[k].re * invN) * vorbisWindow[2 * k];
            }
            if (i1 >= 0 && (size_t)i1 < targetSamples) {
                outMono[i1] += (bufA[k].im * invN) * vorbisWindow[2 * k + 1];
            }
        }
    }
}

void applySpectralDeesserCpu(float *spec, size_t frameCount, float ratio, float threshDb, float maxCutDb) {
    if (ratio <= 1.0f || maxCutDb <= 0.0f) return;
    // 50 hz/bin at 48 khz: vocal band 300-4000 hz (bins 6..80), sibilance 4000-9000 hz (bins 80..180)
    float smoothGainDb = 0.0f;
    const float releaseAlpha = expf(-10.0f / 60.0f); // 10 ms hop, 60 ms release

    for (size_t f = 0; f < frameCount; ++f) {
        float *bins = spec + f * voxBins * 2;
        float eVocal = 1e-12f;
        float eSib = 1e-12f;
        for (int k = 6; k < 80; ++k) {
            float re = bins[k * 2], im = bins[k * 2 + 1];
            eVocal += re * re + im * im;
        }
        for (int k = 80; k <= 180; ++k) {
            float re = bins[k * 2], im = bins[k * 2 + 1];
            eSib += re * re + im * im;
        }

        float sibLevelDb = 10.0f * log10f(eSib / (960.0f * 960.0f) + 1e-12f);
        float relDb = 10.0f * log10f(eSib / eVocal);
        float targetCutDb = 0.0f;
        if (sibLevelDb > -52.0f && relDb > threshDb) {
            targetCutDb = (relDb - threshDb) * (1.0f - 1.0f / ratio);
            if (targetCutDb > maxCutDb) targetCutDb = maxCutDb;
        }

        if (targetCutDb > smoothGainDb) {
            smoothGainDb = targetCutDb; // 1-frame attack
        } else {
            smoothGainDb = releaseAlpha * smoothGainDb + (1.0f - releaseAlpha) * targetCutDb;
        }

        if (smoothGainDb > 0.05f) {
            float g = powf(10.0f, -smoothGainDb / 20.0f);
            for (int k = 76; k <= 184; ++k) {
                // smooth 4-bin taper at edges to avoid time-domain ringing
                float edge = 1.0f;
                if (k < 80) edge = (float)(k - 76) * 0.25f;
                else if (k > 180) edge = (float)(184 - k) * 0.25f;
                float bk = 1.0f + edge * (g - 1.0f);
                bins[k * 2 + 0] *= bk;
                bins[k * 2 + 1] *= bk;
            }
        }
    }
}
