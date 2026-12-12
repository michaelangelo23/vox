#define _POSIX_C_SOURCE 200809L
#include "vox.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define voxPi 3.14159265358979323846

static double nowMs(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

// --- double-precision transposed direct form ii biquad ---

typedef struct {
    double b0, b1, b2, a1, a2;
    double z1, z2;
} biquadState;

static void biquadReset(biquadState *bq) { bq->z1 = 0.0; bq->z2 = 0.0; }

static void biquadHighPass(biquadState *bq, double fs, double fc, double q) {
    double w0 = 2.0 * voxPi * fc / fs;
    double cs = cos(w0), sn = sin(w0);
    double alpha = sn / (2.0 * q);
    double a0 = 1.0 + alpha;
    bq->b0 = (1.0 + cs) * 0.5 / a0;
    bq->b1 = -(1.0 + cs) / a0;
    bq->b2 = (1.0 + cs) * 0.5 / a0;
    bq->a1 = (-2.0 * cs) / a0;
    bq->a2 = (1.0 - alpha) / a0;
    biquadReset(bq);
}

static void biquadLowPass(biquadState *bq, double fs, double fc, double q) {
    double w0 = 2.0 * voxPi * fc / fs;
    double cs = cos(w0), sn = sin(w0);
    double alpha = sn / (2.0 * q);
    double a0 = 1.0 + alpha;
    bq->b0 = (1.0 - cs) * 0.5 / a0;
    bq->b1 = (1.0 - cs) / a0;
    bq->b2 = (1.0 - cs) * 0.5 / a0;
    bq->a1 = (-2.0 * cs) / a0;
    bq->a2 = (1.0 - alpha) / a0;
    biquadReset(bq);
}

static void biquadPeaking(biquadState *bq, double fs, double fc, double q, double gainDb) {
    double a = pow(10.0, gainDb / 40.0);
    double w0 = 2.0 * voxPi * fc / fs;
    double cs = cos(w0), sn = sin(w0);
    double alpha = sn / (2.0 * q);
    double a0 = 1.0 + alpha / a;
    bq->b0 = (1.0 + alpha * a) / a0;
    bq->b1 = (-2.0 * cs) / a0;
    bq->b2 = (1.0 - alpha * a) / a0;
    bq->a1 = (-2.0 * cs) / a0;
    bq->a2 = (1.0 - alpha / a) / a0;
    biquadReset(bq);
}

static inline double biquadTick(biquadState *bq, double x) {
    double y = bq->b0 * x + bq->z1;
    bq->z1 = bq->b1 * x - bq->a1 * y + bq->z2;
    bq->z2 = bq->b2 * x - bq->a2 * y;
    return y;
}

static void applyBiquadInPlace(biquadState *bq, float *buf, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        buf[i] = (float)biquadTick(bq, (double)buf[i]);
    }
}

// --- room-boxiness resonant peak detector (250-500 hz) ---

static double goertzelPower(const float *x, size_t n, double fs, double freqHz) {
    double w = 2.0 * voxPi * freqHz / fs;
    double coeff = 2.0 * cos(w);
    double s1 = 0.0, s2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double s0 = (double)x[i] + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    double p = s1 * s1 + s2 * s2 - coeff * s1 * s2;
    return p / ((double)n * (double)n + 1e-12);
}

static void detectBoxinessMode(const float *buf, size_t n, int fs, double *outFreq, double *outCutDb) {
    *outFreq = 0.0;
    *outCutDb = 0.0;
    if (n < (size_t)fs) return;

    // probe 250-500 hz in 15 hz steps across 100 ms voiced frames, requiring stationarity
    const int nFreqs = 17;
    double freqs[17];
    for (int k = 0; k < nFreqs; ++k) freqs[k] = 250.0 + (double)k * 15.0;

    size_t win = (size_t)(fs / 10); // 100 ms
    size_t nWins = n / win;
    double sumDb[17] = {0};
    int hits[17] = {0};
    int voicedCount = 0;

    for (size_t w = 0; w < nWins; ++w) {
        const float *seg = buf + w * win;
        double e = 0.0;
        for (size_t i = 0; i < win; ++i) e += (double)seg[i] * (double)seg[i];
        double rmsDb = 10.0 * log10(e / (double)win + 1e-12);
        if (rmsDb < -30.0) continue; // voiced frames only
        voicedCount++;

        double fDb[17];
        double meanBand = 0.0;
        for (int k = 0; k < nFreqs; ++k) {
            fDb[k] = 10.0 * log10(goertzelPower(seg, win, (double)fs, freqs[k]) + 1e-14);
            meanBand += fDb[k];
        }
        meanBand /= (double)nFreqs;
        for (int k = 0; k < nFreqs; ++k) {
            double prom = fDb[k] - meanBand;
            sumDb[k] += prom;
            if (prom >= 2.0) hits[k]++;
        }
    }

    if (voicedCount < 8) return;
    int bestK = -1;
    double bestProm = 2.8;
    for (int k = 1; k < nFreqs - 1; ++k) {
        double avgProm = sumDb[k] / (double)voicedCount;
        double stationarity = (double)hits[k] / (double)voicedCount;
        if (avgProm > bestProm && stationarity >= 0.65) {
            bestProm = avgProm;
            bestK = k;
        }
    }
    if (bestK >= 0) {
        *outFreq = freqs[bestK];
        double cut = 0.65 * bestProm;
        if (cut > 4.5) cut = 4.5;
        *outCutDb = -cut;
    }
}

// --- itu-r bs.1770-4 k-weighted integrated loudness ---

double measureIntegratedLufs(const float *mono, size_t sampleCount, int sampleRate, int dualMonoStereo) {
    if (!mono || sampleCount == 0 || sampleRate <= 0) return -70.0;

    // exact bs.1770-4 48 khz k-weighting coefficients
    biquadState stage1 = {
        1.53512485958697, -2.69169618940638, 1.19839281085285,
        -1.69065929318241, 0.73248077421585, 0.0, 0.0
    };
    biquadState stage2 = {
        1.0, -2.0, 1.0,
        -1.99004745483398, 0.99007225036621, 0.0, 0.0
    };

    double *kBuf = (double *)malloc(sampleCount * sizeof(double));
    if (!kBuf) return -70.0;
    for (size_t i = 0; i < sampleCount; ++i) {
        double y = biquadTick(&stage1, (double)mono[i]);
        kBuf[i] = biquadTick(&stage2, y);
    }

    size_t blockLen = (size_t)(sampleRate * 4 / 10); // 400 ms
    size_t stepLen = (size_t)(sampleRate / 10);      // 100 ms (75% overlap)
    if (sampleCount < blockLen) {
        double sumSq = 0.0;
        for (size_t i = 0; i < sampleCount; ++i) sumSq += kBuf[i] * kBuf[i];
        free(kBuf);
        double z = (sumSq / (double)sampleCount) * (dualMonoStereo ? 2.0 : 1.0);
        return (z > 1e-12) ? (-0.691 + 10.0 * log10(z)) : -70.0;
    }

    size_t nBlocks = (sampleCount - blockLen) / stepLen + 1;
    double *blockZ = (double *)malloc(nBlocks * sizeof(double));
    if (!blockZ) { free(kBuf); return -70.0; }

    double chMult = dualMonoStereo ? 2.0 : 1.0;
    double sumAbs = 0.0;
    size_t countAbs = 0;

    for (size_t b = 0; b < nBlocks; ++b) {
        size_t start = b * stepLen;
        double e = 0.0;
        for (size_t i = 0; i < blockLen; ++i) {
            double v = kBuf[start + i];
            e += v * v;
        }
        double z = (e / (double)blockLen) * chMult;
        blockZ[b] = z;
        double lBlock = (z > 1e-12) ? (-0.691 + 10.0 * log10(z)) : -120.0;
        if (lBlock > -70.0) {
            sumAbs += z;
            countAbs++;
        }
    }
    free(kBuf);

    if (countAbs == 0) {
        free(blockZ);
        return -70.0;
    }

    double gammaR = -0.691 + 10.0 * log10(sumAbs / (double)countAbs) - 10.0;
    double sumRel = 0.0;
    size_t countRel = 0;
    for (size_t b = 0; b < nBlocks; ++b) {
        double lBlock = (blockZ[b] > 1e-12) ? (-0.691 + 10.0 * log10(blockZ[b])) : -120.0;
        if (lBlock > -70.0 && lBlock > gammaR) {
            sumRel += blockZ[b];
            countRel++;
        }
    }
    free(blockZ);
    if (countRel == 0) return -70.0;
    return -0.691 + 10.0 * log10(sumRel / (double)countRel);
}

// --- 4x polyphase kaiser-sinc fir true-peak detector & 0-delay lookahead limiter ---

static double besselI0(double x) {
    double sum = 1.0, term = 1.0;
    double halfX = 0.5 * x;
    for (int k = 1; k <= 25; ++k) {
        term *= (halfX / (double)k) * (halfX / (double)k);
        sum += term;
    }
    return sum;
}

static float polyFir[4][12];
static int polyFirReady = 0;

static void initPolyphase4xFir(void) {
    if (polyFirReady) return;
    const double beta = 7.5;
    const double invI0 = 1.0 / besselI0(beta);
    const int taps = 12;
    const int center = 5;

    for (int p = 0; p < 4; ++p) {
        double frac = (double)p * 0.25;
        double sum = 0.0;
        double tmp[12];
        for (int k = 0; k < taps; ++k) {
            double t = (double)(k - center) - frac;
            double sinc = (fabs(t) < 1e-12) ? 1.0 : sin(voxPi * t) / (voxPi * t);
            double normPos = (t / 6.0);
            double win = (fabs(normPos) <= 1.0)
                ? besselI0(beta * sqrt(1.0 - normPos * normPos)) * invI0
                : 0.0;
            tmp[k] = sinc * win;
            sum += tmp[k];
        }
        for (int k = 0; k < taps; ++k) {
            polyFir[p][k] = (float)(tmp[k] / sum);
        }
    }
    polyFirReady = 1;
}

static inline float sampleTruePeak4x(const float *x, size_t n, size_t i) {
    float maxAbs = fabsf(x[i]);
    for (int p = 1; p < 4; ++p) {
        float acc = 0.0f;
        for (int k = 0; k < 12; ++k) {
            long idx = (long)i + (long)(k - 5);
            if (idx >= 0 && (size_t)idx < n) {
                acc += polyFir[p][k] * x[idx];
            }
        }
        float a = fabsf(acc);
        if (a > maxAbs) maxAbs = a;
    }
    return maxAbs;
}

double measureTruePeakLinear4x(const float *mono, size_t sampleCount) {
    initPolyphase4xFir();
    double peak = 0.0;
    for (size_t i = 0; i < sampleCount; ++i) {
        float tp = sampleTruePeak4x(mono, sampleCount, i);
        if ((double)tp > peak) peak = (double)tp;
    }
    return peak;
}

static void applyLookaheadTruePeakLimiter(float *buf, size_t n, int sampleRate, float ceilingLin) {
    initPolyphase4xFir();
    if (n == 0) return;

    size_t win = (size_t)(sampleRate * 15 / 10000); // 1.5 ms = 72 samples at 48 khz
    if (win < 8) win = 8;

    float *gReq = (float *)malloc(n * sizeof(float));
    float *gMin = (float *)malloc(n * sizeof(float));
    size_t *dq = (size_t *)malloc(n * sizeof(size_t));
    if (!gReq || !gMin || !dq) {
        free(gReq); free(gMin); free(dq);
        return;
    }

    for (size_t i = 0; i < n; ++i) {
        float tp = sampleTruePeak4x(buf, n, i);
        gReq[i] = (tp > ceilingLin) ? (ceilingLin / tp) : 1.0f;
    }

    // sliding minimum over [i, i + win - 1] via monotonic deque
    size_t head = 0, tail = 0;
    for (size_t i = 0; i < n; ++i) {
        while (head < tail && dq[head] + win <= i) head++;
        while (head < tail && gReq[dq[tail - 1]] >= gReq[i]) tail--;
        dq[tail++] = i;
        if (i + 1 >= win) {
            gMin[i + 1 - win] = gReq[dq[head]];
        }
    }
    for (size_t i = (n > win ? n - win + 1 : 0); i < n; ++i) {
        while (head < tail && dq[head] < i) head++;
        gMin[i] = gReq[dq[head]];
    }

    // smooth attack average + exponential release, guaranteeing g[i] <= gReq[i]
    double relCoeff = 1.0 - exp(-1.0 / ((double)sampleRate * 0.060));
    double runSum = 0.0;
    float gPrev = 1.0f;
    for (size_t i = 0; i < n; ++i) {
        runSum += (double)gMin[i];
        if (i >= win) runSum -= (double)gMin[i - win];
        double denom = (double)((i + 1 < win) ? (i + 1) : win);
        float a = (float)(runSum / denom);
        if (a > gReq[i]) a = gReq[i];

        float gRel = gPrev + (float)((1.0 - (double)gPrev) * relCoeff);
        float g = (a < gRel) ? a : gRel;
        if (g > gReq[i]) g = gReq[i];
        buf[i] *= g;
        gPrev = g;
    }

    free(gReq);
    free(gMin);
    free(dq);
}

// --- soft-knee vocal compressor and thresholded phrase leveler ---

static void applySoftCompressor(float *buf, size_t n, int fs, const voxPreset *p) {
    if (p->compRatio <= 1.01f) return;
    double atk = exp(-1.0 / ((double)fs * (double)p->compAttackMs * 1e-3));
    double rel = exp(-1.0 / ((double)fs * (double)p->compReleaseMs * 1e-3));
    double env = 0.0;
    double thresh = (double)p->compThreshDb;
    double knee = (double)p->compKneeDb;
    double ratio = (double)p->compRatio;
    double makeup = pow(10.0, (double)p->compMakeupDb / 20.0);

    for (size_t i = 0; i < n; ++i) {
        double ax = fabs((double)buf[i]);
        double coeff = (ax > env) ? atk : rel;
        env = coeff * env + (1.0 - coeff) * ax;
        double envDb = 20.0 * log10(env + 1e-9);
        double over = envDb - thresh;
        double grDb = 0.0;
        if (over > 0.5 * knee) {
            grDb = over * (1.0 - 1.0 / ratio);
        } else if (over > -0.5 * knee && knee > 0.01) {
            double x = over + 0.5 * knee;
            grDb = (1.0 - 1.0 / ratio) * (x * x) / (2.0 * knee);
        }
        double g = pow(10.0, -grDb / 20.0) * makeup;
        buf[i] = (float)((double)buf[i] * g);
    }
}

static void applyThresholdedLeveler(float *buf, size_t n, int fs, const voxPreset *p) {
    if (p->levelMaxGain <= 1.01f || p->levelFrameMs <= 0.0f) return;
    size_t frameLen = (size_t)((double)fs * (double)p->levelFrameMs * 1e-3);
    if (frameLen < 128) frameLen = 128;
    size_t nFrames = (n + frameLen - 1) / frameLen;
    if (nFrames < 2) return;

    float *rawGain = (float *)malloc(nFrames * sizeof(float));
    float *smGain = (float *)malloc(nFrames * sizeof(float));
    if (!rawGain || !smGain) { free(rawGain); free(smGain); return; }

    for (size_t f = 0; f < nFrames; ++f) {
        size_t s = f * frameLen;
        size_t e = (s + frameLen < n) ? (s + frameLen) : n;
        double sumSq = 0.0;
        for (size_t i = s; i < e; ++i) sumSq += (double)buf[i] * (double)buf[i];
        float rms = (float)sqrt(sumSq / (double)(e - s));
        // keep pauses untouched so noise floor never pumps up
        if (rms < p->levelSilenceThresh) {
            rawGain[f] = 1.0f;
        } else {
            float g = p->levelTargetRms / (rms + 1e-6f);
            if (g > p->levelMaxGain) g = p->levelMaxGain;
            if (g < 0.65f) g = 0.65f;
            rawGain[f] = g;
        }
    }

    // 9-tap gaussian smoothing across frame gains
    const float gw[9] = { 0.028f, 0.066f, 0.124f, 0.180f, 0.204f, 0.180f, 0.124f, 0.066f, 0.028f };
    for (size_t f = 0; f < nFrames; ++f) {
        float acc = 0.0f;
        for (int k = -4; k <= 4; ++k) {
            long idx = (long)f + k;
            if (idx < 0) idx = 0;
            if ((size_t)idx >= nFrames) idx = (long)nFrames - 1;
            acc += gw[k + 4] * rawGain[idx];
        }
        smGain[f] = acc;
    }

    for (size_t i = 0; i < n; ++i) {
        double pos = (double)i / (double)frameLen;
        size_t f0 = (size_t)pos;
        size_t f1 = (f0 + 1 < nFrames) ? (f0 + 1) : f0;
        float frac = (float)(pos - (double)f0);
        float g = smGain[f0] + frac * (smGain[f1] - smGain[f0]);
        buf[i] *= g;
    }

    free(rawGain);
    free(smGain);
}

// deterministic pcg32 organic pink-ish comfort floor so pauses avoid dead -95 db vacuum
static void addComfortFloor(float *buf, size_t n, float floorDb) {
    if (floorDb <= -120.0f) return;
    float amp = powf(10.0f, floorDb / 20.0f);
    uint64_t state = 0x853c49e6748fea9bull;
    uint64_t inc = 0xda3e39cb94b95bdbull;
    float lp = 0.0f;

    for (size_t i = 0; i < n; ++i) {
        uint64_t old = state;
        state = old * 6364136223846793005ull + inc;
        uint32_t xsh = (uint32_t)(((old >> 18u) ^ old) >> 27u);
        uint32_t rot = (uint32_t)(old >> 59u);
        uint32_t rnd = (xsh >> rot) | (xsh << ((-rot) & 31u));
        float white = ((float)(rnd >> 8) * (1.0f / 8388608.0f)) - 1.0f;
        lp = 0.85f * lp + 0.15f * white;
        buf[i] += lp * amp;
    }
}

int runBroadcastMaster(
    const float *inMono,
    size_t sampleCount,
    int sampleRate,
    const voxPreset *preset,
    voxClContext *clCtx,
    int dualMonoStereo,
    int parityMode,
    float *outMono,
    voxMasterReport *report) {
    if (!inMono || !outMono || !preset || sampleCount == 0) return -1;
    memset(report, 0, sizeof(*report));
    double tAll0 = nowMs();

    report->measuredInputLufs = measureIntegratedLufs(inMono, sampleCount, sampleRate, dualMonoStereo);

    // stage 1: opencl (or cpu fallback) 960-pt stft + spectral de-esser + 0-delay istft
    double tStft0 = nowMs();
    double gpuMs = 0.0;
    if (clCtx && voxClRunStftDeessIstft(
            clCtx, inMono, sampleCount,
            preset->deessRatio, preset->deessThreshDb, preset->deessMaxCutDb,
            outMono, &gpuMs) == 0) {
        report->usedOpenCl = 1;
        report->stftMs = nowMs() - tStft0;
    } else {
        float *spec = NULL;
        size_t frames = 0;
        stft960ForwardCpu(inMono, sampleCount, &spec, &frames);
        if (!spec) return -2;
        applySpectralDeesserCpu(spec, frames, preset->deessRatio, preset->deessThreshDb, preset->deessMaxCutDb);
        stft960InverseCpu(spec, frames, sampleCount, outMono);
        free(spec);
        report->usedOpenCl = 0;
        report->stftMs = nowMs() - tStft0;
    }

    // stage 2: continuous double-precision biquad eq + optional stationarity-checked boxiness auto-notch
    biquadState bq;
    if (preset->highPassHz > 10.0f) {
        biquadHighPass(&bq, (double)sampleRate, (double)preset->highPassHz, 0.70710678);
        applyBiquadInPlace(&bq, outMono, sampleCount);
    }
    if (preset->lowPassHz > 1000.0f && preset->lowPassHz < (float)sampleRate * 0.48f) {
        biquadLowPass(&bq, (double)sampleRate, (double)preset->lowPassHz, 0.70710678);
        applyBiquadInPlace(&bq, outMono, sampleCount);
    }
    if (fabsf(preset->warmGainDb) > 0.05f) {
        biquadPeaking(&bq, (double)sampleRate, (double)preset->warmFreqHz, (double)preset->warmQ, (double)preset->warmGainDb);
        applyBiquadInPlace(&bq, outMono, sampleCount);
    }
    if (fabsf(preset->mudGainDb) > 0.05f) {
        biquadPeaking(&bq, (double)sampleRate, (double)preset->mudFreqHz, (double)preset->mudQ, (double)preset->mudGainDb);
        applyBiquadInPlace(&bq, outMono, sampleCount);
    }
    if (fabsf(preset->presenceGainDb) > 0.05f) {
        biquadPeaking(&bq, (double)sampleRate, (double)preset->presenceFreqHz, (double)preset->presenceQ, (double)preset->presenceGainDb);
        applyBiquadInPlace(&bq, outMono, sampleCount);
    }
    if (preset->autoNotch) {
        double nf = 0.0, nCut = 0.0;
        detectBoxinessMode(outMono, sampleCount, sampleRate, &nf, &nCut);
        if (nf > 0.0 && nCut < -0.5) {
            biquadPeaking(&bq, (double)sampleRate, nf, 4.0, nCut);
            applyBiquadInPlace(&bq, outMono, sampleCount);
            report->notchFreqHz = nf;
            report->notchCutDb = nCut;
        }
    }

    // stage 3: smooth soft-knee compressor + thresholded phrase leveler
    applySoftCompressor(outMono, sampleCount, sampleRate, preset);
    applyThresholdedLeveler(outMono, sampleCount, sampleRate, preset);

    if (!parityMode) {
        addComfortFloor(outMono, sampleCount, preset->comfortFloorDb);
    }

    // stage 4: bs.1770-4 loudness alignment + 4x true-peak limiter (2-pass convergence <= 0.1 lu)
    float ceilLin = powf(10.0f, preset->truePeakCeilingDb / 20.0f);
    double totalGainDb = 0.0;
    for (int pass = 0; pass < 2; ++pass) {
        double curLufs = measureIntegratedLufs(outMono, sampleCount, sampleRate, dualMonoStereo);
        double deltaDb = (double)preset->targetLufs - curLufs;
        if (deltaDb > 18.0) deltaDb = 18.0;
        if (deltaDb < -18.0) deltaDb = -18.0;
        if (fabs(deltaDb) < 0.08 && pass > 0) break;

        float lin = powf(10.0f, (float)(deltaDb / 20.0));
        for (size_t i = 0; i < sampleCount; ++i) outMono[i] *= lin;
        applyLookaheadTruePeakLimiter(outMono, sampleCount, sampleRate, ceilLin);
        totalGainDb += deltaDb;
    }

    // final tiny safety trim if 4x intersample peak nudged above ceiling
    double finalTp = measureTruePeakLinear4x(outMono, sampleCount);
    if (finalTp > (double)ceilLin) {
        float trim = (float)((double)ceilLin / finalTp);
        for (size_t i = 0; i < sampleCount; ++i) outMono[i] *= trim;
        finalTp = measureTruePeakLinear4x(outMono, sampleCount);
    }

    report->appliedGainDb = totalGainDb;
    report->outputLufs = measureIntegratedLufs(outMono, sampleCount, sampleRate, dualMonoStereo);
    report->outputTruePeakDb = 20.0 * log10(finalTp + 1e-12);
    report->masterMs = nowMs() - tAll0;
    return 0;
}
