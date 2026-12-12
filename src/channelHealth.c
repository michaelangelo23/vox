#include "vox.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmpFloatAsc(const void *a, const void *b) {
    float fa = *(const float *)a;
    float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

static void measureSingleChannel(const float *data, size_t frames, int stride, int sampleRate, voxChannelMetrics *m) {
    memset(m, 0, sizeof(*m));
    if (frames == 0) return;

    float peak = 0.0f;
    double sumSq = 0.0;
    for (size_t i = 0; i < frames; ++i) {
        float x = data[i * (size_t)stride];
        float ax = fabsf(x);
        if (ax > peak) peak = ax;
        sumSq += (double)x * (double)x;
    }

    // catch clipped runs even if the file was gain-trimmed after clipping
    float clipThresh = peak * 0.9995f;
    if (clipThresh < 0.995f) clipThresh = 0.995f;
    size_t clippedSamples = 0;
    int runLen = 0;
    int flatRuns = 0;
    int prevSign = 0;
    for (size_t i = 0; i < frames; ++i) {
        float x = data[i * (size_t)stride];
        int sign = (x >= 0.0f) ? 1 : -1;
        if (fabsf(x) >= clipThresh) {
            clippedSamples++;
            if (sign == prevSign) {
                runLen++;
            } else {
                runLen = 1;
            }
            if (runLen == 3) {
                flatRuns++;
            }
        } else {
            runLen = 0;
        }
        prevSign = sign;
    }

    // 20 ms frame energies for p10 noise floor and p95 speech peak
    size_t hop = (size_t)(sampleRate > 0 ? sampleRate / 50 : 960);
    if (hop < 64) hop = 64;
    size_t nBlocks = frames / hop;
    float p10Db = -90.0f;
    float p95Db = -90.0f;
    if (nBlocks >= 4) {
        float *blockDb = (float *)malloc(nBlocks * sizeof(float));
        if (blockDb) {
            for (size_t b = 0; b < nBlocks; ++b) {
                double e = 0.0;
                size_t base = b * hop;
                for (size_t k = 0; k < hop; ++k) {
                    float v = data[(base + k) * (size_t)stride];
                    e += (double)v * (double)v;
                }
                double rms = sqrt(e / (double)hop);
                blockDb[b] = (float)(20.0 * log10(rms + 1e-9));
            }
            qsort(blockDb, nBlocks, sizeof(float), cmpFloatAsc);
            p10Db = blockDb[(size_t)(nBlocks * 0.10)];
            p95Db = blockDb[(size_t)(nBlocks * 0.95)];
            free(blockDb);
        }
    }

    // lightweight speech-band energy ratio via simple 1-pole split (~300 hz and ~3.8 khz)
    double lpLow = 0.0, lpMid = 0.0;
    double aLow = exp(-2.0 * 3.14159265358979323846 * 300.0 / (double)sampleRate);
    double aMid = exp(-2.0 * 3.14159265358979323846 * 3800.0 / (double)sampleRate);
    double eSpeech = 1e-12, eOutside = 1e-12;
    for (size_t i = 0; i < frames; ++i) {
        double x = (double)data[i * (size_t)stride];
        lpLow = (1.0 - aLow) * x + aLow * lpLow;
        lpMid = (1.0 - aMid) * x + aMid * lpMid;
        double speech = lpMid - lpLow;
        double outside = x - speech;
        eSpeech += speech * speech;
        eOutside += outside * outside;
    }

    double rms = sqrt(sumSq / (double)frames);
    m->peakDb = (float)(20.0 * log10((double)peak + 1e-9));
    m->rmsDb = (float)(20.0 * log10(rms + 1e-9));
    m->noiseFloorDb = p10Db;
    m->snrDb = p95Db - p10Db;
    m->clipRatio = (float)((double)clippedSamples / (double)frames);
    m->flatClipRuns = flatRuns;
    m->vocalClarityDb = (float)(10.0 * log10(eSpeech / eOutside));
}

void analyzeChannelHealth(const voxAudio *audio, voxChannelReport *report) {
    memset(report, 0, sizeof(*report));
    if (!audio || !audio->samples || audio->frameCount == 0) {
        snprintf(report->verdict, sizeof(report->verdict), "emptyInput");
        return;
    }

    report->channelCount = audio->channels;
    measureSingleChannel(audio->samples, audio->frameCount, audio->channels, audio->sampleRate, &report->ch[0]);

    if (audio->channels == 1) {
        report->selectedChannel = 0;
        report->lrCorrelation = 1.0f;
        snprintf(report->verdict, sizeof(report->verdict), "monoPrimary");
        return;
    }

    measureSingleChannel(audio->samples + 1, audio->frameCount, audio->channels, audio->sampleRate, &report->ch[1]);

    // compute l/r correlation
    double s0 = 0.0, s1 = 0.0, s01 = 0.0;
    for (size_t i = 0; i < audio->frameCount; ++i) {
        double x0 = audio->samples[i * (size_t)audio->channels + 0];
        double x1 = audio->samples[i * (size_t)audio->channels + 1];
        s0 += x0 * x0;
        s1 += x1 * x1;
        s01 += x0 * x1;
    }
    double denom = sqrt(s0 * s1) + 1e-12;
    report->lrCorrelation = (float)(s01 / denom);

    // compare ch1 vs ch2 to avoid mixing a hollow secondary phone mic into a primary voice mic
    float rmsDiff = report->ch[0].rmsDb - report->ch[1].rmsDb;
    if (report->lrCorrelation < -0.5f) {
        report->selectedChannel = (rmsDiff >= 0.0f) ? 0 : 1;
        snprintf(report->verdict, sizeof(report->verdict), "phaseInvertedPickStronger");
    } else if (report->ch[0].clipRatio > 0.02f && report->ch[1].clipRatio < 0.002f) {
        report->selectedChannel = 1;
        snprintf(report->verdict, sizeof(report->verdict), "ch1HeavilyClippedUseCh2");
    } else if (report->ch[1].clipRatio > 0.02f && report->ch[0].clipRatio < 0.002f) {
        report->selectedChannel = 0;
        snprintf(report->verdict, sizeof(report->verdict), "ch2HeavilyClippedUseCh1");
    } else if (rmsDiff >= 2.5f) {
        report->selectedChannel = 0;
        snprintf(report->verdict, sizeof(report->verdict), "ch1PrimaryVoiceCh2Ambient");
    } else if (rmsDiff <= -2.5f) {
        report->selectedChannel = 1;
        snprintf(report->verdict, sizeof(report->verdict), "ch2PrimaryVoiceCh1Ambient");
    } else if (report->lrCorrelation > 0.96f) {
        report->selectedChannel = 0;
        snprintf(report->verdict, sizeof(report->verdict), "dualMonoIdentical");
    } else {
        report->selectedChannel = -1;
        snprintf(report->verdict, sizeof(report->verdict), "balancedStereoMix");
    }
}

void extractMonoChannel(const voxAudio *in, int channelMode, float **outMono, size_t *outFrames) {
    *outFrames = in->frameCount;
    float *mono = (float *)malloc(in->frameCount * sizeof(float));
    *outMono = mono;
    if (!mono) return;

    int ch = in->channels;
    if (ch == 1 || channelMode == 0) {
        for (size_t i = 0; i < in->frameCount; ++i) {
            mono[i] = in->samples[i * (size_t)ch];
        }
    } else if (channelMode == 1 && ch >= 2) {
        for (size_t i = 0; i < in->frameCount; ++i) {
            mono[i] = in->samples[i * (size_t)ch + 1];
        }
    } else {
        for (size_t i = 0; i < in->frameCount; ++i) {
            mono[i] = 0.5f * (in->samples[i * (size_t)ch] + in->samples[i * (size_t)ch + 1]);
        }
    }
}
