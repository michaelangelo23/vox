#include "vox.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define testPi 3.14159265358979323846

static int testStftRoundtripAndParity(void) {
    const size_t n = 48000; // 1 second
    float *in = (float *)malloc(n * sizeof(float));
    float *outCpu = (float *)malloc(n * sizeof(float));
    float *outGpu = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        double t = (double)i / 48000.0;
        in[i] = (float)(0.4 * sin(2.0 * testPi * 440.0 * t) +
                        0.25 * sin(2.0 * testPi * 6200.0 * t) +
                        (i == 12345 ? 0.3 : 0.0));
    }

    // g0: cpu stft/istft round-trip error < 1e-5, lag 0
    float *spec = NULL;
    size_t frames = 0;
    stft960ForwardCpu(in, n, &spec, &frames);
    stft960InverseCpu(spec, frames, n, outCpu);

    double maxErrCpu = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double e = fabs((double)outCpu[i] - (double)in[i]);
        if (e > maxErrCpu) maxErrCpu = e;
    }
    printf("G0_cpuStftRoundtrip: frames=%zu maxErr=%.6g\n", frames, maxErrCpu);
    if (maxErrCpu > 1e-5) {
        fprintf(stderr, "FAIL G0 cpu roundtrip\n");
        return 1;
    }

    // g4: opencl gpu vs cpu round-trip + de-esser parity
    char dev[128] = {0};
    voxClContext *cl = voxClInit("kernels", dev, sizeof(dev));
    if (!cl) {
        printf("G4_openclParity: SKIPPED (no opencl device)\n");
    } else {
        double gpuMs = 0.0;
        if (voxClRunStftDeessIstft(cl, in, n, 1.0f, 0.0f, 0.0f, outGpu, &gpuMs) != 0) {
            fprintf(stderr, "FAIL G4 opencl run\n");
            return 1;
        }
        double maxErrGpu = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double e = fabs((double)outGpu[i] - (double)in[i]);
            if (e > maxErrGpu) maxErrGpu = e;
        }
        printf("G4_gpuStftRoundtrip (%s): gpuMs=%.2fms maxErr=%.6g\n", dev, gpuMs, maxErrGpu);
        if (maxErrGpu > 1e-4) {
            fprintf(stderr, "FAIL G4 gpu roundtrip\n");
            return 1;
        }

        // compare with spectral de-esser active
        applySpectralDeesserCpu(spec, frames, 3.0f, -12.0f, 6.0f);
        stft960InverseCpu(spec, frames, n, outCpu);
        if (voxClRunStftDeessIstft(cl, in, n, 3.0f, -12.0f, 6.0f, outGpu, &gpuMs) != 0) {
            fprintf(stderr, "FAIL G4 opencl deess\n");
            return 1;
        }
        double maxDeessDiff = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double e = fabs((double)outGpu[i] - (double)outCpu[i]);
            if (e > maxDeessDiff) maxDeessDiff = e;
        }
        printf("G4_gpuCpuDeessParity: gpuMs=%.2fms maxDiff=%.6g\n", gpuMs, maxDeessDiff);
        if (maxDeessDiff > 2e-4) {
            fprintf(stderr, "FAIL G4 gpu/cpu deess parity\n");
            return 1;
        }
        voxClDestroy(cl);
    }

    free(spec);
    free(in);
    free(outCpu);
    free(outGpu);
    return 0;
}

static int testLoudnessAndTruePeak(void) {
    // ebu tech 3341: 1 khz sine at -20 dbfs rms -> mono ~-20.0 lufs, dual-mono stereo ~-17.0 lufs
    const size_t n = 48000 * 3;
    float *sine = (float *)malloc(n * sizeof(float));
    double amp = pow(10.0, -20.0 / 20.0) * sqrt(2.0);
    for (size_t i = 0; i < n; ++i) {
        sine[i] = (float)(amp * sin(2.0 * testPi * 1000.0 * (double)i / 48000.0));
    }
    double lufsMono = measureIntegratedLufs(sine, n, 48000, 0);
    double lufsStereo = measureIntegratedLufs(sine, n, 48000, 1);
    printf("BS1770_1kHz_-20dBFS: mono=%.2fLUFS stereo=%.2fLUFS\n", lufsMono, lufsStereo);
    if (fabs(lufsMono - (-20.0)) > 0.15 || fabs(lufsStereo - (-17.0)) > 0.15) {
        fprintf(stderr, "FAIL BS1770 loudness check\n");
        free(sine);
        return 1;
    }

    // inter-sample true peak test: fs/4 sine sampled at 45 deg -> sample peak 0.7071, true peak ~1.0 (+3.01 db)
    for (size_t i = 0; i < 4096; ++i) {
        sine[i] = (float)sin(0.5 * testPi * (double)i + 0.25 * testPi);
    }
    double tp = measureTruePeakLinear4x(sine, 4096);
    printf("TruePeak4x_fs4: samplePeak=0.7071 measuredTruePeak=%.4f (expected ~1.000)\n", tp);
    if (fabs(tp - 1.0) > 0.02) {
        fprintf(stderr, "FAIL true peak 4x check\n");
        free(sine);
        return 1;
    }
    free(sine);
    return 0;
}

static int testChannelHealth(void) {
    const size_t n = 48000 * 2;
    voxAudio a;
    a.frameCount = n;
    a.sampleRate = 48000;
    a.channels = 2;
    a.bitsPerSample = 16;
    a.samples = (float *)malloc(n * 2 * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        double t = (double)i / 48000.0;
        float voice = (float)(0.25 * sin(2.0 * testPi * 220.0 * t) + 0.15 * sin(2.0 * testPi * 1200.0 * t));
        a.samples[i * 2 + 0] = voice;          // healthy loud primary ch1
        a.samples[i * 2 + 1] = voice * 0.35f;  // quieter secondary ch2 (-9 db)
    }
    voxChannelReport r;
    analyzeChannelHealth(&a, &r);
    printf("ChannelHealth_synth: verdict=%s selected=ch%d\n", r.verdict, r.selectedChannel + 1);
    free(a.samples);
    if (r.selectedChannel != 0) {
        fprintf(stderr, "FAIL channel health selection\n");
        return 1;
    }
    return 0;
}

int main(void) {
    if (testStftRoundtripAndParity() != 0) return 1;
    if (testLoudnessAndTruePeak() != 0) return 1;
    if (testChannelHealth() != 0) return 1;
    printf("ALL_PHASE1_TESTS_PASSED\n");
    return 0;
}
