#include "vox.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

// compares vox dfn3 output wav against official rust deepFilter output wav (lag + diffSnr)
int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: testDfn3Parity <officialRef.wav> <voxOut.wav>\n");
        return 1;
    }

    voxAudio ref, ours;
    if (readWavFile(argv[1], &ref) != 0 || readWavFile(argv[2], &ours) != 0) {
        fprintf(stderr, "failed to read wav files\n");
        return 1;
    }

    size_t n = ref.frameCount < ours.frameCount ? ref.frameCount : ours.frameCount;
    // trim last 1440 samples if tail padding differs slightly
    size_t evalN = (n > 2000) ? (n - 1440) : n;

    // search lag in [-960, +960] over a 10-second slice
    size_t start = evalN > 48000 ? 24000 : 1000;
    size_t win = evalN > start + 240000 ? 240000 : (evalN > start + 2000 ? evalN - start - 1000 : 1000);
    int bestLag = 0;
    double bestCorr = -1e30;
    for (int lag = -960; lag <= 960; lag += 4) {
        double s = 0.0;
        for (size_t i = 0; i < win; i += 4) {
            long j = (long)(start + i) + lag;
            if (j < 0 || (size_t)j >= evalN) continue;
            s += (double)ref.samples[(start + i) * ref.channels] * (double)ours.samples[(size_t)j * ours.channels];
        }
        if (s > bestCorr) { bestCorr = s; bestLag = lag; }
    }
    int fineLag = bestLag;
    bestCorr = -1e30;
    for (int lag = bestLag - 6; lag <= bestLag + 6; ++lag) {
        double s = 0.0;
        for (size_t i = 0; i < win; ++i) {
            long j = (long)(start + i) + lag;
            if (j < 0 || (size_t)j >= evalN) continue;
            s += (double)ref.samples[(start + i) * ref.channels] * (double)ours.samples[(size_t)j * ours.channels];
        }
        if (s > bestCorr) { bestCorr = s; fineLag = lag; }
    }

    double sumRef = 0.0, sumErr0 = 0.0, sumErrLag = 0.0, maxDiff0 = 0.0;
    for (size_t i = 960; i < evalN - 960; ++i) {
        double r = (double)ref.samples[i * ref.channels];
        double o0 = (double)ours.samples[i * ours.channels];
        double ol = (double)ours.samples[(size_t)((long)i + fineLag) * ours.channels];
        sumRef += r * r;
        double d0 = fabs(o0 - r);
        double dl = fabs(ol - r);
        if (d0 > maxDiff0) maxDiff0 = d0;
        sumErr0 += d0 * d0;
        sumErrLag += dl * dl;
    }

    double snr0 = 10.0 * log10((sumRef + 1e-12) / (sumErr0 + 1e-12));
    double snrLag = 10.0 * log10((sumRef + 1e-12) / (sumErrLag + 1e-12));
    printf("G3_dfn3Parity: evalSamples=%zu bestLag=%d samples (%.2fms) diffSnrAt0=%.2fdB diffSnrAtBestLag=%.2fdB maxAbsDiff0=%.5f\n",
           evalN, fineLag, (double)fineLag / 48.0, snr0, snrLag, maxDiff0);

    freeVoxAudio(&ref);
    freeVoxAudio(&ours);
    return (fineLag == 0 && snr0 >= 30.0) ? 0 : 1;
}
