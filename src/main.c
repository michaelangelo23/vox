#include "dfn3.h"
#include "vox.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void printUsage(void) {
    printf(
        "usage:\n"
        "  vox inspect <input.wav>\n"
        "  vox process <input.wav> <output.wav> [options]\n"
        "options:\n"
        "  --preset studioBroadcast|cleanNatural|softAmbient  (default: studioBroadcast)\n"
        "  --model <deepFilterNet3.dfw>                       (enable native neural denoising)\n"
        "  --attenLimDb <db>                                  (override attenuation limit, default: preset)\n"
        "  --pfBeta <val>                                     (override post-filter beta, default: preset)\n"
        "  --denoiseOnly                                      (skip broadcast mastering eq/lufs)\n"
        "  --device auto|opencl|cpu                           (default: auto)\n"
        "  --channel auto|1|2|mix                             (default: auto)\n"
        "  --kernels <dir>                                    (default: kernels)\n"
        "  --mono                                             (write 1-channel wav instead of dual-mono stereo)\n"
        "  --parity                                           (disable comfort floor for deterministic parity)\n"
        "  --verifyCpu                                        (check opencl vs cpu parity)\n");
}

static void printChannelReport(const voxChannelReport *r) {
    printf("channels=%d verdict=%s lrCorr=%.3f selected=%s\n",
           r->channelCount, r->verdict, r->lrCorrelation,
           r->selectedChannel == 0 ? "ch1" : (r->selectedChannel == 1 ? "ch2" : "mix"));
    for (int i = 0; i < r->channelCount && i < 2; ++i) {
        printf("  ch%d: peak=%.2fdB rms=%.2fdB floor=%.1fdB snr=%.1fdB clarity=%.1fdB clipRatio=%.6f flatRuns=%d\n",
               i + 1, r->ch[i].peakDb, r->ch[i].rmsDb, r->ch[i].noiseFloorDb,
               r->ch[i].snrDb, r->ch[i].vocalClarityDb, r->ch[i].clipRatio, r->ch[i].flatClipRuns);
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        printUsage();
        return 1;
    }

    const char *cmd = argv[1];
    if (strcmp(cmd, "inspect") == 0) {
        voxAudio audio;
        if (readWavFile(argv[2], &audio) != 0) {
            fprintf(stderr, "failed to read wav: %s\n", argv[2]);
            return 1;
        }
        voxChannelReport cr;
        analyzeChannelHealth(&audio, &cr);
        printf("file=%s rate=%dHz frames=%zu dur=%.2fs bits=%d\n",
               argv[2], audio.sampleRate, audio.frameCount,
               (double)audio.frameCount / (double)audio.sampleRate, audio.bitsPerSample);
        printChannelReport(&cr);
        freeVoxAudio(&audio);
        return 0;
    }

    if (strcmp(cmd, "process") != 0 || argc < 4) {
        printUsage();
        return 1;
    }

    const char *inPath = argv[2];
    const char *outPath = argv[3];
    const char *presetName = "studioBroadcast";
    const char *modelPath = NULL;
    const char *deviceMode = "auto";
    const char *channelOpt = "auto";
    const char *kernelDir = "kernels";
    float attenOverride = -1.0f;
    float pfBetaOverride = -1.0f;
    int denoiseOnly = 0;
    int dualMonoStereo = 1;
    int parityMode = 0;
    int verifyCpu = 0;

    for (int i = 4; i < argc; ++i) {
        if (strcmp(argv[i], "--preset") == 0 && i + 1 < argc) presetName = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) modelPath = argv[++i];
        else if (strcmp(argv[i], "--attenLimDb") == 0 && i + 1 < argc) attenOverride = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--pfBeta") == 0 && i + 1 < argc) pfBetaOverride = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--denoiseOnly") == 0) denoiseOnly = 1;
        else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) deviceMode = argv[++i];
        else if (strcmp(argv[i], "--channel") == 0 && i + 1 < argc) channelOpt = argv[++i];
        else if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) kernelDir = argv[++i];
        else if (strcmp(argv[i], "--mono") == 0) dualMonoStereo = 0;
        else if (strcmp(argv[i], "--parity") == 0) parityMode = 1;
        else if (strcmp(argv[i], "--verifyCpu") == 0) verifyCpu = 1;
        else {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            return 1;
        }
    }

    voxPreset preset;
    if (loadVoxPreset(presetName, &preset) != 0) {
        fprintf(stderr, "unknown preset: %s\n", presetName);
        return 1;
    }

    voxAudio audio;
    if (readWavFile(inPath, &audio) != 0) {
        fprintf(stderr, "failed to read wav: %s\n", inPath);
        return 1;
    }

    voxChannelReport cr;
    analyzeChannelHealth(&audio, &cr);
    printChannelReport(&cr);

    int pickCh = cr.selectedChannel;
    if (strcmp(channelOpt, "1") == 0) pickCh = 0;
    else if (strcmp(channelOpt, "2") == 0) pickCh = 1;
    else if (strcmp(channelOpt, "mix") == 0) pickCh = -1;

    float *mono = NULL;
    size_t nFrames = 0;
    extractMonoChannel(&audio, pickCh, &mono, &nFrames);
    if (!mono) { freeVoxAudio(&audio); return 1; }

    voxClContext *clCtx = NULL;
    char devName[128] = "cpuOnly";
    if (strcmp(deviceMode, "cpu") != 0) {
        clCtx = voxClInit(kernelDir, devName, sizeof(devName));
        if (!clCtx && strcmp(deviceMode, "opencl") == 0) {
            fprintf(stderr, "opencl device requested but unavailable\n");
            free(mono);
            freeVoxAudio(&audio);
            return 1;
        }
    }

    float *workMono = mono;
    float *denoisedMono = NULL;
    if (modelPath) {
        voxDfnModel *model = voxDfnLoad(modelPath);
        if (!model) {
            fprintf(stderr, "failed to load dfw model: %s\n", modelPath);
            voxClDestroy(clCtx); free(mono); freeVoxAudio(&audio);
            return 1;
        }
        denoisedMono = (float *)malloc(nFrames * sizeof(float));
        voxDfnConfig dcfg = {
            .postFilterBeta = (pfBetaOverride >= 0.0f) ? pfBetaOverride : (strcmp(preset.name, "studioBroadcast") == 0 ? 0.016f : 0.017f),
            .attenLimDb = (attenOverride >= 0.0f) ? attenOverride : (strcmp(preset.name, "studioBroadcast") == 0 ? 52.0f : 100.0f),
            .minDbThresh = -15.0f,
            .maxDbErbThresh = 35.0f,
            .maxDbDfThresh = 35.0f,
            .threads = 4
        };
        voxDfnStats dst;
        if (voxDfnProcessMono(model, clCtx, mono, nFrames, &dcfg, denoisedMono, &dst) != 0) {
            fprintf(stderr, "dfn3 inference failed\n");
            free(denoisedMono); voxDfnFree(model); voxClDestroy(clCtx); free(mono); freeVoxAudio(&audio);
            return 1;
        }
        printf("dfn3: total=%.1fms (%.1fxRT) [stft=%.1f enc=%.1f erb=%.1f df=%.1f syn=%.1f] activeErb=%zu/%zu cl=%d\n",
               dst.totalMs, ((double)nFrames / (double)audio.sampleRate) / (dst.totalMs * 1e-3),
               dst.stftMs, dst.encMs, dst.erbDecMs, dst.dfDecMs, dst.synthMs,
               dst.activeErbFrames, dst.frameCount, dst.usedOpenCl);
        voxDfnFree(model);
        workMono = denoisedMono;
    }

    float *outMono = (float *)malloc(nFrames * sizeof(float));
    if (!outMono) { free(denoisedMono); voxClDestroy(clCtx); free(mono); freeVoxAudio(&audio); return 1; }

    voxMasterReport rep;
    memset(&rep, 0, sizeof(rep));
    if (denoiseOnly) {
        memcpy(outMono, workMono, nFrames * sizeof(float));
    } else {
        int rc = runBroadcastMaster(workMono, nFrames, audio.sampleRate, &preset, clCtx, dualMonoStereo, parityMode, outMono, &rep);
        if (rc != 0) {
            fprintf(stderr, "mastering failed (%d)\n", rc);
            free(outMono); free(denoisedMono); voxClDestroy(clCtx); free(mono); freeVoxAudio(&audio);
            return 1;
        }
        if (verifyCpu && clCtx) {
            float *cpuMono = (float *)malloc(nFrames * sizeof(float));
            voxMasterReport cpuRep;
            if (cpuMono && runBroadcastMaster(workMono, nFrames, audio.sampleRate, &preset, NULL, dualMonoStereo, parityMode, cpuMono, &cpuRep) == 0) {
                double maxDiff = 0.0, sumRef = 0.0, sumErr = 0.0;
                for (size_t i = 0; i < nFrames; ++i) {
                    double d = fabs((double)outMono[i] - (double)cpuMono[i]);
                    if (d > maxDiff) maxDiff = d;
                    sumRef += (double)cpuMono[i] * (double)cpuMono[i];
                    sumErr += d * d;
                }
                double snr = 10.0 * log10((sumRef + 1e-12) / (sumErr + 1e-12));
                printf("verifyCpu: maxAbsDiff=%.6g diffSnr=%.2fdB\n", maxDiff, snr);
            }
            free(cpuMono);
        }
    }

    voxAudio outWav;
    outWav.frameCount = nFrames;
    outWav.sampleRate = audio.sampleRate;
    outWav.channels = dualMonoStereo ? 2 : 1;
    outWav.bitsPerSample = 16;
    if (dualMonoStereo) {
        outWav.samples = (float *)malloc(nFrames * 2 * sizeof(float));
        for (size_t i = 0; i < nFrames; ++i) {
            outWav.samples[i * 2 + 0] = outMono[i];
            outWav.samples[i * 2 + 1] = outMono[i];
        }
    } else {
        outWav.samples = outMono;
    }

    if (writeWavFile(outPath, &outWav, 16) != 0) {
        fprintf(stderr, "failed to write wav: %s\n", outPath);
        if (dualMonoStereo) free(outWav.samples);
        free(outMono); free(denoisedMono); voxClDestroy(clCtx); free(mono); freeVoxAudio(&audio);
        return 1;
    }

    if (!denoiseOnly) {
        printf("preset=%s backend=%s device=\"%s\"\n",
               preset.name, rep.usedOpenCl ? "opencl" : "cpu", rep.usedOpenCl ? devName : "cpu");
        printf("inLufs=%.2f outLufs=%.2f outTruePeak=%.2fdBTP appliedGain=%+.2fdB",
               rep.measuredInputLufs, rep.outputLufs, rep.outputTruePeakDb, rep.appliedGainDb);
        if (rep.notchFreqHz > 0.0) {
            printf(" autoNotch=%.0fHz(%.1fdB)", rep.notchFreqHz, rep.notchCutDb);
        }
        printf("\n");
        printf("timing: stftDeess=%.2fms totalMaster=%.2fms\n", rep.stftMs, rep.masterMs);
    }

    if (dualMonoStereo) free(outWav.samples);
    free(outMono);
    free(denoisedMono);
    voxClDestroy(clCtx);
    free(mono);
    freeVoxAudio(&audio);
    return 0;
}
