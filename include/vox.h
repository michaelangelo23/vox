#ifndef voxHeaderGuard
#define voxHeaderGuard

#include <stddef.h>
#include <stdint.h>

typedef struct {
    float *samples; // interleaved float32 in [-1, 1]
    size_t frameCount;
    int sampleRate;
    int channels;
    int bitsPerSample;
} voxAudio;

typedef struct {
    float peakDb;
    float rmsDb;
    float noiseFloorDb;
    float snrDb;
    float clipRatio;
    float vocalClarityDb;
    int flatClipRuns;
} voxChannelMetrics;

typedef struct {
    voxChannelMetrics ch[2];
    int channelCount;
    float lrCorrelation;
    int selectedChannel; // 0 = ch1, 1 = ch2, -1 = stereo mix
    char verdict[64];
} voxChannelReport;

typedef struct {
    char name[32];
    float preTrimDb;
    float preHighPassHz;
    float highPassHz;
    float lowPassHz;
    float warmFreqHz;
    float warmQ;
    float warmGainDb;
    float mudFreqHz;
    float mudQ;
    float mudGainDb;
    float presenceFreqHz;
    float presenceQ;
    float presenceGainDb;
    float deessRatio;
    float deessThreshDb;
    float deessMaxCutDb;
    float compThreshDb;
    float compRatio;
    float compAttackMs;
    float compReleaseMs;
    float compKneeDb;
    float compMakeupDb;
    float levelFrameMs;
    float levelMaxGain;
    float levelTargetRms;
    float levelSilenceThresh;
    float targetLufs;
    float truePeakCeilingDb;
    float comfortFloorDb; // <= -120 disables comfort floor
    int autoNotch;
} voxPreset;

typedef struct {
    double measuredInputLufs;
    double outputLufs;
    double outputTruePeakDb;
    double appliedGainDb;
    double notchFreqHz;
    double notchCutDb;
    double stftMs;
    double masterMs;
    int usedOpenCl;
    char openClDevice[128];
} voxMasterReport;

// wav io
int readWavFile(const char *path, voxAudio *out);
int writeWavFile(const char *path, const voxAudio *audio, int bitsPerSample);
void freeVoxAudio(voxAudio *audio);

// presets
int loadVoxPreset(const char *name, voxPreset *out);

// channel health
void analyzeChannelHealth(const voxAudio *audio, voxChannelReport *report);
void extractMonoChannel(const voxAudio *in, int channelMode, float **outMono, size_t *outFrames);

// stft 960 (480 hop, vorbis window, exact 0-sample lag)
void stft960ForwardCpu(const float *mono, size_t sampleCount, float **outSpec, size_t *outFrames);
void stft960InverseCpu(const float *spec, size_t frameCount, size_t targetSamples, float *outMono);
void applySpectralDeesserCpu(float *spec, size_t frameCount, float ratio, float threshDb, float maxCutDb);

// opencl 3.0 runtime (dlopen libOpenCL.so.1, buffer-only, predictive sleep wait)
typedef struct voxClContext voxClContext;
voxClContext *voxClInit(const char *kernelDir, char *deviceNameOut, size_t nameCap);
void voxClDestroy(voxClContext *ctx);
int voxClRunStftDeessIstft(
    voxClContext *ctx,
    const float *inMono,
    size_t sampleCount,
    float deessRatio,
    float deessThreshDb,
    float deessMaxCutDb,
    float *outMono,
    double *gpuMsOut);

// broadcast mastering (eq, auto-notch, dynamics, bs.1770-4 lufs, 4x true-peak limiter)
double measureIntegratedLufs(const float *mono, size_t sampleCount, int sampleRate, int dualMonoStereo);
double measureTruePeakLinear4x(const float *mono, size_t sampleCount);
int runBroadcastMaster(
    const float *inMono,
    size_t sampleCount,
    int sampleRate,
    const voxPreset *preset,
    voxClContext *clCtx,
    int dualMonoStereo,
    int parityMode,
    float *outMono,
    voxMasterReport *report);

#endif
