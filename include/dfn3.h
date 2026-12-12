#ifndef voxDfn3HeaderGuard
#define voxDfn3HeaderGuard

#include "vox.h"

typedef struct voxDfnModel voxDfnModel;

typedef struct {
    float postFilterBeta; // 0 disables post-filter (studioBroadcast uses 0.016)
    float attenLimDb;     // >= 100 disables attenuation limit (studioBroadcast uses 52)
    float minDbThresh;    // default -15.0
    float maxDbErbThresh; // default 35.0
    float maxDbDfThresh;  // default 35.0
    int threads;          // 0 = auto (4 on i3-10110u)
} voxDfnConfig;

typedef struct {
    double stftMs;
    double encMs;
    double erbDecMs;
    double dfDecMs;
    double synthMs;
    double totalMs;
    size_t frameCount;
    size_t activeErbFrames;
    size_t activeDfFrames;
    int usedOpenCl;
} voxDfnStats;

voxDfnModel *voxDfnLoad(const char *dfwPath);
void voxDfnFree(voxDfnModel *model);

// runs full exact deepfilternet3 denoising on 48 khz mono float32 pcm (0-sample lag)
int voxDfnProcessMono(
    const voxDfnModel *model,
    voxClContext *clCtx,
    const float *inMono,
    size_t sampleCount,
    const voxDfnConfig *cfg,
    float *outMono,
    voxDfnStats *stats);

// optional opencl accelerators exposed by clRuntime.c
int voxClBatchGemmNt(
    voxClContext *ctx,
    const float *a, // [m, k]
    const float *b, // [n, k]
    const float *bias, // [n] or NULL
    float *c,       // [m, n]
    int m,
    int n,
    int k);

int voxClStft960Forward(
    voxClContext *ctx,
    const float *inMono,
    size_t sampleCount,
    float **outSpec,
    size_t *outFrames);

int voxClStft960Inverse(
    voxClContext *ctx,
    const float *inSpec,
    size_t frameCount,
    size_t targetSamples,
    float *outMono);

#endif
