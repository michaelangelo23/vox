#define _POSIX_C_SOURCE 200809L
#include "vox.h"

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#else
#include <dlfcn.h>
#include <sys/stat.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// minimal opencl 3.0 abi declarations for dlopen without hard link dependency
typedef int32_t clInt;
typedef uint32_t clUint;
typedef uint64_t clUlong;
typedef intptr_t clContextProps;
typedef uint64_t clQueueProps;
typedef uint64_t clMemFlags;
typedef uint64_t clMapFlags;
typedef void *clPlatformId;
typedef void *clDeviceId;
typedef void *clContext;
typedef void *clCommandQueue;
typedef void *clProgram;
typedef void *clKernel;
typedef void *clMem;
typedef void *clEvent;

#define clSuccess 0
#define clDeviceTypeGpu (1ull << 2)
#define clDeviceName 0x102b
#define clDeviceVendorId 0x1001
#define clDriverVersion 0x102d
#define clContextPlatform 0x1084
#define clQueueProperties 0x1093
#define clQueueProfilingEnable (1ull << 1)
#define clMemReadWrite (1ull << 0)
#define clMemReadOnly (1ull << 2)
#define clMemWriteOnly (1ull << 1)
#define clMemAllocHostPtr (1ull << 4)
#define clMapRead (1ull << 0)
#define clMapWriteInvalidate (1ull << 2)
#define clProgramBuildLog 0x1183
#define clProgramBinarySizes 0x1165
#define clProgramBinaries 0x1166
#define clEventCommandExecStatus 0x11d3
#define clComplete 0
#define clProfilingStart 0x1282
#define clProfilingEnd 0x1283

typedef clInt (*fnGetPlatformIDs)(clUint, clPlatformId *, clUint *);
typedef clInt (*fnGetDeviceIDs)(clPlatformId, uint64_t, clUint, clDeviceId *, clUint *);
typedef clInt (*fnGetDeviceInfo)(clDeviceId, clUint, size_t, void *, size_t *);
typedef clContext (*fnCreateContext)(const clContextProps *, clUint, const clDeviceId *, void *, void *, clInt *);
typedef clCommandQueue (*fnCreateQueue)(clContext, clDeviceId, const clQueueProps *, clInt *);
typedef clProgram (*fnCreateProgramWithSource)(clContext, clUint, const char **, const size_t *, clInt *);
typedef clProgram (*fnCreateProgramWithBinary)(clContext, clUint, const clDeviceId *, const size_t *, const unsigned char **, clInt *, clInt *);
typedef clInt (*fnBuildProgram)(clProgram, clUint, const clDeviceId *, const char *, void *, void *);
typedef clInt (*fnGetProgramBuildInfo)(clProgram, clDeviceId, clUint, size_t, void *, size_t *);
typedef clInt (*fnGetProgramInfo)(clProgram, clUint, size_t, void *, size_t *);
typedef clKernel (*fnCreateKernel)(clProgram, const char *, clInt *);
typedef clMem (*fnCreateBuffer)(clContext, clMemFlags, size_t, void *, clInt *);
typedef void *(*fnEnqueueMapBuffer)(clCommandQueue, clMem, clUint, clMapFlags, size_t, size_t, clUint, const clEvent *, clEvent *, clInt *);
typedef clInt (*fnEnqueueUnmapMemObject)(clCommandQueue, clMem, void *, clUint, const clEvent *, clEvent *);
typedef clInt (*fnSetKernelArg)(clKernel, clUint, size_t, const void *);
typedef clInt (*fnEnqueueNDRangeKernel)(clCommandQueue, clKernel, clUint, const size_t *, const size_t *, const size_t *, clUint, const clEvent *, clEvent *);
typedef clInt (*fnFlush)(clCommandQueue);
typedef clInt (*fnGetEventInfo)(clEvent, clUint, size_t, void *, size_t *);
typedef clInt (*fnGetEventProfilingInfo)(clEvent, clUint, size_t, void *, size_t *);
typedef clInt (*fnReleaseEvent)(clEvent);
typedef clInt (*fnReleaseMemObject)(clMem);
typedef clInt (*fnReleaseKernel)(clKernel);
typedef clInt (*fnReleaseProgram)(clProgram);
typedef clInt (*fnReleaseCommandQueue)(clCommandQueue);
typedef clInt (*fnReleaseContext)(clContext);

struct voxClContext {
    void *soHandle;
    clPlatformId platform;
    clDeviceId device;
    clContext context;
    clCommandQueue queue;
    clProgram program;
    clKernel kFwd;
    clKernel kInv;
    clKernel kOla;
    clProgram gemmProgram;
    clKernel kGemmNt;
    clMem scratchA, scratchB, scratchBias, scratchC;
    size_t capA, capB, capBias, capC;
    double emaFwdUs;
    double emaInvUs;
    double emaGemmUs;
    char deviceName[128];

    fnGetPlatformIDs getPlatformIDs;
    fnGetDeviceIDs getDeviceIDs;
    fnGetDeviceInfo getDeviceInfo;
    fnCreateContext createContext;
    fnCreateQueue createQueue;
    fnCreateProgramWithSource createProgramWithSource;
    fnCreateProgramWithBinary createProgramWithBinary;
    fnBuildProgram buildProgram;
    fnGetProgramBuildInfo getProgramBuildInfo;
    fnGetProgramInfo getProgramInfo;
    fnCreateKernel createKernel;
    fnCreateBuffer createBuffer;
    fnEnqueueMapBuffer enqueueMapBuffer;
    fnEnqueueUnmapMemObject enqueueUnmapMemObject;
    fnSetKernelArg setKernelArg;
    fnEnqueueNDRangeKernel enqueueNDRangeKernel;
    fnFlush flush;
    fnGetEventInfo getEventInfo;
    fnGetEventProfilingInfo getEventProfilingInfo;
    fnReleaseEvent releaseEvent;
    fnReleaseMemObject releaseMemObject;
    fnReleaseKernel releaseKernel;
    fnReleaseProgram releaseProgram;
    fnReleaseCommandQueue releaseCommandQueue;
    fnReleaseContext releaseContext;
};

static void sleepMicros(double us) {
    if (us <= 1.0) return;
#ifdef _WIN32
    // windows Sleep(1) quantizes to ~15.6 ms without timeBeginPeriod; yield cleanly instead
    if (us >= 16000.0) Sleep((DWORD)(us / 1000.0));
    else SwitchToThread();
#else
    struct timespec ts;
    long ns = (long)(us * 1000.0);
    ts.tv_sec = ns / 1000000000L;
    ts.tv_nsec = ns % 1000000000L;
    nanosleep(&ts, NULL);
#endif
}

// predictive sleep-poll avoids intel neo 23.43's 7.16w cpu busy-wait inside clWaitForEvents
static clInt waitEventSleepy(voxClContext *ctx, clEvent ev, double predictedUs) {
    ctx->flush(ctx->queue);
    if (predictedUs > 300.0) {
        sleepMicros(predictedUs * 0.80);
    }
    for (;;) {
        clInt status = 3;
        clInt err = ctx->getEventInfo(ev, clEventCommandExecStatus, sizeof(status), &status, NULL);
        if (err != clSuccess) return err;
        if (status == clComplete) return clSuccess;
        if (status < 0) return status;
        sleepMicros(150.0);
    }
}

static uint64_t fnv1a64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static char *readTextFile(const char *path, size_t *outLen) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    *outLen = got;
    return buf;
}

static void makeCachePath(const char *devName, const char *drvVer, uint64_t srcHash, char *outPath, size_t cap) {
#ifdef _WIN32
    const char *base = getenv("LOCALAPPDATA");
    if (!base) base = ".";
    char dirPath[256];
    snprintf(dirPath, sizeof(dirPath), "%s\\voxCache", base);
    _mkdir(dirPath);
    uint64_t key = fnv1a64(devName, strlen(devName)) ^ fnv1a64(drvVer, strlen(drvVer)) ^ srcHash;
    snprintf(outPath, cap, "%s\\stft960_%016llx.bin", dirPath, (unsigned long long)key);
#else
    const char *home = getenv("HOME");
    if (!home) home = "/tmp";
    char dirPath[256];
    snprintf(dirPath, sizeof(dirPath), "%s/.cache", home);
    mkdir(dirPath, 0755);
    snprintf(dirPath, sizeof(dirPath), "%s/.cache/vox", home);
    mkdir(dirPath, 0755);

    uint64_t key = fnv1a64(devName, strlen(devName)) ^ fnv1a64(drvVer, strlen(drvVer)) ^ srcHash;
    snprintf(outPath, cap, "%s/stft960_%016llx.bin", dirPath, (unsigned long long)key);
#endif
}

#ifdef _WIN32
#define loadSym(field, symName) do { \
    *(void **)(&ctx->field) = (void *)GetProcAddress((HMODULE)ctx->soHandle, symName); \
    if (!ctx->field) { voxClDestroy(ctx); return NULL; } \
} while (0)
#else
#define loadSym(field, symName) do { \
    *(void **)(&ctx->field) = dlsym(ctx->soHandle, symName); \
    if (!ctx->field) { voxClDestroy(ctx); return NULL; } \
} while (0)
#endif

voxClContext *voxClInit(const char *kernelDir, char *deviceNameOut, size_t nameCap) {
    voxClContext *ctx = (voxClContext *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;

#ifdef _WIN32
    ctx->soHandle = (void *)LoadLibraryA("OpenCL.dll");
    if (!ctx->soHandle) { free(ctx); return NULL; }
#else
    ctx->soHandle = dlopen("libOpenCL.so.1", RTLD_LAZY);
    if (!ctx->soHandle) ctx->soHandle = dlopen("libOpenCL.so", RTLD_LAZY);
    if (!ctx->soHandle) { free(ctx); return NULL; }
#endif

    loadSym(getPlatformIDs, "clGetPlatformIDs");
    loadSym(getDeviceIDs, "clGetDeviceIDs");
    loadSym(getDeviceInfo, "clGetDeviceInfo");
    loadSym(createContext, "clCreateContext");
    loadSym(createQueue, "clCreateCommandQueueWithProperties");
    loadSym(createProgramWithSource, "clCreateProgramWithSource");
    loadSym(createProgramWithBinary, "clCreateProgramWithBinary");
    loadSym(buildProgram, "clBuildProgram");
    loadSym(getProgramBuildInfo, "clGetProgramBuildInfo");
    loadSym(getProgramInfo, "clGetProgramInfo");
    loadSym(createKernel, "clCreateKernel");
    loadSym(createBuffer, "clCreateBuffer");
    loadSym(enqueueMapBuffer, "clEnqueueMapBuffer");
    loadSym(enqueueUnmapMemObject, "clEnqueueUnmapMemObject");
    loadSym(setKernelArg, "clSetKernelArg");
    loadSym(enqueueNDRangeKernel, "clEnqueueNDRangeKernel");
    loadSym(flush, "clFlush");
    loadSym(getEventInfo, "clGetEventInfo");
    loadSym(getEventProfilingInfo, "clGetEventProfilingInfo");
    loadSym(releaseEvent, "clReleaseEvent");
    loadSym(releaseMemObject, "clReleaseMemObject");
    loadSym(releaseKernel, "clReleaseKernel");
    loadSym(releaseProgram, "clReleaseProgram");
    loadSym(releaseCommandQueue, "clReleaseCommandQueue");
    loadSym(releaseContext, "clReleaseContext");

    clUint nPlat = 0;
    if (ctx->getPlatformIDs(0, NULL, &nPlat) != clSuccess || nPlat == 0) {
        voxClDestroy(ctx);
        return NULL;
    }
    clPlatformId plats[8];
    if (nPlat > 8) nPlat = 8;
    ctx->getPlatformIDs(nPlat, plats, NULL);

    // optional env VOX_CL_VENDOR=nvidia|intel lets callers pick a specific gpu on multi-gpu hosts
    const char *prefVendor = getenv("VOX_CL_VENDOR");
    uint32_t wantVid = 0x8086u; // default intel igpu
    if (prefVendor && strcmp(prefVendor, "nvidia") == 0) wantVid = 0x10deu;
    else if (prefVendor && strcmp(prefVendor, "amd") == 0) wantVid = 0x1002u;

    int foundPref = 0;
    for (clUint p = 0; p < nPlat; ++p) {
        clUint nDev = 0;
        if (ctx->getDeviceIDs(plats[p], clDeviceTypeGpu, 0, NULL, &nDev) != clSuccess || nDev == 0) continue;
        clDeviceId devs[8];
        if (nDev > 8) nDev = 8;
        ctx->getDeviceIDs(plats[p], clDeviceTypeGpu, nDev, devs, NULL);
        for (clUint d = 0; d < nDev; ++d) {
            clUint vid = 0;
            ctx->getDeviceInfo(devs[d], clDeviceVendorId, sizeof(vid), &vid, NULL);
            int isPref = (vid == wantVid);
            if (!ctx->device || (isPref && !foundPref)) {
                ctx->platform = plats[p];
                ctx->device = devs[d];
                foundPref = isPref;
            }
        }
    }
    if (!ctx->device) { voxClDestroy(ctx); return NULL; }

    char drvVer[128] = {0};
    ctx->getDeviceInfo(ctx->device, clDeviceName, sizeof(ctx->deviceName), ctx->deviceName, NULL);
    ctx->getDeviceInfo(ctx->device, clDriverVersion, sizeof(drvVer), drvVer, NULL);
    if (deviceNameOut && nameCap > 0) {
        snprintf(deviceNameOut, nameCap, "%s (%s)", ctx->deviceName, drvVer);
    }

    clInt err = 0;
    clContextProps cProps[] = { clContextPlatform, (clContextProps)ctx->platform, 0 };
    ctx->context = ctx->createContext(cProps, 1, &ctx->device, NULL, NULL, &err);
    if (err != clSuccess || !ctx->context) { voxClDestroy(ctx); return NULL; }

    clQueueProps qProps[] = { clQueueProperties, clQueueProfilingEnable, 0 };
    ctx->queue = ctx->createQueue(ctx->context, ctx->device, qProps, &err);
    if (err != clSuccess || !ctx->queue) { voxClDestroy(ctx); return NULL; }

    char kernelPath[512];
    snprintf(kernelPath, sizeof(kernelPath), "%s/stft960.cl", kernelDir ? kernelDir : "kernels");
    size_t srcLen = 0;
    char *src = readTextFile(kernelPath, &srcLen);
    if (!src) { voxClDestroy(ctx); return NULL; }

    const char *buildOpts = "-cl-std=CL3.0";
    char cachePath[512];
    makeCachePath(ctx->deviceName, drvVer, fnv1a64(src, srcLen), cachePath, sizeof(cachePath));

    // try cached compiled program binary first
    size_t binLen = 0;
    char *binData = readTextFile(cachePath, &binLen);
    if (binData && binLen > 0) {
        const unsigned char *binPtr = (const unsigned char *)binData;
        clInt binStatus = 0;
        ctx->program = ctx->createProgramWithBinary(ctx->context, 1, &ctx->device, &binLen, &binPtr, &binStatus, &err);
        if (err == clSuccess && binStatus == clSuccess) {
            err = ctx->buildProgram(ctx->program, 1, &ctx->device, buildOpts, NULL, NULL);
            if (err != clSuccess) {
                ctx->releaseProgram(ctx->program);
                ctx->program = NULL;
            }
        }
        free(binData);
    }

    if (!ctx->program) {
        const char *srcPtr = src;
        ctx->program = ctx->createProgramWithSource(ctx->context, 1, &srcPtr, &srcLen, &err);
        if (err != clSuccess) { free(src); voxClDestroy(ctx); return NULL; }
        err = ctx->buildProgram(ctx->program, 1, &ctx->device, buildOpts, NULL, NULL);
        if (err != clSuccess) {
            size_t logSz = 0;
            ctx->getProgramBuildInfo(ctx->program, ctx->device, clProgramBuildLog, 0, NULL, &logSz);
            char *logBuf = (char *)calloc(logSz + 1, 1);
            if (logBuf) {
                ctx->getProgramBuildInfo(ctx->program, ctx->device, clProgramBuildLog, logSz, logBuf, NULL);
                fprintf(stderr, "vox opencl build error (%d):\n%s\n", err, logBuf);
                free(logBuf);
            }
            free(src);
            voxClDestroy(ctx);
            return NULL;
        }
        // save compiled binary to cache
        size_t saveSz = 0;
        if (ctx->getProgramInfo(ctx->program, clProgramBinarySizes, sizeof(saveSz), &saveSz, NULL) == clSuccess && saveSz > 0) {
            unsigned char *saveBuf = (unsigned char *)malloc(saveSz);
            if (saveBuf) {
                unsigned char *ptrs[1] = { saveBuf };
                if (ctx->getProgramInfo(ctx->program, clProgramBinaries, sizeof(ptrs), ptrs, NULL) == clSuccess) {
                    FILE *cf = fopen(cachePath, "wb");
                    if (cf) {
                        fwrite(saveBuf, 1, saveSz, cf);
                        fclose(cf);
                    }
                }
                free(saveBuf);
            }
        }
    }
    free(src);

    ctx->kFwd = ctx->createKernel(ctx->program, "stft960ForwardKernel", &err);
    if (err != clSuccess) { voxClDestroy(ctx); return NULL; }
    ctx->kInv = ctx->createKernel(ctx->program, "stft960DeessInverseKernel", &err);
    if (err != clSuccess) { voxClDestroy(ctx); return NULL; }
    ctx->kOla = ctx->createKernel(ctx->program, "overlapAddKernel", &err);
    if (err != clSuccess) { voxClDestroy(ctx); return NULL; }

    // optionally load dfn3 gemm kernel with disk binary cache
    char gemmPath[512];
    snprintf(gemmPath, sizeof(gemmPath), "%s/dfn3Ops.cl", kernelDir ? kernelDir : "kernels");
    size_t gSrcLen = 0;
    char *gSrc = readTextFile(gemmPath, &gSrcLen);
    if (gSrc) {
        char gCachePath[512];
        makeCachePath(ctx->deviceName, drvVer, fnv1a64(gSrc, gSrcLen) ^ 0x55aa1234ull, gCachePath, sizeof(gCachePath));
        size_t gBinLen = 0;
        char *gBin = readTextFile(gCachePath, &gBinLen);
        if (gBin && gBinLen > 0) {
            const unsigned char *bp = (const unsigned char *)gBin;
            clInt bs = 0;
            ctx->gemmProgram = ctx->createProgramWithBinary(ctx->context, 1, &ctx->device, &gBinLen, &bp, &bs, &err);
            if (err == clSuccess && bs == clSuccess) {
                if (ctx->buildProgram(ctx->gemmProgram, 1, &ctx->device, buildOpts, NULL, NULL) != clSuccess) {
                    ctx->releaseProgram(ctx->gemmProgram);
                    ctx->gemmProgram = NULL;
                }
            }
            free(gBin);
        }
        if (!ctx->gemmProgram) {
            const char *gPtr = gSrc;
            ctx->gemmProgram = ctx->createProgramWithSource(ctx->context, 1, &gPtr, &gSrcLen, &err);
            if (err == clSuccess && ctx->buildProgram(ctx->gemmProgram, 1, &ctx->device, buildOpts, NULL, NULL) == clSuccess) {
                size_t saveSz = 0;
                if (ctx->getProgramInfo(ctx->gemmProgram, clProgramBinarySizes, sizeof(saveSz), &saveSz, NULL) == clSuccess && saveSz > 0) {
                    unsigned char *sb = (unsigned char *)malloc(saveSz);
                    if (sb) {
                        unsigned char *ptrs[1] = { sb };
                        if (ctx->getProgramInfo(ctx->gemmProgram, clProgramBinaries, sizeof(ptrs), ptrs, NULL) == clSuccess) {
                            FILE *cf = fopen(gCachePath, "wb");
                            if (cf) { fwrite(sb, 1, saveSz, cf); fclose(cf); }
                        }
                        free(sb);
                    }
                }
            } else if (ctx->gemmProgram) {
                ctx->releaseProgram(ctx->gemmProgram);
                ctx->gemmProgram = NULL;
            }
        }
        if (ctx->gemmProgram) {
            ctx->kGemmNt = ctx->createKernel(ctx->gemmProgram, "batchGemmNtKernel", &err);
        }
        free(gSrc);
    }

    ctx->emaFwdUs = 3000.0;
    ctx->emaInvUs = 3000.0;
    ctx->emaGemmUs = 2000.0;
    return ctx;
}

void voxClDestroy(voxClContext *ctx) {
    if (!ctx) return;
    if (ctx->scratchA && ctx->releaseMemObject) ctx->releaseMemObject(ctx->scratchA);
    if (ctx->scratchB && ctx->releaseMemObject) ctx->releaseMemObject(ctx->scratchB);
    if (ctx->scratchBias && ctx->releaseMemObject) ctx->releaseMemObject(ctx->scratchBias);
    if (ctx->scratchC && ctx->releaseMemObject) ctx->releaseMemObject(ctx->scratchC);
    if (ctx->kFwd && ctx->releaseKernel) ctx->releaseKernel(ctx->kFwd);
    if (ctx->kInv && ctx->releaseKernel) ctx->releaseKernel(ctx->kInv);
    if (ctx->kOla && ctx->releaseKernel) ctx->releaseKernel(ctx->kOla);
    if (ctx->kGemmNt && ctx->releaseKernel) ctx->releaseKernel(ctx->kGemmNt);
    if (ctx->program && ctx->releaseProgram) ctx->releaseProgram(ctx->program);
    if (ctx->gemmProgram && ctx->releaseProgram) ctx->releaseProgram(ctx->gemmProgram);
    if (ctx->queue && ctx->releaseCommandQueue) ctx->releaseCommandQueue(ctx->queue);
    if (ctx->context && ctx->releaseContext) ctx->releaseContext(ctx->context);
#ifdef _WIN32
    if (ctx->soHandle) FreeLibrary((HMODULE)ctx->soHandle);
#else
    if (ctx->soHandle) dlclose(ctx->soHandle);
#endif
    free(ctx);
}

static double eventElapsedMs(voxClContext *ctx, clEvent ev) {
    clUlong t0 = 0, t1 = 0;
    if (ctx->getEventProfilingInfo(ev, clProfilingStart, sizeof(t0), &t0, NULL) != clSuccess) return 0.0;
    if (ctx->getEventProfilingInfo(ev, clProfilingEnd, sizeof(t1), &t1, NULL) != clSuccess) return 0.0;
    return (t1 > t0) ? (double)(t1 - t0) * 1e-6 : 0.0;
}

static int ensureScratch(voxClContext *ctx, clMem *buf, size_t *cap, clMemFlags flags, size_t need) {
    if (*buf && *cap >= need) return 0;
    if (*buf) ctx->releaseMemObject(*buf);
    clInt err = 0;
    size_t allocSz = (need + 4095u) & ~4095u;
    *buf = ctx->createBuffer(ctx->context, flags, allocSz, NULL, &err);
    if (!*buf || err != clSuccess) { *buf = NULL; *cap = 0; return -1; }
    *cap = allocSz;
    return 0;
}

int voxClBatchGemmNt(
    voxClContext *ctx,
    const float *a,
    const float *b,
    const float *bias,
    float *c,
    int m,
    int n,
    int kDim) {
    if (!ctx || !ctx->kGemmNt || !a || !b || !c || m <= 0 || n <= 0 || kDim <= 0) return -1;

    size_t aBytes = (size_t)m * (size_t)kDim * sizeof(float);
    size_t bBytes = (size_t)n * (size_t)kDim * sizeof(float);
    size_t biasBytes = (size_t)n * sizeof(float);
    size_t cBytes = (size_t)m * (size_t)n * sizeof(float);

    if (ensureScratch(ctx, &ctx->scratchA, &ctx->capA, clMemReadOnly | clMemAllocHostPtr, aBytes) != 0 ||
        ensureScratch(ctx, &ctx->scratchB, &ctx->capB, clMemReadOnly | clMemAllocHostPtr, bBytes) != 0 ||
        ensureScratch(ctx, &ctx->scratchBias, &ctx->capBias, clMemReadOnly | clMemAllocHostPtr, biasBytes) != 0 ||
        ensureScratch(ctx, &ctx->scratchC, &ctx->capC, clMemWriteOnly | clMemAllocHostPtr, cBytes) != 0) {
        return -2;
    }

    clInt err = 0;
    void *pA = ctx->enqueueMapBuffer(ctx->queue, ctx->scratchA, 1, clMapWriteInvalidate, 0, aBytes, 0, NULL, NULL, &err);
    void *pB = ctx->enqueueMapBuffer(ctx->queue, ctx->scratchB, 1, clMapWriteInvalidate, 0, bBytes, 0, NULL, NULL, &err);
    void *pBias = ctx->enqueueMapBuffer(ctx->queue, ctx->scratchBias, 1, clMapWriteInvalidate, 0, biasBytes, 0, NULL, NULL, &err);
    memcpy(pA, a, aBytes);
    memcpy(pB, b, bBytes);
    if (bias) memcpy(pBias, bias, biasBytes);
    else memset(pBias, 0, biasBytes);
    ctx->enqueueUnmapMemObject(ctx->queue, ctx->scratchA, pA, 0, NULL, NULL);
    ctx->enqueueUnmapMemObject(ctx->queue, ctx->scratchB, pB, 0, NULL, NULL);
    ctx->enqueueUnmapMemObject(ctx->queue, ctx->scratchBias, pBias, 0, NULL, NULL);

    int hasBias = bias ? 1 : 0;
    ctx->setKernelArg(ctx->kGemmNt, 0, sizeof(clMem), &ctx->scratchA);
    ctx->setKernelArg(ctx->kGemmNt, 1, sizeof(clMem), &ctx->scratchB);
    ctx->setKernelArg(ctx->kGemmNt, 2, sizeof(clMem), &ctx->scratchBias);
    ctx->setKernelArg(ctx->kGemmNt, 3, sizeof(clMem), &ctx->scratchC);
    ctx->setKernelArg(ctx->kGemmNt, 4, sizeof(int), &m);
    ctx->setKernelArg(ctx->kGemmNt, 5, sizeof(int), &n);
    ctx->setKernelArg(ctx->kGemmNt, 6, sizeof(int), &kDim);
    ctx->setKernelArg(ctx->kGemmNt, 7, sizeof(int), &hasBias);

    // 16x16 workgroup covers 64x64 output tile
    size_t lSz[2] = { 16, 16 };
    size_t gSz[2] = { (size_t)((n + 63) / 64) * 16, (size_t)((m + 63) / 64) * 16 };
    clEvent ev = NULL;
    err = ctx->enqueueNDRangeKernel(ctx->queue, ctx->kGemmNt, 2, NULL, gSz, lSz, 0, NULL, &ev);
    if (err == clSuccess) {
        err = waitEventSleepy(ctx, ev, ctx->emaGemmUs);
    }
    if (err == clSuccess) {
        double ms = eventElapsedMs(ctx, ev);
        if (ms > 0.0) ctx->emaGemmUs = 0.5 * ctx->emaGemmUs + 0.5 * (ms * 1000.0);
        void *pC = ctx->enqueueMapBuffer(ctx->queue, ctx->scratchC, 1, clMapRead, 0, cBytes, 0, NULL, NULL, &err);
        if (pC && err == clSuccess) {
            memcpy(c, pC, cBytes);
            ctx->enqueueUnmapMemObject(ctx->queue, ctx->scratchC, pC, 0, NULL, NULL);
        }
    }

    if (ev) ctx->releaseEvent(ev);
    return (err == clSuccess) ? 0 : -3;
}

int voxClStft960Forward(
    voxClContext *ctx,
    const float *inMono,
    size_t sampleCount,
    float **outSpec,
    size_t *outFrames) {
    if (!ctx || !inMono || !outSpec || !outFrames || sampleCount == 0) return -1;
    size_t frameCount = (sampleCount + 480 - 1) / 480 + 1;
    size_t pcmBytes = sampleCount * sizeof(float);
    size_t specBytes = frameCount * 481 * 2 * sizeof(float);
    size_t energyBytes = frameCount * 2 * sizeof(float);

    clInt err = 0;
    clMem inBuf = ctx->createBuffer(ctx->context, clMemReadOnly | clMemAllocHostPtr, pcmBytes, NULL, &err);
    clMem specBuf = ctx->createBuffer(ctx->context, clMemWriteOnly | clMemAllocHostPtr, specBytes, NULL, &err);
    clMem energyBuf = ctx->createBuffer(ctx->context, clMemWriteOnly, energyBytes, NULL, &err);
    if (!inBuf || !specBuf || !energyBuf) {
        if (inBuf) ctx->releaseMemObject(inBuf);
        if (specBuf) ctx->releaseMemObject(specBuf);
        if (energyBuf) ctx->releaseMemObject(energyBuf);
        return -2;
    }

    void *pIn = ctx->enqueueMapBuffer(ctx->queue, inBuf, 1, clMapWriteInvalidate, 0, pcmBytes, 0, NULL, NULL, &err);
    memcpy(pIn, inMono, pcmBytes);
    ctx->enqueueUnmapMemObject(ctx->queue, inBuf, pIn, 0, NULL, NULL);

    int sInt = (int)sampleCount, fInt = (int)frameCount;
    ctx->setKernelArg(ctx->kFwd, 0, sizeof(clMem), &inBuf);
    ctx->setKernelArg(ctx->kFwd, 1, sizeof(clMem), &specBuf);
    ctx->setKernelArg(ctx->kFwd, 2, sizeof(clMem), &energyBuf);
    ctx->setKernelArg(ctx->kFwd, 3, sizeof(int), &sInt);
    ctx->setKernelArg(ctx->kFwd, 4, sizeof(int), &fInt);

    size_t gFwd = frameCount * 96, lFwd = 96;
    clEvent ev = NULL;
    err = ctx->enqueueNDRangeKernel(ctx->queue, ctx->kFwd, 1, NULL, &gFwd, &lFwd, 0, NULL, &ev);
    if (err == clSuccess) err = waitEventSleepy(ctx, ev, ctx->emaFwdUs);

    float *hostSpec = NULL;
    if (err == clSuccess) {
        double ms = eventElapsedMs(ctx, ev);
        if (ms > 0.0) ctx->emaFwdUs = 0.5 * ctx->emaFwdUs + 0.5 * (ms * 1000.0);
        hostSpec = (float *)malloc(specBytes);
        void *pSpec = ctx->enqueueMapBuffer(ctx->queue, specBuf, 1, clMapRead, 0, specBytes, 0, NULL, NULL, &err);
        if (hostSpec && pSpec && err == clSuccess) {
            memcpy(hostSpec, pSpec, specBytes);
            ctx->enqueueUnmapMemObject(ctx->queue, specBuf, pSpec, 0, NULL, NULL);
        }
    }

    if (ev) ctx->releaseEvent(ev);
    ctx->releaseMemObject(inBuf);
    ctx->releaseMemObject(specBuf);
    ctx->releaseMemObject(energyBuf);
    if (err != clSuccess || !hostSpec) { free(hostSpec); return -3; }
    *outSpec = hostSpec;
    *outFrames = frameCount;
    return 0;
}

int voxClStft960Inverse(
    voxClContext *ctx,
    const float *inSpec,
    size_t frameCount,
    size_t targetSamples,
    float *outMono) {
    if (!ctx || !inSpec || !outMono || frameCount == 0 || targetSamples == 0) return -1;
    size_t specBytes = frameCount * 481 * 2 * sizeof(float);
    size_t gainBytes = frameCount * sizeof(float);
    size_t frameTimeBytes = frameCount * 960 * sizeof(float);
    size_t pcmBytes = targetSamples * sizeof(float);

    clInt err = 0;
    clMem specBuf = ctx->createBuffer(ctx->context, clMemReadOnly | clMemAllocHostPtr, specBytes, NULL, &err);
    clMem gainBuf = ctx->createBuffer(ctx->context, clMemReadOnly | clMemAllocHostPtr, gainBytes, NULL, &err);
    clMem frameTimeBuf = ctx->createBuffer(ctx->context, clMemReadWrite, frameTimeBytes, NULL, &err);
    clMem outBuf = ctx->createBuffer(ctx->context, clMemWriteOnly | clMemAllocHostPtr, pcmBytes, NULL, &err);
    if (!specBuf || !gainBuf || !frameTimeBuf || !outBuf) {
        if (specBuf) ctx->releaseMemObject(specBuf);
        if (gainBuf) ctx->releaseMemObject(gainBuf);
        if (frameTimeBuf) ctx->releaseMemObject(frameTimeBuf);
        if (outBuf) ctx->releaseMemObject(outBuf);
        return -2;
    }

    void *pSpec = ctx->enqueueMapBuffer(ctx->queue, specBuf, 1, clMapWriteInvalidate, 0, specBytes, 0, NULL, NULL, &err);
    float *pGain = (float *)ctx->enqueueMapBuffer(ctx->queue, gainBuf, 1, clMapWriteInvalidate, 0, gainBytes, 0, NULL, NULL, &err);
    memcpy(pSpec, inSpec, specBytes);
    for (size_t f = 0; f < frameCount; ++f) pGain[f] = 1.0f;
    ctx->enqueueUnmapMemObject(ctx->queue, specBuf, pSpec, 0, NULL, NULL);
    ctx->enqueueUnmapMemObject(ctx->queue, gainBuf, pGain, 0, NULL, NULL);

    int fInt = (int)frameCount, sInt = (int)targetSamples;
    ctx->setKernelArg(ctx->kInv, 0, sizeof(clMem), &specBuf);
    ctx->setKernelArg(ctx->kInv, 1, sizeof(clMem), &gainBuf);
    ctx->setKernelArg(ctx->kInv, 2, sizeof(clMem), &frameTimeBuf);
    ctx->setKernelArg(ctx->kInv, 3, sizeof(int), &fInt);

    size_t gInv = frameCount * 96, lInv = 96;
    clEvent evInv = NULL, evOla = NULL;
    err = ctx->enqueueNDRangeKernel(ctx->queue, ctx->kInv, 1, NULL, &gInv, &lInv, 0, NULL, &evInv);
    if (err == clSuccess) {
        ctx->setKernelArg(ctx->kOla, 0, sizeof(clMem), &frameTimeBuf);
        ctx->setKernelArg(ctx->kOla, 1, sizeof(clMem), &outBuf);
        ctx->setKernelArg(ctx->kOla, 2, sizeof(int), &sInt);
        ctx->setKernelArg(ctx->kOla, 3, sizeof(int), &fInt);
        size_t lOla = 256, gOla = ((targetSamples + 255) & ~255u);
        err = ctx->enqueueNDRangeKernel(ctx->queue, ctx->kOla, 1, NULL, &gOla, &lOla, 1, &evInv, &evOla);
    }
    if (err == clSuccess) err = waitEventSleepy(ctx, evOla, ctx->emaInvUs);
    if (err == clSuccess) {
        double ms = eventElapsedMs(ctx, evInv) + eventElapsedMs(ctx, evOla);
        if (ms > 0.0) ctx->emaInvUs = 0.5 * ctx->emaInvUs + 0.5 * (ms * 1000.0);
        void *pOut = ctx->enqueueMapBuffer(ctx->queue, outBuf, 1, clMapRead, 0, pcmBytes, 0, NULL, NULL, &err);
        if (pOut && err == clSuccess) {
            memcpy(outMono, pOut, pcmBytes);
            ctx->enqueueUnmapMemObject(ctx->queue, outBuf, pOut, 0, NULL, NULL);
        }
    }

    if (evInv) ctx->releaseEvent(evInv);
    if (evOla) ctx->releaseEvent(evOla);
    ctx->releaseMemObject(specBuf);
    ctx->releaseMemObject(gainBuf);
    ctx->releaseMemObject(frameTimeBuf);
    ctx->releaseMemObject(outBuf);
    return (err == clSuccess) ? 0 : -3;
}

int voxClRunStftDeessIstft(
    voxClContext *ctx,
    const float *inMono,
    size_t sampleCount,
    float deessRatio,
    float deessThreshDb,
    float deessMaxCutDb,
    float *outMono,
    double *gpuMsOut) {
    if (!ctx || !inMono || !outMono || sampleCount == 0) return -1;

    size_t frameCount = (sampleCount + 480 - 1) / 480 + 1;
    size_t pcmBytes = sampleCount * sizeof(float);
    size_t specBytes = frameCount * 481 * 2 * sizeof(float);
    size_t energyBytes = frameCount * 2 * sizeof(float);
    size_t gainBytes = frameCount * sizeof(float);
    size_t frameTimeBytes = frameCount * 960 * sizeof(float);

    clInt err = 0;
    clMem inBuf = ctx->createBuffer(ctx->context, clMemReadOnly | clMemAllocHostPtr, pcmBytes, NULL, &err);
    clMem specBuf = ctx->createBuffer(ctx->context, clMemReadWrite, specBytes, NULL, &err);
    clMem energyBuf = ctx->createBuffer(ctx->context, clMemReadWrite | clMemAllocHostPtr, energyBytes, NULL, &err);
    clMem gainBuf = ctx->createBuffer(ctx->context, clMemReadOnly | clMemAllocHostPtr, gainBytes, NULL, &err);
    clMem frameTimeBuf = ctx->createBuffer(ctx->context, clMemReadWrite, frameTimeBytes, NULL, &err);
    clMem outBuf = ctx->createBuffer(ctx->context, clMemWriteOnly | clMemAllocHostPtr, pcmBytes, NULL, &err);
    if (!inBuf || !specBuf || !energyBuf || !gainBuf || !frameTimeBuf || !outBuf) {
        if (inBuf) ctx->releaseMemObject(inBuf);
        if (specBuf) ctx->releaseMemObject(specBuf);
        if (energyBuf) ctx->releaseMemObject(energyBuf);
        if (gainBuf) ctx->releaseMemObject(gainBuf);
        if (frameTimeBuf) ctx->releaseMemObject(frameTimeBuf);
        if (outBuf) ctx->releaseMemObject(outBuf);
        return -2;
    }

    // map input zero-copy buffer and copy pcm
    void *mappedIn = ctx->enqueueMapBuffer(ctx->queue, inBuf, 1, clMapWriteInvalidate, 0, pcmBytes, 0, NULL, NULL, &err);
    if (!mappedIn || err != clSuccess) return -3;
    memcpy(mappedIn, inMono, pcmBytes);
    ctx->enqueueUnmapMemObject(ctx->queue, inBuf, mappedIn, 0, NULL, NULL);

    int sCountInt = (int)sampleCount;
    int fCountInt = (int)frameCount;
    ctx->setKernelArg(ctx->kFwd, 0, sizeof(clMem), &inBuf);
    ctx->setKernelArg(ctx->kFwd, 1, sizeof(clMem), &specBuf);
    ctx->setKernelArg(ctx->kFwd, 2, sizeof(clMem), &energyBuf);
    ctx->setKernelArg(ctx->kFwd, 3, sizeof(int), &sCountInt);
    ctx->setKernelArg(ctx->kFwd, 4, sizeof(int), &fCountInt);

    size_t gFwd = frameCount * 96;
    size_t lFwd = 96;
    clEvent evFwd = NULL;
    err = ctx->enqueueNDRangeKernel(ctx->queue, ctx->kFwd, 1, NULL, &gFwd, &lFwd, 0, NULL, &evFwd);
    if (err != clSuccess) return -4;
    if (waitEventSleepy(ctx, evFwd, ctx->emaFwdUs) != clSuccess) return -5;
    double fwdMs = eventElapsedMs(ctx, evFwd);
    if (fwdMs > 0.0) ctx->emaFwdUs = 0.5 * ctx->emaFwdUs + 0.5 * (fwdMs * 1000.0);

    // tiny sequential release envelope on cpu over 4736 frame energies (~0.1 ms)
    float *energies = (float *)ctx->enqueueMapBuffer(ctx->queue, energyBuf, 1, clMapRead, 0, energyBytes, 0, NULL, NULL, &err);
    float *gains = (float *)ctx->enqueueMapBuffer(ctx->queue, gainBuf, 1, clMapWriteInvalidate, 0, gainBytes, 0, NULL, NULL, &err);
    float smoothGainDb = 0.0f;
    const float releaseAlpha = expf(-10.0f / 60.0f);
    for (size_t f = 0; f < frameCount; ++f) {
        if (deessRatio <= 1.0f || deessMaxCutDb <= 0.0f) {
            gains[f] = 1.0f;
            continue;
        }
        float eVocal = energies[f * 2 + 0];
        float eSib = energies[f * 2 + 1];
        float sibLevelDb = 10.0f * log10f(eSib / (960.0f * 960.0f) + 1e-12f);
        float relDb = 10.0f * log10f(eSib / eVocal);
        float targetCutDb = 0.0f;
        if (sibLevelDb > -52.0f && relDb > deessThreshDb) {
            targetCutDb = (relDb - deessThreshDb) * (1.0f - 1.0f / deessRatio);
            if (targetCutDb > deessMaxCutDb) targetCutDb = deessMaxCutDb;
        }
        if (targetCutDb > smoothGainDb) smoothGainDb = targetCutDb;
        else smoothGainDb = releaseAlpha * smoothGainDb + (1.0f - releaseAlpha) * targetCutDb;
        gains[f] = (smoothGainDb > 0.05f) ? powf(10.0f, -smoothGainDb / 20.0f) : 1.0f;
    }
    ctx->enqueueUnmapMemObject(ctx->queue, energyBuf, energies, 0, NULL, NULL);
    ctx->enqueueUnmapMemObject(ctx->queue, gainBuf, gains, 0, NULL, NULL);

    // inverse stft + overlap-add on gpu
    ctx->setKernelArg(ctx->kInv, 0, sizeof(clMem), &specBuf);
    ctx->setKernelArg(ctx->kInv, 1, sizeof(clMem), &gainBuf);
    ctx->setKernelArg(ctx->kInv, 2, sizeof(clMem), &frameTimeBuf);
    ctx->setKernelArg(ctx->kInv, 3, sizeof(int), &fCountInt);

    clEvent evInv = NULL;
    err = ctx->enqueueNDRangeKernel(ctx->queue, ctx->kInv, 1, NULL, &gFwd, &lFwd, 0, NULL, &evInv);
    if (err != clSuccess) return -6;

    ctx->setKernelArg(ctx->kOla, 0, sizeof(clMem), &frameTimeBuf);
    ctx->setKernelArg(ctx->kOla, 1, sizeof(clMem), &outBuf);
    ctx->setKernelArg(ctx->kOla, 2, sizeof(int), &sCountInt);
    ctx->setKernelArg(ctx->kOla, 3, sizeof(int), &fCountInt);

    size_t lOla = 256;
    size_t gOla = ((sampleCount + lOla - 1) / lOla) * lOla;
    clEvent evOla = NULL;
    err = ctx->enqueueNDRangeKernel(ctx->queue, ctx->kOla, 1, NULL, &gOla, &lOla, 1, &evInv, &evOla);
    if (err != clSuccess) return -7;
    if (waitEventSleepy(ctx, evOla, ctx->emaInvUs) != clSuccess) return -8;

    double invMs = eventElapsedMs(ctx, evInv) + eventElapsedMs(ctx, evOla);
    if (invMs > 0.0) ctx->emaInvUs = 0.5 * ctx->emaInvUs + 0.5 * (invMs * 1000.0);
    if (gpuMsOut) *gpuMsOut = fwdMs + invMs;

    void *mappedOut = ctx->enqueueMapBuffer(ctx->queue, outBuf, 1, clMapRead, 0, pcmBytes, 0, NULL, NULL, &err);
    if (!mappedOut || err != clSuccess) return -9;
    memcpy(outMono, mappedOut, pcmBytes);
    ctx->enqueueUnmapMemObject(ctx->queue, outBuf, mappedOut, 0, NULL, NULL);

    ctx->releaseEvent(evFwd);
    ctx->releaseEvent(evInv);
    ctx->releaseEvent(evOla);
    ctx->releaseMemObject(inBuf);
    ctx->releaseMemObject(specBuf);
    ctx->releaseMemObject(energyBuf);
    ctx->releaseMemObject(gainBuf);
    ctx->releaseMemObject(frameTimeBuf);
    ctx->releaseMemObject(outBuf);
    return 0;
}
