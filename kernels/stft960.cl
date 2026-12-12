// opencl 3.0 batched 960-pt vorbis stft, spectral de-esser, and overlap-add istft
// buffer-only linear layout to avoid intel neo 23.43 built-in image blit aborts

#define voxFftSize 960
#define voxHopSize 480
#define voxBins 481
#define voxWgSize 96
#define voxPi 3.14159265358979323846f

static inline float2 cpxMul(float2 a, float2 b) {
    return (float2)(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}

static inline float vorbisWin(int n) {
    float s = sin(voxPi * ((float)n + 0.5f) / (float)voxFftSize);
    return sin(0.5f * voxPi * s * s);
}

static void stockhamStageSlm(
    __local const float2 *inBuf,
    __local float2 *outBuf,
    int lid,
    int s,
    int radix,
    float dir) {
    int totalBfly = 480 / radix;
    int q = totalBfly / s;
    float baseAng = dir * 2.0f * voxPi / (float)(radix * s);
    float radAng = dir * 2.0f * voxPi / (float)radix;

    for (int idx = lid; idx < totalBfly; idx += voxWgSize) {
        int j = idx / s;
        int k = idx - j * s;

        float2 b[5];
        b[0] = inBuf[j * s + k];
        for (int p = 1; p < radix; ++p) {
            float ang = baseAng * (float)(p * k);
            float cs;
            float sn = sincos(ang, &cs);
            b[p] = cpxMul(inBuf[(p * q + j) * s + k], (float2)(cs, sn));
        }

        for (int r = 0; r < radix; ++r) {
            float2 acc = b[0];
            for (int p = 1; p < radix; ++p) {
                float ang = radAng * (float)(r * p);
                float cs;
                float sn = sincos(ang, &cs);
                acc += cpxMul(b[p], (float2)(cs, sn));
            }
            outBuf[(j * radix + r) * s + k] = acc;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

static void fft480Slm(__local float2 *bufA, __local float2 *bufB, int lid, float dir) {
    // 480 = 5 * 3 * 2 * 4 * 4; result lands in bufB
    stockhamStageSlm(bufA, bufB, lid, 1,   5, dir);
    stockhamStageSlm(bufB, bufA, lid, 5,   3, dir);
    stockhamStageSlm(bufA, bufB, lid, 15,  2, dir);
    stockhamStageSlm(bufB, bufA, lid, 30,  4, dir);
    stockhamStageSlm(bufA, bufB, lid, 120, 4, dir);
}

__attribute__((reqd_work_group_size(voxWgSize, 1, 1)))
__kernel void stft960ForwardKernel(
    __global const float *inMono,
    __global float2 *outSpec,
    __global float2 *bandEnergy,
    int sampleCount,
    int frameCount) {
    int f = (int)get_group_id(0);
    if (f >= frameCount) return;
    int lid = (int)get_local_id(0);

    __local float2 bufA[480];
    __local float2 bufB[480];

    int base = f * voxHopSize - voxHopSize;
    for (int k = lid; k < 480; k += voxWgSize) {
        int i0 = base + (k << 1);
        int i1 = i0 + 1;
        float s0 = (i0 >= 0 && i0 < sampleCount) ? inMono[i0] : 0.0f;
        float s1 = (i1 >= 0 && i1 < sampleCount) ? inMono[i1] : 0.0f;
        bufA[k] = (float2)(s0 * vorbisWin(k << 1), s1 * vorbisWin((k << 1) + 1));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    fft480Slm(bufA, bufB, lid, -1.0f);

    // unpack 480 complex bins into 481 hermitian bins and accumulate de-esser band energies
    __global float2 *dst = outSpec + f * voxBins;
    float localVocal = 0.0f;
    float localSib = 0.0f;

    if (lid == 0) {
        float2 z0 = bufB[0];
        dst[0] = (float2)(z0.x + z0.y, 0.0f);
        dst[480] = (float2)(z0.x - z0.y, 0.0f);
    }

    for (int k = lid + 1; k < 480; k += voxWgSize) {
        float2 a = bufB[k];
        float2 b = (float2)(bufB[480 - k].x, -bufB[480 - k].y);
        float2 even = 0.5f * (a + b);
        float2 odd = (float2)(0.5f * (a.y - b.y), -0.5f * (a.x - b.x));
        float ang = -2.0f * voxPi * (float)k / (float)voxFftSize;
        float cs;
        float sn = sincos(ang, &cs);
        float2 xk = even + cpxMul((float2)(cs, sn), odd);
        dst[k] = xk;

        float pwr = fma(xk.x, xk.x, xk.y * xk.y);
        if (k >= 6 && k < 80) localVocal += pwr;
        if (k >= 80 && k <= 180) localSib += pwr;
    }

    __local float redVocal[voxWgSize];
    __local float redSib[voxWgSize];
    redVocal[lid] = localVocal;
    redSib[lid] = localSib;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0) {
        float vSum = 1e-12f;
        float sSum = 1e-12f;
        for (int i = 0; i < voxWgSize; ++i) {
            vSum += redVocal[i];
            sSum += redSib[i];
        }
        bandEnergy[f] = (float2)(vSum, sSum);
    }
}

__attribute__((reqd_work_group_size(voxWgSize, 1, 1)))
__kernel void stft960DeessInverseKernel(
    __global const float2 *inSpec,
    __global const float *deessGainLinear,
    __global float *frameTimeBuf,
    int frameCount) {
    int f = (int)get_group_id(0);
    if (f >= frameCount) return;
    int lid = (int)get_local_id(0);

    __local float2 bufA[480];
    __local float2 bufB[480];
    __local float2 specTile[voxBins];

    __global const float2 *src = inSpec + f * voxBins;
    float g = deessGainLinear[f];

    // load and apply smooth tapered de-esser gain in-place in slm before irfft
    for (int k = lid; k < voxBins; k += voxWgSize) {
        float2 val = src[k];
        if (g < 0.9999f && k >= 76 && k <= 184) {
            float edge = 1.0f;
            if (k < 80) edge = (float)(k - 76) * 0.25f;
            else if (k > 180) edge = (float)(184 - k) * 0.25f;
            float bk = 1.0f + edge * (g - 1.0f);
            val *= bk;
        }
        specTile[k] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0) {
        float x0 = specTile[0].x;
        float xN = specTile[480].x;
        bufA[0] = (float2)(0.5f * (x0 + xN), 0.5f * (x0 - xN));
    }
    for (int k = lid + 1; k < 480; k += voxWgSize) {
        float2 a = specTile[k];
        float2 b = (float2)(specTile[480 - k].x, -specTile[480 - k].y);
        float2 even = 0.5f * (a + b);
        float2 diff = 0.5f * (a - b);
        float ang = 2.0f * voxPi * (float)k / (float)voxFftSize;
        float cs;
        float sn = sincos(ang, &cs);
        float2 odd = cpxMul((float2)(cs, sn), diff);
        bufA[k] = (float2)(even.x - odd.y, even.y + odd.x);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    fft480Slm(bufA, bufB, lid, 1.0f);

    const float invN = 1.0f / 480.0f;
    __global float *dstFrame = frameTimeBuf + f * voxFftSize;
    for (int k = lid; k < 480; k += voxWgSize) {
        float2 v = bufB[k] * invN;
        dstFrame[k << 1] = v.x * vorbisWin(k << 1);
        dstFrame[(k << 1) + 1] = v.y * vorbisWin((k << 1) + 1);
    }
}

// deterministic overlap-add without float atomics
__kernel void overlapAddKernel(
    __global const float *frameTimeBuf,
    __global float *outMono,
    int sampleCount,
    int frameCount) {
    int n = (int)get_global_id(0);
    if (n >= sampleCount) return;

    int q = n / voxHopSize;
    int r = n - q * voxHopSize;

    // sample n gets second half of frame q and first half of frame q+1
    float acc = 0.0f;
    if (q < frameCount) {
        acc += frameTimeBuf[q * voxFftSize + (r + voxHopSize)];
    }
    if (q + 1 < frameCount) {
        acc += frameTimeBuf[(q + 1) * voxFftSize + r];
    }
    outMono[n] = acc;
}
