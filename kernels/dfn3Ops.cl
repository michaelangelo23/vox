// opencl 3.0 4x4 register-blocked tiled gemm (c = a * b^t + bias) for intel gen9.5
// each 16x16 workgroup computes a 64x64 output tile with 4x fewer slm reads

#define wgDim 16
#define tileM 64
#define tileN 64
#define tileK 16

__attribute__((reqd_work_group_size(wgDim, wgDim, 1)))
__kernel void batchGemmNtKernel(
    __global const float *a,
    __global const float *b,
    __global const float *bias,
    __global float *c,
    int m,
    int n,
    int kDim,
    int hasBias) {
    int lx = (int)get_local_id(0); // 0..15 (n-axis)
    int ly = (int)get_local_id(1); // 0..15 (m-axis)
    int baseRow = (int)get_group_id(1) * tileM;
    int baseCol = (int)get_group_id(0) * tileN;

    // padded slm rows (+1) to avoid 16-bank conflicts on gen9.5
    __local float slmA[tileM][tileK + 1];
    __local float slmB[tileN][tileK + 1];

    float4 acc0 = (float4)(0.0f);
    float4 acc1 = (float4)(0.0f);
    float4 acc2 = (float4)(0.0f);
    float4 acc3 = (float4)(0.0f);

    for (int kBase = 0; kBase < kDim; kBase += tileK) {
        int kCol = kBase + lx;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int rowA = baseRow + ly + r * wgDim;
            slmA[ly + r * wgDim][lx] = (rowA < m && kCol < kDim) ? a[rowA * kDim + kCol] : 0.0f;

            int rowB = baseCol + ly + r * wgDim;
            slmB[ly + r * wgDim][lx] = (rowB < n && kCol < kDim) ? b[rowB * kDim + kCol] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int r0 = ly * 4;
        int c0 = lx * 4;
        #pragma unroll
        for (int k = 0; k < tileK; ++k) {
            float4 bVec = (float4)(slmB[c0 + 0][k], slmB[c0 + 1][k], slmB[c0 + 2][k], slmB[c0 + 3][k]);
            acc0 = fma((float4)(slmA[r0 + 0][k]), bVec, acc0);
            acc1 = fma((float4)(slmA[r0 + 1][k]), bVec, acc1);
            acc2 = fma((float4)(slmA[r0 + 2][k]), bVec, acc2);
            acc3 = fma((float4)(slmA[r0 + 3][k]), bVec, acc3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int c0 = baseCol + lx * 4;
    float4 bAdd = (float4)(0.0f);
    if (hasBias) {
        bAdd.x = (c0 + 0 < n) ? bias[c0 + 0] : 0.0f;
        bAdd.y = (c0 + 1 < n) ? bias[c0 + 1] : 0.0f;
        bAdd.z = (c0 + 2 < n) ? bias[c0 + 2] : 0.0f;
        bAdd.w = (c0 + 3 < n) ? bias[c0 + 3] : 0.0f;
    }

    int r0 = baseRow + ly * 4;
    float4 rows[4] = { acc0 + bAdd, acc1 + bAdd, acc2 + bAdd, acc3 + bAdd };
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int r = r0 + ri;
        if (r < m) {
            if (c0 + 0 < n) c[r * n + c0 + 0] = rows[ri].x;
            if (c0 + 1 < n) c[r * n + c0 + 1] = rows[ri].y;
            if (c0 + 2 < n) c[r * n + c0 + 2] = rows[ri].z;
            if (c0 + 3 < n) c[r * n + c0 + 3] = rows[ri].w;
        }
    }
}
