#include <metal_stdlib>
using namespace metal;

// Metal compute shader for matrix multiplication
kernel void matrix_multiply(
    device const float* matrixA [[buffer(0)]],
    device const float* matrixB [[buffer(1)]],
    device float* result [[buffer(2)]],
    constant uint& rowsA [[buffer(3)]],
    constant uint& colsA [[buffer(4)]],
    constant uint& colsB [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // Check bounds
    if (gid.x >= colsB || gid.y >= rowsA) {
        return;
    }
    
    float sum = 0.0f;
    
    // Compute dot product of row gid.y from A and column gid.x from B
    for (uint k = 0; k < colsA; k++) {
        sum += matrixA[gid.y * colsA + k] * matrixB[k * colsB + gid.x];
    }
    
    // Store result
    result[gid.y * colsB + gid.x] = sum;
}
