// Launch parameters shared by the OptiX device programs and the host library.
#pragma once
#include <optix.h>

struct RaycastParams {
    OptixTraversableHandle handle;  // triangle GAS of the (centered) mesh
    const float* poses;             // [n_views, 12]: world-from-camera R (row-major 3x3), then t
    float4* out;                    // [n_views, cap]: hit (x, y, z, pixel index as int bits)
    int* counts;                    // [n_views]: hits written per view (may exceed cap)
    int w, h, cap;
    float fx, fy, cx, cy;
    float near_t, far_t;
};
