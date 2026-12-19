// OptiX device programs: pinhole camera, first hit against a triangle mesh.
// Same rays as lib_data/partial_pc.build_camera_rays:
//   d_cam = ((x - cx) / fx, -(y - cy) / fy, 1),  d = normalize(R d_cam),  origin = t.
// Launch grid: (w, h, n_views). Hits with near <= t <= far are appended per view.
#include <optix.h>
#include "raycast_params.h"

extern "C" __constant__ RaycastParams params;

extern "C" __global__ void __raygen__camera() {
    const uint3 idx = optixGetLaunchIndex();
    const int x = idx.x, y = idx.y, v = idx.z;
    const float* P = params.poses + 12 * v;

    const float px = (x - params.cx) / params.fx;
    const float py = -(y - params.cy) / params.fy;
    float3 d = make_float3(P[0] * px + P[1] * py + P[2],
                           P[3] * px + P[4] * py + P[5],
                           P[6] * px + P[7] * py + P[8]);
    const float inv = rsqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
    d = make_float3(d.x * inv, d.y * inv, d.z * inv);
    const float3 o = make_float3(P[9], P[10], P[11]);

    unsigned int p0 = __float_as_uint(-1.0f);
    optixTrace(params.handle, o, d, 0.0f, 1e16f, 0.0f, OptixVisibilityMask(255),
               OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, p0);
    const float t = __uint_as_float(p0);
    if (t < params.near_t || t > params.far_t) return;  // miss (t = -1) or clipped

    const int slot = atomicAdd(params.counts + v, 1);
    if (slot < params.cap)
        params.out[(size_t)v * params.cap + slot] =
            make_float4(o.x + t * d.x, o.y + t * d.y, o.z + t * d.z, __int_as_float(y * params.w + x));
}

extern "C" __global__ void __closesthit__mesh() {
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
}

extern "C" __global__ void __miss__mesh() {
    optixSetPayload_0(__float_as_uint(-1.0f));
}
