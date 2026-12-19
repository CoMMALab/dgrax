// Host library for the OptiX partial point-cloud raycaster. Plain C API for ctypes:
//   orc_init(ptx_path)                    once: context, module, pipeline, SBT
//   orc_set_mesh(verts, nv, faces, nf)    build the triangle GAS (replaces the previous one)
//   orc_render(poses, n, ...)             render n views in one launch, copy hits to the host
//   orc_last_error()                      message for the last nonzero return
// Single global state: one mesh at a time, one thread. Device buffers grow and are reused.
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#include "raycast_params.h"

namespace {

std::string g_err;

template <typename T> struct __align__(OPTIX_SBT_RECORD_ALIGNMENT) Record {
    __align__(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};
struct Empty {};

struct State {
    OptixDeviceContext ctx = nullptr;
    OptixModule module = nullptr;
    OptixProgramGroup pg[3] = {};
    OptixPipeline pipeline = nullptr;
    OptixShaderBindingTable sbt = {};
    CUdeviceptr d_sbt[3] = {};
    // mesh
    OptixTraversableHandle gas = 0;
    void *d_gas = nullptr, *d_verts = nullptr, *d_faces = nullptr;
    // per-launch buffers (grown on demand)
    void *d_poses = nullptr, *d_out = nullptr, *d_counts = nullptr, *d_params = nullptr;
    size_t cap_views = 0, cap_out = 0;
} S;

#define CUDA_TRY(x)                                                            \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_ != cudaSuccess) {                                               \
            g_err = std::string(#x) + ": " + cudaGetErrorString(e_);           \
            return 1;                                                          \
        }                                                                      \
    } while (0)
#define OPTIX_TRY(x)                                                           \
    do {                                                                       \
        OptixResult r_ = (x);                                                  \
        if (r_ != OPTIX_SUCCESS) {                                             \
            g_err = std::string(#x) + ": " + optixGetErrorName(r_) + " (" +    \
                    optixGetErrorString(r_) + ") " + g_log;                      \
            return 2;                                                          \
        }                                                                      \
    } while (0)

char g_log[4096];
size_t g_log_size = sizeof(g_log);

int grow(void** p, size_t* cap, size_t need) {
    if (*cap >= need) return 0;
    if (*p) cudaFree(*p);
    *p = nullptr;
    CUDA_TRY(cudaMalloc(p, need));
    *cap = need;
    return 0;
}

}  // namespace

extern "C" {

const char* orc_last_error() { return g_err.c_str(); }

int orc_init(const char* ptx_path) {
    if (S.pipeline) return 0;
    g_log[0] = 0;
    CUDA_TRY(cudaFree(nullptr));  // create the runtime context OptiX attaches to
    OPTIX_TRY(optixInit());
    OptixDeviceContextOptions co = {};
    OPTIX_TRY(optixDeviceContextCreate(nullptr, &co, &S.ctx));

    std::ifstream f(ptx_path, std::ios::binary);
    if (!f) { g_err = std::string("cannot open ") + ptx_path; return 3; }
    std::stringstream ss; ss << f.rdbuf();
    const std::string ptx = ss.str();

    OptixModuleCompileOptions mco = {};
    mco.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mco.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    OptixPipelineCompileOptions pco = {};
    pco.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pco.numPayloadValues = 1;
    pco.numAttributeValues = 2;
    pco.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pco.pipelineLaunchParamsVariableName = "params";
    pco.usesPrimitiveTypeFlags = static_cast<unsigned>(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE);
    g_log_size = sizeof(g_log);
    OPTIX_TRY(optixModuleCreate(S.ctx, &mco, &pco, ptx.c_str(), ptx.size(), g_log, &g_log_size, &S.module));

    OptixProgramGroupOptions pgo = {};
    OptixProgramGroupDesc d[3] = {};
    d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    d[0].raygen.module = S.module;
    d[0].raygen.entryFunctionName = "__raygen__camera";
    d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    d[1].miss.module = S.module;
    d[1].miss.entryFunctionName = "__miss__mesh";
    d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    d[2].hitgroup.moduleCH = S.module;
    d[2].hitgroup.entryFunctionNameCH = "__closesthit__mesh";
    g_log_size = sizeof(g_log);
    OPTIX_TRY(optixProgramGroupCreate(S.ctx, d, 3, &pgo, g_log, &g_log_size, S.pg));

    OptixPipelineLinkOptions plo = {};
    plo.maxTraceDepth = 1;
    g_log_size = sizeof(g_log);
    OPTIX_TRY(optixPipelineCreate(S.ctx, &pco, &plo, S.pg, 3, g_log, &g_log_size, &S.pipeline));
    OPTIX_TRY(optixPipelineSetStackSize(S.pipeline, 0, 0, 1024, 1));

    Record<Empty> rec[3];
    for (int i = 0; i < 3; ++i) {
        OPTIX_TRY(optixSbtRecordPackHeader(S.pg[i], &rec[i]));
        CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&S.d_sbt[i]), sizeof(Record<Empty>)));
        CUDA_TRY(cudaMemcpy(reinterpret_cast<void*>(S.d_sbt[i]), &rec[i], sizeof(Record<Empty>),
                            cudaMemcpyHostToDevice));
    }
    S.sbt.raygenRecord = S.d_sbt[0];
    S.sbt.missRecordBase = S.d_sbt[1];
    S.sbt.missRecordStrideInBytes = sizeof(Record<Empty>);
    S.sbt.missRecordCount = 1;
    S.sbt.hitgroupRecordBase = S.d_sbt[2];
    S.sbt.hitgroupRecordStrideInBytes = sizeof(Record<Empty>);
    S.sbt.hitgroupRecordCount = 1;
    CUDA_TRY(cudaMalloc(&S.d_params, sizeof(RaycastParams)));
    return 0;
}

int orc_set_mesh(const float* verts, int nv, const unsigned int* faces, int nf) {
    if (!S.pipeline) { g_err = "orc_init not called"; return 4; }
    g_log[0] = 0;
    for (void** p : {&S.d_gas, &S.d_verts, &S.d_faces}) { if (*p) cudaFree(*p); *p = nullptr; }
    CUDA_TRY(cudaMalloc(&S.d_verts, sizeof(float) * 3 * nv));
    CUDA_TRY(cudaMalloc(&S.d_faces, sizeof(unsigned) * 3 * nf));
    CUDA_TRY(cudaMemcpy(S.d_verts, verts, sizeof(float) * 3 * nv, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(S.d_faces, faces, sizeof(unsigned) * 3 * nf, cudaMemcpyHostToDevice));

    const unsigned flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    CUdeviceptr vptr = reinterpret_cast<CUdeviceptr>(S.d_verts);
    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    bi.triangleArray.vertexStrideInBytes = sizeof(float) * 3;
    bi.triangleArray.numVertices = nv;
    bi.triangleArray.vertexBuffers = &vptr;
    bi.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    bi.triangleArray.indexStrideInBytes = sizeof(unsigned) * 3;
    bi.triangleArray.numIndexTriplets = nf;
    bi.triangleArray.indexBuffer = reinterpret_cast<CUdeviceptr>(S.d_faces);
    bi.triangleArray.flags = &flags;
    bi.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions ao = {};
    ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sz;
    OPTIX_TRY(optixAccelComputeMemoryUsage(S.ctx, &ao, &bi, 1, &sz));
    void* d_tmp = nullptr;
    CUDA_TRY(cudaMalloc(&d_tmp, sz.tempSizeInBytes));
    CUDA_TRY(cudaMalloc(&S.d_gas, sz.outputSizeInBytes));
    OPTIX_TRY(optixAccelBuild(S.ctx, 0, &ao, &bi, 1, reinterpret_cast<CUdeviceptr>(d_tmp),
                              sz.tempSizeInBytes, reinterpret_cast<CUdeviceptr>(S.d_gas),
                              sz.outputSizeInBytes, &S.gas, nullptr, 0));
    CUDA_TRY(cudaDeviceSynchronize());
    cudaFree(d_tmp);
    return 0;
}

// out_host: [n_views, cap, 4] float32 (x, y, z, pixel index as int32 bits); counts_host: [n_views].
// counts may exceed cap: only the first cap hits of such a view are stored.
int orc_render(const float* poses, int n_views, int w, int h, float fx, float fy,
               float near_t, float far_t, int cap, float* out_host, int* counts_host) {
    if (!S.gas) { g_err = "orc_set_mesh not called"; return 5; }
    g_log[0] = 0;
    size_t cap_p = S.cap_views * 12 * sizeof(float), cap_c = S.cap_views * sizeof(int);
    if ((size_t)n_views > S.cap_views) {
        if (grow(&S.d_poses, &cap_p, n_views * 12 * sizeof(float))) return 1;
        if (grow(&S.d_counts, &cap_c, n_views * sizeof(int))) return 1;
        S.cap_views = n_views;
    }
    const size_t need_out = (size_t)n_views * cap * sizeof(float4);
    if (grow(&S.d_out, &S.cap_out, need_out)) return 1;
    CUDA_TRY(cudaMemcpy(S.d_poses, poses, n_views * 12 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemset(S.d_counts, 0, n_views * sizeof(int)));

    RaycastParams p = {};
    p.handle = S.gas;
    p.poses = static_cast<const float*>(S.d_poses);
    p.out = static_cast<float4*>(S.d_out);
    p.counts = static_cast<int*>(S.d_counts);
    p.w = w; p.h = h; p.cap = cap;
    p.fx = fx; p.fy = fy; p.cx = (w - 1) * 0.5f; p.cy = (h - 1) * 0.5f;
    p.near_t = near_t; p.far_t = far_t;
    CUDA_TRY(cudaMemcpy(S.d_params, &p, sizeof(p), cudaMemcpyHostToDevice));
    OPTIX_TRY(optixLaunch(S.pipeline, 0, reinterpret_cast<CUdeviceptr>(S.d_params), sizeof(p),
                          &S.sbt, w, h, n_views));
    CUDA_TRY(cudaDeviceSynchronize());

    CUDA_TRY(cudaMemcpy(counts_host, S.d_counts, n_views * sizeof(int), cudaMemcpyDeviceToHost));
    for (int v = 0; v < n_views; ++v) {
        const int n = counts_host[v] < cap ? counts_host[v] : cap;
        if (n > 0)
            CUDA_TRY(cudaMemcpy(out_host + (size_t)v * cap * 4,
                                static_cast<float4*>(S.d_out) + (size_t)v * cap,
                                n * sizeof(float4), cudaMemcpyDeviceToHost));
    }
    return 0;
}

}  // extern "C"
