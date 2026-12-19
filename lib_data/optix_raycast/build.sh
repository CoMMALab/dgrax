#!/usr/bin/env bash
# Build the OptiX partial point-cloud raycaster: raycast_programs.ptx + libraycast.so (next to this file).
#   OPTIX_SDK   OptiX SDK root (contains include/optix.h); default: ~/.local/opt/optix-dev-9.0.0 (NVIDIA/optix-dev v9.0.0; OptiX 9.1 needs a driver newer than R580)
#   NVCC        compiler for the host library (default: nvcc on PATH, else /usr/local/cuda/bin/nvcc)
#   NVCC_PTX    compiler for the device PTX (default: $NVCC). The driver must accept its PTX ISA
#               version; use an older nvcc here if optixModuleCreate rejects the PTX.
#   GPU_ARCH    default sm_86 (RTX A5000); use sm_80 for A100
set -euo pipefail
cd "$(dirname "$0")"
OPTIX_SDK="${OPTIX_SDK:-$HOME/.local/opt/optix-dev-9.0.0}"
[[ -f "$OPTIX_SDK/include/optix.h" ]] || { echo "optix.h not found under OPTIX_SDK=$OPTIX_SDK" >&2; exit 1; }
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
NVCC_PTX="${NVCC_PTX:-$NVCC}"
GPU_ARCH="${GPU_ARCH:-sm_86}"
"$NVCC_PTX" -ptx -arch="$GPU_ARCH" -O3 --use_fast_math -I"$OPTIX_SDK/include" -o raycast_programs.ptx raycast_programs.cu
"$NVCC" -O2 -shared -Xcompiler -fPIC -std=c++17 -arch="$GPU_ARCH" -I"$OPTIX_SDK/include" \
    -o libraycast.so raycast_host.cu -ldl
echo "built $(pwd)/libraycast.so and raycast_programs.ptx ($(grep -m1 '^\.version' raycast_programs.ptx))"
