<!--
SPDX-FileCopyrightText: 2026 CERN
SPDX-License-Identifier: CC-BY-4.0
-->

# Build From Source

This page covers the configuration of AdePT itself. First install the dependencies, built for the GPU backend you
target (CUDA or HIP), as described in [Install Dependencies](install-dependencies.md).

## Configure

### NVIDIA GPUs (CUDA)

CUDA is the default backend (`ADEPT_COMPUTE_BACKEND=CUDA`). It needs VecGeom built with `VECGEOM_DEVICE_BACKEND=CUDA`
and G4HepEm built with `G4HepEm_CUDA_BUILD=ON`.

```console
cmake -S . -B ./adept-build \
  -DCMAKE_CUDA_ARCHITECTURES=<cuda_architecture> \
  -DCMAKE_BUILD_TYPE=Release \
  <otherargs>
```

### AMD GPUs (HIP)

The HIP backend uses the ROCm compiler and needs VecGeom built with `VECGEOM_DEVICE_BACKEND=HIP` and G4HepEm built with
`G4HepEm_HIP_BUILD=ON`.

```console
cmake -S . -B ./adept-build \
  -DADEPT_COMPUTE_BACKEND=HIP \
  -DCMAKE_CXX_COMPILER=amdclang++ \
  -DCMAKE_HIP_COMPILER=amdclang++ \
  -DCMAKE_HIP_ARCHITECTURES=<gfx_target> \
  -DCMAKE_BUILD_TYPE=Release \
  <otherargs>
```

See [Running on AMD GPUs](#running-on-amd-gpus-hip) for the required run-time setting.

### Both backends

If not using CVMFS, pass dependency prefixes (for HIP, also the ROCm installation):

```console
-DCMAKE_PREFIX_PATH="<path_to_geant4_installation>;<path_to_vecgeom_installation>;<path_to_g4hepem_installation>;<path_to_hepmc3_installation>"
```

The AdePT library type (static or shared) is taken from Geant4, to avoid mixing static and shared Geant4 libraries.
With shared libraries the device code is linked into `libadept_*_final.so`, which host-only clients link or load.

## Build

```console
cmake --build ./adept-build -- -j6
```

## Important CMake Options

| Option | Default | Description |
| --- | :---: | --- |
| `ADEPT_COMPUTE_BACKEND` | `CUDA` | GPU backend: `CUDA` or `HIP` |
| `ADEPT_USE_EXT_BFIELD` | `OFF` | Use external B field from file via the covfie library. If ON, the constant field values are ignored and only B fields from file are accepted! |
| `ADEPT_USE_SPLIT_KERNELS` | `OFF` | Run split version of the transport kernels |
| `ADEPT_USE_SURF` | `OFF` | Enable surface model navigation on GPU (still in development, unstable for geometries with overlaps) |
| `ADEPT_MIXED_PRECISION` | `OFF` | Use B-field integration and surface model in mixed precision |
| `ADEPT_DEBUG_TRACK` | `0` | Debug tracking level (0=off, >0=on with levels) |
| `ADEPT_ENFORCE_STRICT_FLAGS` | `OFF` | Use strict compiler flags, as also used in CMSSW. Many warnings are promoted to errors using this flag. |
| `ADEPT_BUILD_TESTING` | `OFF` | Build unit and regression tests |
| `ADEPT_BUILD_EXAMPLES` | `OFF` | Build examples |
| `ADEPT_ENABLE_POWER_METER` | `OFF` | Measure CPU (Intel/AMD RAPL) and NVIDIA GPU (NVML) power consumption during the run via the fetched `power_meter` library; the CPU readings require root privileges |
| `ADEPT_ENABLE_NSYS_PROFILING` | `OFF` | Compile CUDA profiler API hooks for transport-loop `nsys` captures. Requires `ADEPT_COMPUTE_BACKEND=CUDA`. |
| `ADEPT_STEPPINGACTION` | `NONE` | SteppingAction mode: `NONE`, `CMS`, `LHCb`, or `ATLAS`. `ATLAS` also builds the VecGeom BVH with `balanced` daughter-AABB subdivision; a set `VECGEOM_BVH_AABB_SUBDIVISION` (`off`, `fast`, `balanced`, `navigation`) takes precedence. |
| `ADEPT_USE_BUILTIN_G4VG` | `ON` | Fetch and build G4VG as part of AdePT (used when Geant4 integration is enabled) |

The public build options are recorded in the generated header `AdePT/AdePTBuildFlags.hh`, which is part of the
installation and included by the AdePT headers themselves. Consumers therefore do not need to pass any of these
options as compile definitions; a definition that disagrees with the installation is rejected with a compile error.

## Running on AMD GPUs (HIP)

Set `GPU_MAX_HW_QUEUES=8` at run time. HIP maps streams onto this many in-order hardware queues (default 4). The
transport creates 10 streams; with too few queues, a stream waiting on an event also stalls the streams sharing its
queue. On an RX 7900 XTX, 8 queues gave 1.25x in the event loop over the default; 10 queues gave no further gain. Each hardware queue reserves its own
scratch memory for the device stack (`/adept/setDeviceStackLimit`), sized for the whole GPU, so device memory use grows
with `GPU_MAX_HW_QUEUES` times the stack limit. AdePT prints a warning when the variable is unset or below 8.

## Optional: Run Tests

```console
ctest --test-dir ./adept-build --output-on-failure
```
