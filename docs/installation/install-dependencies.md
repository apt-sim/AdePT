<!--
SPDX-FileCopyrightText: 2026 CERN
SPDX-License-Identifier: CC-BY-4.0
-->

# Install Dependencies

AdePT requires the following software stack:

- CMake >= 3.25.2
- C/C++ compiler with C++20 support
- CUDA (12+ recommended) for NVIDIA GPUs, or ROCm (7.0+) for AMD GPUs
- Geant4 > 11.0
- VecGeom >= 2.3.0, built with CUDA or HIP support
- G4HepEm >= tag [20261211](https://github.com/Geant4/g4hepem/releases/tag/20261211), built with CUDA or HIP support
- Optional: HepMC3

VecGeom and G4HepEm must be built for the same GPU backend as AdePT (CUDA or HIP).

## Recommended: CVMFS Environment

If CVMFS is available, this is the fastest way to get a compatible stack for NVIDIA GPUs. The view provides CUDA
builds of the dependencies; for AMD GPUs (HIP), build them manually as described below.

```console
source /cvmfs/sft.cern.ch/lcg/views/devAdePT/latest/x86_64-el9-gcc13-opt/setup.sh
```

This requires both the `/cvmfs/sft.cern.ch` and `/cvmfs/projects.cern.ch/` to be available. The latter is only exposed within the CERN network, which contains CUDA itself, as it cannot be published for proprietary reasons.
Therefore, outside of the CERN network, it is recommended to source the environment above and then build the same CUDA version from the LCG view locally.
The current LCG view uses the CUDA version given in [this link](https://gitlab.cern.ch/sft/stacks/lcgcmake/-/blob/master/cmake/toolchain/heptools-devAdePT.cmake?ref_type=heads#L6).
Then, one can proceed to build AdePT itself.

## Manual Dependency Builds (Developer Path)

Use this when you need full control over versions and build options, or to build for AMD GPUs.

### VecGeom

For NVIDIA GPUs (CUDA):

```console
git checkout v2.3.0
cmake -S . -B ./vecgeom-build \
  -DCMAKE_INSTALL_PREFIX=<path_to_vecgeom_installation> \
  -DVECGEOM_DEVICE_BACKEND=CUDA \
  -DVECGEOM_GDML=ON \
  -DCMAKE_CUDA_ARCHITECTURES=<cuda_architecture> \
  -DCMAKE_BUILD_TYPE=Release
cmake --build ./vecgeom-build --target install -- -j6
```

For AMD GPUs (HIP), with the ROCm compiler:

```console
git checkout v2.3.0
cmake -S . -B ./vecgeom-build \
  -DCMAKE_INSTALL_PREFIX=<path_to_vecgeom_installation> \
  -DVECGEOM_DEVICE_BACKEND=HIP \
  -DVECGEOM_GDML=ON \
  -DCMAKE_CXX_COMPILER=amdclang++ \
  -DCMAKE_HIP_COMPILER=amdclang++ \
  -DCMAKE_HIP_ARCHITECTURES=<gfx_target> \
  -DCMAKE_PREFIX_PATH=<path_to_rocm_installation> \
  -DCMAKE_BUILD_TYPE=Release
cmake --build ./vecgeom-build --target install -- -j6
```

Tip: you can set `-DVECGEOM_NAV=<mode>` to tune memory/speed trade-offs.

- Use `-DVECGEOM_NAV=index` when geometry is sufficiently small. It uses more
  memory to build the geometry tree, but is faster at runtime.
- Use `-DVECGEOM_NAV=tuple` for larger geometries or tighter memory budgets. It
  uses less memory, but is slightly slower.


### Geant4

```console
cmake -S . -B ./geant4-build \
  -DCMAKE_INSTALL_PREFIX=<path_to_geant4_installation> \
  -DGEANT4_USE_SYSTEM_EXPAT=OFF \
  -DGEANT4_USE_GDML=ON \
  -DGEANT4_INSTALL_DATA=ON \
  -DGEANT4_USE_USOLIDS=OFF
cmake --build ./geant4-build --target install -- -j6
```

### G4HepEm

Use tag `20261211` or newer: it provides the Woodcock tracking support for production-cut subregions required by
AdePT and is the first tag with HIP support. CMake does not check the date-tag requirement.

```console
git checkout 20261211 # or take the latest master
cmake -S . -B ./g4hepem-build \
  -DCMAKE_INSTALL_PREFIX=<path_to_g4hepem_installation> \
  -DCMAKE_PREFIX_PATH=<path_to_geant4_installation> \
  -DG4HepEm_EARLY_TRACKING_EXIT=ON \
  -DG4HepEm_CUDA_BUILD=ON
cmake --build ./g4hepem-build --target install -- -j6
```

For AMD GPUs, replace `-DG4HepEm_CUDA_BUILD=ON` by `-DG4HepEm_HIP_BUILD=ON` and add the ROCm installation to
`CMAKE_PREFIX_PATH` (`"<path_to_geant4_installation>;<path_to_rocm_installation>"`).

### Optional: HepMC3

```console
cmake -S . -B ./hepmc3-build \
  -DCMAKE_INSTALL_PREFIX=<path_to_hepmc3_installation> \
  -DHEPMC3_ENABLE_ROOTIO=OFF \
  -DHEPMC3_ENABLE_PYTHON=OFF
cmake --build ./hepmc3-build --target install -- -j6
```
