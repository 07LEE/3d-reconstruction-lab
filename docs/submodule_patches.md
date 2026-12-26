---
title: Submodule Patches and Environment Integrity Guide
description: Tracked submodule patches in patches/ and environment verification system details.
category: setup
last_updated: 2026-08-14
---

# Submodule Patches and Environment Integrity Guide

This document details the tracked submodule patches in `patches/` and the environment verification system in `scripts/utils/`.

## Upstream Repository Policy

All submodules in `third_party/` (including `gaussian-splatting`) reference official upstream repositories (e.g., `graphdeco-inria/gaussian-splatting.git`) directly at official release or main commits. Personal fork repositories are not used or referenced. All project-specific bug fixes, feature extensions, and environment compatibility modifications are stored as versioned `.patch` files under `patches/third_party/` and applied automatically during setup.

## Tracked Patches

### Patch Inventory

| Target Submodule | Patch File Path | Fix & Purpose Description |
| --- | --- | --- |
| `gaussian-splatting` | `patches/third_party/gaussian-splatting/0001-colmap-camera-models.patch` | Support for `SIMPLE_RADIAL`, `RADIAL`, and `OPENCV` COLMAP camera models |
| `gaussian-splatting` | `patches/third_party/gaussian-splatting/0002-distcuda2-scipy-fallback.patch` | `scipy.spatial.KDTree` fallback if CUDA nearest-neighbor fails |
| `gaussian-splatting` | `patches/third_party/gaussian-splatting/0003-checkpoints-and-events-subdirs.patch` | `checkpoints/` & `events/` subdirectory isolation (ADR 0013) |
| `diff-gaussian-rasterization` | `patches/third_party/gaussian-splatting/submodules/diff-gaussian-rasterization/0001-zero-init-state-structs.patch` | Zero-initialization of CUDA state structs in `rasterizer_impl.cu` |
| `diff-gaussian-rasterization` | `patches/third_party/gaussian-splatting/submodules/diff-gaussian-rasterization/0002-cstdint-include.patch` | `<cstdint>` header include for GCC 13+ / GCC 14 toolchains |
| `sugar` | `patches/third_party/sugar/0001-sugar-extension-dup-and-cpu-device.patch` | Extension fix, CPU `data_device` VRAM OOM fix, `weights_only=False` PyTorch 2.6+ fix |
| `sugar` | `patches/third_party/sugar/0002-rasterizer-antialiasing-arg.patch` | `antialiasing=False` in `GaussianRasterizationSettings` and tolerance for the extra `invdepths` output of the Inria rasterizer |
| `sugar` | `patches/third_party/sugar/0003-iteration-to-load-option.patch` | `-i/--iteration_to_load` option so `train_full_pipeline.py` loads the 3DGS iteration that `03_train_sugar.sh` passes instead of a fixed 7000 |
| `sugar` | `patches/third_party/sugar/0004-planargs-img-name-pair.patch` | Joins the `[stem, extension]` pair that PlanarGS writes as `img_name` in `cameras.json`, so SuGaR can load a PlanarGS model |
| `milo` | `patches/third_party/milo/0001-cstdint-and-cmake-fixes.patch` | `<cstdint>` includes for GCC 13+ in rasterizers and CMake 4.4 CXX standard / pybind11 tag fixes |
| `milo` | `patches/third_party/milo/0002-cub-max-functor-for-cuda13.patch` | Local max functor in `diff-gaussian-rasterization_ms` instead of `cub::Max`, which CUDA 13 removed |
| `nvdiffrast` | `patches/third_party/milo/submodules/nvdiffrast/0001-arch-list-and-compiled-module.patch` | Keeps `TORCH_CUDA_ARCH_LIST` (default `12.0+PTX`) and returns the compiled plugin module |
| `vggt` | `patches/third_party/vggt/0001-pycolmap-313-compat.patch` | PyCOLMAP 3.13+ API compatibility and temporary directory handling |
| `2d-gaussian-splatting` | `patches/third_party/2d-gaussian-splatting/0001-colmap-camera-models.patch` | Support for `SIMPLE_RADIAL` and `RADIAL` camera models in 2DGS |
| `2d-gaussian-splatting` | `patches/third_party/2d-gaussian-splatting/0002-mesh-utils-bounds-and-empty-fix.patch` | Empty cluster bounds guard in mesh postprocessing |
| `2d-gaussian-splatting` | `patches/third_party/2d-gaussian-splatting/0003-matplotlib-buffer-rgba.patch` | `colormap` reads the canvas with `buffer_rgba` because matplotlib 3.10 removed `tostring_rgb` (crashed at the 7000-iteration report) |
| `2d-gaussian-splatting` | `patches/third_party/2d-gaussian-splatting/0004-checkpoints-and-events-subdirs.patch` | `checkpoints/` & `events/` subdirectory isolation (ADR 0013) |
| `diff-surfel-rasterization` | `patches/third_party/2d-gaussian-splatting/submodules/diff-surfel-rasterization/0001-cstdint-and-zero-init.patch` | `<cstdint>` includes, zero-init structs, and backward SH gradient dimension match |
| `PlanarGS` | `patches/third_party/PlanarGS/0001-checkpoints-and-events-subdirs.patch` | `checkpoints/` & `events/` subdirectory isolation (ADR 0013) |
| `PlanarGS` | `patches/third_party/PlanarGS/0002-skip-views-without-planar-priors.patch` | `plane_initdensify` skips a view whose planar mask or depth prior is missing instead of crashing |
| `scaffold-gs` | `patches/third_party/scaffold-gs/0001-rasterizer-antialiasing-compat.patch` | `antialiasing` kwarg guard and `visible_filter` fallback for dr_aa rasterizer |
| `scaffold-gs` | `patches/third_party/scaffold-gs/0002-checkpoint-capture-and-getattr-fix.patch` | PyTorch 2.6+ `weights_only=False` fix, `[INFO]` CleanStreamFormatter logger, 10/11-element checkpoint tuple compatibility, `checkpoints/` & `events/` subdirectory isolation, and `getattr` guard for deleted `offset_denom` |
| `mip-splatting` | `patches/third_party/mip-splatting/0001-cstdint-and-sm120-compat.patch` | PyTorch 2.6+ `weights_only=False` fix, `checkpoints/` & `events/` subdirectory isolation, and C++ `<cstdint>` headers |

## Utility Scripts

### Integrity Scripts

- `./scripts/utils/apply_patches.sh`: Idempotently applies all tracked `.patch` files to submodules upon repository setup.
- `./scripts/utils/verify_patches.sh`: Audits source code files and active Python environments to verify that all patches are intact.
