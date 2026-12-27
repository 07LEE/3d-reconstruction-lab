# 3D Reconstruction Lab

3DRC turns photos or video frames of a scene into a 3D model and measures how good it is, so that different reconstruction methods can be compared on the same input.

It needs Linux, Conda and an NVIDIA GPU with 16GB VRAM or more and a driver that supports CUDA 13.2.

## Quick start

```bash
./scripts/00_setup_environment.sh
./scripts/utils/verify_patches.sh
./scripts/run_3drc.sh pipeline --dataset data/<scene_name> --method hloc --train 2dgs --mesh tsdf
./scripts/run_3drc.sh results
```

Put the images in `data/<scene_name>/raw_images/` before running the pipeline.

- `00_setup_environment.sh`: build the environments, once
- `verify_patches.sh`: check the build, once
- `pipeline`: camera poses, training, mesh and mesh evaluation in one run
- `results`: write one comparison report to `outputs/results_summary.md`

Single steps run the same way, and `<command> --help` lists their options.

- `sfm`: estimate camera poses with `hloc`, `sfm` (COLMAP), `vggt` or `fastmap`
- `train`: train Gaussians with `3dgs`, `planargs`, `2dgs`, `scaffoldgs`, `mipsplatting` or `pgsr`
- `sugar`, `milo`, `tsdf`: extract a mesh
- `grouping`: segment objects
- `eval`: compare a mesh with a LiDAR scan
- `nvs`: score held-out views (PSNR, SSIM, LPIPS)
- `outputs`: list generated files

## Docker

It needs Docker with the NVIDIA Container Toolkit. The image copies `third_party/` from the host, so fetch the submodules before building.

```bash
git submodule update --init --recursive
docker compose build
docker compose run --rm 3drc pipeline --dataset data/<scene_name> --method hloc --train 2dgs --mesh tsdf
```

## Settings

- `SCENE_NAME`: scene to use without `--dataset` (default: the most recently modified folder in `data/`, not counting `data/test/`)
- `GS_EVAL_MODE`: hold out views for `nvs` (default `false`)
- `RUN_NAME`: keep this run's results in `outputs/runs/<name>/`, so that another run with other settings does not overwrite them
- `GS_ITERATIONS`, `DOWNSAMPLE_RATE`: training length and image downscale (default `30000`, `4`)

## Submodules

| Submodule | Commit | Last update |
| --- | --- | --- |
| [2d-gaussian-splatting](https://github.com/hbb1/2d-gaussian-splatting) | `f3e3b9f` | 2026-08-25 |
| [fastmap](https://github.com/pals-ttic/fastmap) | `dafd165` | 2026-03-13 |
| [gaussian-grouping](https://github.com/lkeab/gaussian-grouping) | `0ab60af` | 2024-07-04 |
| [gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) | `54c035f` | 2024-10-30 |
| [hloc](https://github.com/cvg/Hierarchical-Localization) | `c13273b` | 2025-12-10 |
| [milo](https://github.com/Anttwo/MILo) | `0c38aa6` | 2026-04-03 |
| [mip-splatting](https://github.com/autonomousvision/mip-splatting) | `dda02ab` | 2024-12-17 |
| [PlanarGS](https://github.com/SJTU-ViSYS-team/PlanarGS) | `a68f220` | 2026-04-25 |
| [PGSR](https://github.com/zju3dv/PGSR) | `de24f1a` | 2024-12-25 |
| [scaffold-gs](https://github.com/city-super/scaffold-gs) | `59c833b` | 2024-09-26 |
| [sugar](https://github.com/Anttwo/SuGaR) | `7c10c4a` | 2024-09-24 |
| [vggt](https://github.com/facebookresearch/vggt) | `a288dd0` | 2026-05-18 |

## Documentation

- [Pipeline architecture](docs/pipeline_architecture.md)
- [Environments](docs/environments.md) and [GPU support](docs/gpu_support.md)
- [Decision records](docs/adr/)
