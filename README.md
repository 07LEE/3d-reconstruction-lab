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
- `train`: train Gaussians with `3dgs`, `planargs`, `2dgs`, `scaffoldgs` or `mipsplatting`
- `sugar`, `milo`, `tsdf`: extract a mesh
- `grouping`: segment objects
- `eval`: compare a mesh with a LiDAR scan
- `nvs`: score held-out views (PSNR, SSIM, LPIPS)
- `outputs`: list generated files

## Settings

- `SCENE_NAME`: scene to use without `--dataset` (default: the most recently modified folder in `data/`)
- `GS_EVAL_MODE`: hold out views for `nvs` (default `false`)

## Documentation

- [Pipeline architecture](docs/pipeline_architecture.md)
- [Environments](docs/environments.md) and [GPU support](docs/gpu_support.md)
- [Decision records](docs/adr/)
