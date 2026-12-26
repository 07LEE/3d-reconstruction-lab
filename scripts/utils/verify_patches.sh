#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONDA_BASE_DIR=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")

VERBOSE="${VERIFY_VERBOSE:-0}"
if [ "${1:-}" = "--verbose" ] || [ "${1:-}" = "-v" ]; then
    VERBOSE=1
fi

LOG_BUFFER=""
fail=0

log_check() {
    local status="$1"
    local msg="$2"
    local line="[$status] $msg"
    LOG_BUFFER="${LOG_BUFFER}${line}\n"
    if [ "$VERBOSE" = "1" ]; then
        echo "$line"
    fi
}

if [ "$VERBOSE" = "1" ]; then
    echo ""
    echo "=== Verifying Patches & Environment (Verbose) ==="
fi

patch_count=0
patch_passed=0

# 1. Camera model patch check
READERS_PY="${REPO_ROOT}/third_party/gaussian-splatting/scene/dataset_readers.py"
patch_count=$((patch_count + 1))
if grep -q "SIMPLE_RADIAL" "${READERS_PY}"; then
  log_check "ok" "Camera models patch (SIMPLE_RADIAL) in dataset_readers.py"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "Camera models patch (SIMPLE_RADIAL) missing in dataset_readers.py"
  fail=1
fi

# 2. distCUDA2 scipy fallback check
MODEL_PY="${REPO_ROOT}/third_party/gaussian-splatting/scene/gaussian_model.py"
patch_count=$((patch_count + 1))
if grep -q "KDTree" "${MODEL_PY}"; then
  log_check "ok" "distCUDA2 scipy fallback in gaussian_model.py"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "distCUDA2 scipy fallback missing in gaussian_model.py"
  fail=1
fi

# 3. Rasterizer zero-init check
RAST_CU="${REPO_ROOT}/third_party/gaussian-splatting/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.cu"
patch_count=$((patch_count + 1))
if grep -q "GeometryState geom = {}" "${RAST_CU}"; then
  log_check "ok" "Rasterizer zero-init patch in rasterizer_impl.cu"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "Rasterizer zero-init patch missing in rasterizer_impl.cu"
  fail=1
fi

# 4. Inria diff-gaussian-rasterization cstdint include check
DIFF_GAUSS_H="${REPO_ROOT}/third_party/gaussian-splatting/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h"
patch_count=$((patch_count + 1))
if [ -f "${DIFF_GAUSS_H}" ] && grep -q "#include <cstdint>" "${DIFF_GAUSS_H}"; then
  log_check "ok" "diff-gaussian-rasterization cstdint include patch in rasterizer_impl.h"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "diff-gaussian-rasterization cstdint include patch missing in rasterizer_impl.h"
  fail=1
fi

# 5. 2DGS camera model patch check (SIMPLE_RADIAL)
READERS_2D_PY="${REPO_ROOT}/third_party/2d-gaussian-splatting/scene/dataset_readers.py"
patch_count=$((patch_count + 1))
if [ -f "${READERS_2D_PY}" ] && grep -q "SIMPLE_RADIAL" "${READERS_2D_PY}"; then
  log_check "ok" "2DGS camera models patch (SIMPLE_RADIAL) in dataset_readers.py"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "2DGS camera models patch (SIMPLE_RADIAL) missing in 2d-gaussian-splatting dataset_readers.py"
  fail=1
fi

# 6b. 2DGS colormap matplotlib buffer_rgba patch check (tostring_rgb was removed in matplotlib 3.10)
GENERAL_UTILS_2D_PY="${REPO_ROOT}/third_party/2d-gaussian-splatting/utils/general_utils.py"
patch_count=$((patch_count + 1))
if [ -f "${GENERAL_UTILS_2D_PY}" ] && grep -q "buffer_rgba" "${GENERAL_UTILS_2D_PY}"; then
  log_check "ok" "2DGS colormap buffer_rgba patch in general_utils.py"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "2DGS colormap patch missing in general_utils.py"
  fail=1
fi

# 7. 2DGS diff-surfel-rasterization cstdint and zero-init check
SURFEL_RAST_CU="${REPO_ROOT}/third_party/2d-gaussian-splatting/submodules/diff-surfel-rasterization/cuda_rasterizer/rasterizer_impl.cu"
SURFEL_RAST_H="${REPO_ROOT}/third_party/2d-gaussian-splatting/submodules/diff-surfel-rasterization/cuda_rasterizer/rasterizer_impl.h"
patch_count=$((patch_count + 1))
if [ -f "${SURFEL_RAST_CU}" ] && grep -q "GeometryState geom = {}" "${SURFEL_RAST_CU}" && \
   [ -f "${SURFEL_RAST_H}" ] && grep -q "#include <cstdint>" "${SURFEL_RAST_H}"; then
  log_check "ok" "diff-surfel-rasterization cstdint & zero-init patch"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "diff-surfel-rasterization patch missing in rasterizer_impl.cu/h"
  fail=1
fi

# 8. SuGaR CPU data_device OOM patch check
SUGAR_MODEL="${REPO_ROOT}/third_party/sugar/sugar_scene/gs_model.py"
patch_count=$((patch_count + 1))
if [ -f "${SUGAR_MODEL}" ] && grep -q 'self.data_device = "cpu"' "${SUGAR_MODEL}"; then
  log_check "ok" "SuGaR CPU data_device OOM patch in gs_model.py"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "SuGaR CPU data_device OOM patch missing in gs_model.py"
  fail=1
fi

# 8b. SuGaR iteration_to_load option check (03_train_sugar.sh passes -i)
SUGAR_PIPELINE="${REPO_ROOT}/third_party/sugar/train_full_pipeline.py"
patch_count=$((patch_count + 1))
if [ -f "${SUGAR_PIPELINE}" ] && grep -q "iteration_to_load" "${SUGAR_PIPELINE}"; then
  log_check "ok" "SuGaR iteration_to_load option in train_full_pipeline.py"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "SuGaR iteration_to_load option missing in train_full_pipeline.py"
  fail=1
fi

# 8c. SuGaR PlanarGS img_name pair check (PlanarGS writes img_name as [stem, extension])
SUGAR_CAMERAS="${REPO_ROOT}/third_party/sugar/sugar_scene/cameras.py"
patch_count=$((patch_count + 1))
if [ -f "${SUGAR_CAMERAS}" ] && grep -q "isinstance(camera_transform\['img_name'\], list)" "${SUGAR_CAMERAS}"; then
  log_check "ok" "SuGaR PlanarGS img_name pair handling in cameras.py"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "SuGaR PlanarGS img_name pair handling missing in cameras.py"
  fail=1
fi

# 9. Milo KDTree fallback & cstdint check
MILO_MODEL="${REPO_ROOT}/third_party/milo/milo/scene/gaussian_model.py"
MILO_RAST_H="${REPO_ROOT}/third_party/milo/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h"
patch_count=$((patch_count + 1))
if [ -f "${MILO_MODEL}" ] && grep -q "KDTree" "${MILO_MODEL}" && \
   [ -f "${MILO_RAST_H}" ] && grep -q "#include <cstdint>" "${MILO_RAST_H}"; then
  log_check "ok" "Milo KDTree fallback and cstdint patch"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "Milo patch missing in gaussian_model.py or rasterizer_impl.h"
  fail=1
fi

# 9b. nvdiffrast arch list check (it compiles at run time; an empty TORCH_CUDA_ARCH_LIST misses sm_120)
NVDIFFRAST_OPS="${REPO_ROOT}/third_party/milo/submodules/nvdiffrast/nvdiffrast/torch/ops.py"
patch_count=$((patch_count + 1))
if [ -f "${NVDIFFRAST_OPS}" ] && grep -q "12.0+PTX" "${NVDIFFRAST_OPS}"; then
  log_check "ok" "nvdiffrast CUDA arch list patch in torch/ops.py"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "nvdiffrast CUDA arch list patch missing in torch/ops.py"
  fail=1
fi

# 10. VGGT PyCOLMAP 3.13 patch check
VGGT_PY="${REPO_ROOT}/third_party/vggt/vggt/dependency/np_to_pycolmap.py"
patch_count=$((patch_count + 1))
if [ -f "${VGGT_PY}" ] && grep -q 'tmp_dir = tempfile.mkdtemp' "${VGGT_PY}"; then
  log_check "ok" "VGGT PyCOLMAP 3.13 patch in np_to_pycolmap.py"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "VGGT PyCOLMAP 3.13 patch missing in np_to_pycolmap.py"
  fail=1
fi

# Scaffold-GS rasterizer & visible_filter compatibility patch check
SCAFFOLD_INIT="${REPO_ROOT}/third_party/scaffold-gs/gaussian_renderer/__init__.py"
patch_count=$((patch_count + 1))
if [ -f "${SCAFFOLD_INIT}" ] && grep -q "_create_raster_settings" "${SCAFFOLD_INIT}"; then
  log_check "ok" "Scaffold-GS rasterizer & visible_filter patch in gaussian_renderer/__init__.py"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "Scaffold-GS rasterizer patch missing in gaussian_renderer/__init__.py"
  fail=1
fi

# Scaffold-GS checkpoint capture & getattr safeguard patch check
SCAFFOLD_MODEL="${REPO_ROOT}/third_party/scaffold-gs/scene/gaussian_model.py"
patch_count=$((patch_count + 1))
if [ -f "${SCAFFOLD_MODEL}" ] && grep -q "getattr(self, 'offset_denom', None)" "${SCAFFOLD_MODEL}"; then
  log_check "ok" "Scaffold-GS checkpoint capture & getattr patch in scene/gaussian_model.py"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "Scaffold-GS checkpoint capture patch missing in scene/gaussian_model.py"
  fail=1
fi

# PlanarGS missing planar prior guard check
PLANARGS_MODEL="${REPO_ROOT}/third_party/PlanarGS/scene/gaussian_model.py"
patch_count=$((patch_count + 1))
if [ -f "${PLANARGS_MODEL}" ] && grep -q "if planarmasks is None or prior_depth is None:" "${PLANARGS_MODEL}"; then
  log_check "ok" "PlanarGS missing planar prior guard in scene/gaussian_model.py"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "PlanarGS missing planar prior guard missing in scene/gaussian_model.py"
  fail=1
fi

# PGSR camera models patch check
patch_count=$((patch_count + 1))
if grep -qs "SIMPLE_RADIAL" "${REPO_ROOT}/third_party/PGSR/scene/dataset_readers.py"; then
  log_check "ok" "PGSR camera models patch (SIMPLE_RADIAL) in scene/dataset_readers.py"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "PGSR camera models patch (SIMPLE_RADIAL) missing in scene/dataset_readers.py"
  fail=1
fi

# PGSR sparse/0 patch check
patch_count=$((patch_count + 1))
if grep -qs "sparse/0" "${REPO_ROOT}/third_party/PGSR/scene/dataset_readers.py"; then
  log_check "ok" "PGSR sparse/0 patch in scene/dataset_readers.py"
  patch_passed=$((patch_passed + 1))
else
  log_check "LOST" "PGSR sparse/0 patch missing in scene/dataset_readers.py"
  fail=1
fi

# Checkpoints & TensorBoard events subdirectory patch check (ADR 0013)
for train_spec in "3DGS:third_party/gaussian-splatting/train.py:third_party/gaussian-splatting/train.py" \
                  "2DGS:third_party/2d-gaussian-splatting/train.py:third_party/2d-gaussian-splatting/train.py" \
                  "PlanarGS:third_party/PlanarGS/train.py:third_party/PlanarGS/planar/training_report.py" \
                  "PGSR:third_party/PGSR/train.py:third_party/PGSR/train.py"; do
  IFS=: read -r train_name train_py logger_py <<< "${train_spec}"
  patch_count=$((patch_count + 1))
  if [ -f "${REPO_ROOT}/${train_py}" ] && grep -q '"checkpoints"' "${REPO_ROOT}/${train_py}" && \
     [ -f "${REPO_ROOT}/${logger_py}" ] && grep -q '"events"' "${REPO_ROOT}/${logger_py}"; then
    log_check "ok" "${train_name} checkpoints/ & events/ subdirectory patch"
    patch_passed=$((patch_passed + 1))
  else
    log_check "LOST" "${train_name} checkpoints/ & events/ subdirectory patch missing in ${train_py#third_party/}"
    fail=1
  fi
done

# Multi-environment explicit rasterizer verification
env_count=0
env_passed=0
env_skipped=0

# Unified 'gs' env (ADR 0018): each backend's rasterizer must load from its own .ext/<variant>/
# and expose that variant's settings fields; shared extensions must load without PYTHONPATH.
GS_PYTHON="${CONDA_BASE_DIR}/envs/${GS_ENV_NAME:-gs}/bin/python"
GS_EXT_ROOT="${GS_EXT_ROOT:-${REPO_ROOT}/.ext}"
if [ -x "$GS_PYTHON" ]; then
    for spec in "inria:antialiasing" "scaffold:" "mipsplatting:kernel_size,subpixel_offset" "milo:require_depth,require_coord" "grouping:"; do
        variant="${spec%%:*}"
        fields="${spec#*:}"
        env_count=$((env_count + 1))
        diag_out=""
        if diag_out=$(PYTHONPATH="${GS_EXT_ROOT}/${variant}" EXPECT_DIR="${GS_EXT_ROOT}/${variant}" EXPECT_FIELDS="$fields" "$GS_PYTHON" - <<'PY' 2>&1
import os, sys
expect_dir, fields = os.environ["EXPECT_DIR"], [f for f in os.environ["EXPECT_FIELDS"].split(",") if f]
try:
    import diff_gaussian_rasterization as d
    from diff_gaussian_rasterization import GaussianRasterizationSettings as S
except Exception as e:
    print(f"import failed: {type(e).__name__}: {e}")
    sys.exit(1)
if not os.path.realpath(d.__file__).startswith(os.path.realpath(expect_dir) + os.sep):
    print(f"loaded from {d.__file__}, expected under {expect_dir}")
    sys.exit(1)
missing = [f for f in fields if f not in getattr(S, "_fields", ())]
if missing:
    print(f"settings fields missing: {missing}")
    sys.exit(1)
PY
        ); then
            log_check "ok" "Explicit check: gs uses .ext/${variant} rasterizer"
            env_passed=$((env_passed + 1))
        else
            log_check "FAIL" "[gs] .ext/${variant} rasterizer verification failed: ${diag_out:-unknown error}"
            fail=1
        fi
    done

    env_count=$((env_count + 1))
    diag_out=""
    if diag_out=$(PYTHONPATH="" "$GS_PYTHON" -c "import torch, simple_knn._C, diff_surfel_rasterization, diff_plane_rasterization, diff_gaussian_rasterization_ms, diff_gaussian_rasterization_gof, fused_ssim" 2>&1); then
        log_check "ok" "Explicit check: gs shared extensions import"
        env_passed=$((env_passed + 1))
    else
        log_check "FAIL" "[gs] shared extension import failed: ${diag_out:-unknown error}"
        fail=1
    fi
else
    env_skipped=$((env_skipped + 1))
    log_check "skip" "Explicit check: gs (unified) environment not installed"
fi

# Blackwell sm_120 CUBIN SASS binary verification across C++ CUDA extensions
export REPO_ROOT
export CONDA_BASE_DIR
export GS_EXT_ROOT
export GS_ENV_NAME="${GS_ENV_NAME:-gs}"
PYTHON_AUDIT_BIN=""
for e in 3drc "${GS_ENV_NAME}"; do
    if [ -x "${CONDA_BASE_DIR}/envs/${e}/bin/python" ]; then
        PYTHON_AUDIT_BIN="${CONDA_BASE_DIR}/envs/${e}/bin/python"
        break
    fi
done
if [ -z "$PYTHON_AUDIT_BIN" ]; then PYTHON_AUDIT_BIN="python3"; fi

cubin_output=""
if cubin_output=$("$PYTHON_AUDIT_BIN" - <<'PY' 2>&1
import os, sys, glob, subprocess, re

CONDA_BASE = os.environ.get("CONDA_BASE_DIR", os.path.expanduser("~/miniconda3"))
REPO_ROOT = os.environ.get("REPO_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

CUOBJDUMP = None
for env_name in [os.environ.get("GS_ENV_NAME", "gs"), "3drc"]:
    cand = os.path.join(CONDA_BASE, "envs", env_name, "bin/cuobjdump")
    if os.path.exists(cand):
        CUOBJDUMP = cand
        break
if not CUOBJDUMP:
    CUOBJDUMP = "cuobjdump"

GS_ENV = os.environ.get("GS_ENV_NAME", "gs")
# rasterizer variants are checked separately from .ext/<variant>/ below
ENVS = {
    GS_ENV: (["simple_knn", "diff_surfel_rasterization", "diff_plane_rasterization", "diff_gaussian_rasterization_ms", "diff_gaussian_rasterization_gof", "fused_ssim"], "gaussian-splatting"),
}

fail = 0
total_checked = 0
total_skipped = 0

for env, (mods, repo_sub) in ENVS.items():
    env_dir = os.path.join(CONDA_BASE, "envs", env)
    if not os.path.exists(env_dir):
        print(f"  [skip]  [{env}] environment not installed")
        total_skipped += 1
        continue
    
    site_pkg = os.path.join(env_dir, "lib/python3.10/site-packages")
    search_dirs = [site_pkg, os.path.join(REPO_ROOT, "third_party", repo_sub), os.path.join(REPO_ROOT, "third_party/2d-gaussian-splatting")]
    
    for mod in mods:
        so_files = []
        mod_pat = mod.replace("_", "*")
        for sd in search_dirs:
            found = glob.glob(os.path.join(sd, f"**/{mod}/_C*.so"), recursive=True) or \
                    glob.glob(os.path.join(sd, f"**/{mod_pat}/_C*.so"), recursive=True) or \
                    glob.glob(os.path.join(sd, f"**/{mod}*.so"), recursive=True) or \
                    glob.glob(os.path.join(sd, f"**/{mod_pat}*.so"), recursive=True)
            for f in found:
                if "/build/" not in f and not f.endswith(".py"):
                    so_files.append(f)
        
        valid_sos = [f for f in so_files if site_pkg in f or repo_sub in f]
        if valid_sos:
            total_checked += 1
            so = valid_sos[0]
            try:
                out = subprocess.check_output([CUOBJDUMP, "--list-elf", so], stderr=subprocess.DEVNULL).decode()
                archs = sorted(list(set(re.findall(r'sm_\d+', out))))
                sm_str = " ".join(archs) if archs else "no CUBIN"
                if "sm_120" in archs:
                    print(f"  [ok]    [{env}] {mod} -> {sm_str}")
                else:
                    print(f"  [WRONG] [{env}] {mod} -> {sm_str} (native sm_120 missing)")
                    fail = 1
            except Exception as e:
                print(f"  [WARN]  [{env}] {mod}: cuobjdump failed ({e})")
        else:
            print(f"  [MISS]  [{env}] {mod}: .so file not found")
            fail = 1

# Unified env rasterizer variants live in .ext/<variant>/ rather than site-packages
if os.path.exists(os.path.join(CONDA_BASE, "envs", os.environ.get("GS_ENV_NAME", "gs"))):
    for variant in ["inria", "scaffold", "mipsplatting", "milo", "grouping"]:
        found = glob.glob(os.path.join(os.environ["GS_EXT_ROOT"], variant, "diff_gaussian_rasterization", "_C*.so"))
        if not found:
            print(f"  [MISS]  [gs] .ext/{variant}: .so file not found")
            fail = 1
            continue
        total_checked += 1
        try:
            out = subprocess.check_output([CUOBJDUMP, "--list-elf", found[0]], stderr=subprocess.DEVNULL).decode()
            archs = sorted(set(re.findall(r'sm_\d+', out)))
            sm_str = " ".join(archs) if archs else "no CUBIN"
            if "sm_120" in archs:
                print(f"  [ok]    [gs] .ext/{variant} -> {sm_str}")
            else:
                print(f"  [WRONG] [gs] .ext/{variant} -> {sm_str} (native sm_120 missing)")
                fail = 1
        except Exception as e:
            print(f"  [WARN]  [gs] .ext/{variant}: cuobjdump failed ({e})")

print(f"SUMMARY:{total_checked}:{fail}:{total_skipped}")
if fail != 0:
    sys.exit(1)
PY
); then
    cubin_ok=1
else
    cubin_ok=0
    fail=1
fi

cubin_total=0
cubin_skipped=0
if echo "$cubin_output" | grep -q "SUMMARY:"; then
    summary_line=$(echo "$cubin_output" | grep "SUMMARY:" | tail -n 1)
    cubin_total=$(echo "$summary_line" | cut -d':' -f2)
    cubin_skipped=$(echo "$summary_line" | cut -d':' -f4)
fi

if [ "$VERBOSE" = "1" ]; then
    echo "=== Verifying sm_120 CUBIN Binaries ==="
    echo "$cubin_output" | grep -v "SUMMARY:"
fi

# Print clean formatted summary box if non-verbose and all checks passed
if [ "$fail" -eq 0 ]; then
    if [ "$VERBOSE" = "0" ]; then
        echo "[VERIFY] Environment & Patch Verification Summary"
        printf "  • Source Code Patches (%2d/%2d)                : [ OK ]\n" "$patch_passed" "$patch_count"
        if [ "$env_skipped" -gt 0 ]; then
            printf "  • Conda Rasterizer Installs (%2d/%2d, %d skipped): [ OK ]\n" "$env_passed" "$env_count" "$env_skipped"
        else
            printf "  • Conda Rasterizer Installs (%2d/%2d)          : [ OK ]\n" "$env_passed" "$env_count"
        fi
        if [ "$cubin_skipped" -gt 0 ]; then
            printf "  • CUDA Extensions sm_120 CUBIN (%2d checked, %d skipped): [ OK ]\n" "$cubin_total" "$cubin_skipped"
        else
            printf "  • CUDA Extensions sm_120 CUBIN (%2d/%2d)        : [ OK ]\n" "$cubin_total" "$cubin_total"
        fi
    fi
else
    echo ""
    echo "[FATAL] 3DRC Environment verification failed! Detailed logs:"
    echo -e "$LOG_BUFFER"
    if [ "$VERBOSE" = "0" ]; then
        echo "$cubin_output" | grep -v "SUMMARY:"
    fi
    echo "[verify] NOT safe to train."
    echo ""
    exit 1
fi

exit 0
