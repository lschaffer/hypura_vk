#!/usr/bin/env bash
# Bootstrap a fresh Ubuntu 24.04 GPU box (RunPod, Vast.ai, ...) for Hypura:
# installs build deps + Rust, checks the GPU backend, builds release.
#
#   bash scripts/linux_setup.sh                          # Vulkan (default)
#   HYPURA_GPU_BACKEND=cuda bash scripts/linux_setup.sh  # CUDA (NVIDIA, incl. MIG)
#
# Vulkan in containers: set NVIDIA_DRIVER_CAPABILITIES=all on the pod/instance,
# otherwise the NVIDIA Vulkan driver is not mounted and only llvmpipe is visible.
# CUDA: uses the toolkit in /usr/local/cuda (RunPod "devel" images ship one);
# installs cuda-toolkit-12-8 from NVIDIA's apt repo if nvcc is missing.
set -euo pipefail

SUDO=""
[ "$(id -u)" -ne 0 ] && SUDO="sudo"
export DEBIAN_FRONTEND=noninteractive
BACKEND=$(echo "${HYPURA_GPU_BACKEND:-vulkan}" | tr '[:upper:]' '[:lower:]')
export HYPURA_GPU_BACKEND=$BACKEND

echo "== apt packages ($BACKEND)"
$SUDO apt-get update -qq
pkgs="build-essential cmake ninja-build pkg-config git curl libclang-dev"
[ "$BACKEND" = "vulkan" ] && pkgs="$pkgs libvulkan-dev glslc spirv-headers vulkan-tools"
# shellcheck disable=SC2086
$SUDO apt-get install -y -qq $pkgs >/dev/null

echo "== Rust"
if ! command -v cargo >/dev/null && [ ! -x "$HOME/.cargo/bin/cargo" ]; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
# shellcheck disable=SC1091
. "$HOME/.cargo/env"
cargo --version

if [ "$BACKEND" = "cuda" ]; then
    echo "== CUDA toolkit"
    if [ ! -x /usr/local/cuda/bin/nvcc ] && ! command -v nvcc >/dev/null; then
        . /etc/os-release
        repo="ubuntu${VERSION_ID//./}"
        curl -sSfL -o /tmp/cuda-keyring.deb \
            "https://developer.download.nvidia.com/compute/cuda/repos/${repo}/x86_64/cuda-keyring_1.1-1_all.deb"
        $SUDO dpkg -i /tmp/cuda-keyring.deb >/dev/null
        $SUDO apt-get update -qq
        $SUDO apt-get install -y -qq cuda-toolkit-12-8 >/dev/null
    fi
    export PATH="/usr/local/cuda/bin:$PATH"
    nvcc --version | tail -1
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || \
        echo "WARNING: nvidia-smi failed; is a GPU attached?"
elif [ "$BACKEND" = "vulkan" ]; then
    echo "== NVIDIA Vulkan ICD"
    # Some container runtimes mount the NVIDIA libraries but not the ICD manifest.
    if [ ! -e /usr/share/vulkan/icd.d/nvidia_icd.json ] && [ ! -e /etc/vulkan/icd.d/nvidia_icd.json ]; then
        lib=$(ldconfig -p | awk '/libGLX_nvidia\.so\.0/ {print $NF; exit}')
        if [ -n "$lib" ]; then
            $SUDO mkdir -p /etc/vulkan/icd.d
            printf '{"file_format_version":"1.0.0","ICD":{"library_path":"%s","api_version":"1.3"}}\n' "$lib" \
                | $SUDO tee /etc/vulkan/icd.d/nvidia_icd.json >/dev/null
            echo "wrote /etc/vulkan/icd.d/nvidia_icd.json -> $lib"
        fi
    fi
    vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|deviceType' || true
    if ! vulkaninfo --summary 2>/dev/null | grep -q 'PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\|PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU'; then
        echo "WARNING: Vulkan sees no GPU (only CPU/llvmpipe). Check NVIDIA_DRIVER_CAPABILITIES=all;"
        echo "         MIG slices may not expose Vulkan at all (use HYPURA_GPU_BACKEND=cuda)."
        echo "         Building anyway (CPU-only)."
    fi
else
    echo "HYPURA_GPU_BACKEND=$BACKEND: expected vulkan or cuda" >&2
    exit 1
fi

echo "== build"
cd "$(dirname "$0")/.."
git submodule update --init --recursive
# Vulkan shader / CUDA kernel sources are memory-hungry to compile: ~2-3 GB per job.
# Containers report the host's RAM and CPUs in /proc/meminfo and nproc (a RunPod
# pod showed 1 TB / 256 CPUs with a 31 GB / 6.8-CPU cgroup limit), so prefer the
# cgroup v2 limits when set.
mem_bytes=$(awk '/MemTotal/ {print $2 * 1024}' /proc/meminfo)
cg_mem=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
[ "$cg_mem" != "max" ] && [ "$cg_mem" -lt "$mem_bytes" ] && mem_bytes=$cg_mem
cpus=$(nproc)
read -r cg_quota cg_period < /sys/fs/cgroup/cpu.max 2>/dev/null || cg_quota=max
if [ "${cg_quota:-max}" != "max" ]; then
    cg_cpus=$(( (cg_quota + cg_period - 1) / cg_period ))
    [ "$cg_cpus" -lt "$cpus" ] && cpus=$cg_cpus
fi
jobs=$(( mem_bytes / (3 * 1024 * 1024 * 1024) )); [ "$jobs" -lt 1 ] && jobs=1
[ "$jobs" -gt "$cpus" ] && jobs=$cpus
echo "build jobs: $jobs (cpus=$cpus, mem=$(( mem_bytes / 1073741824 )) GiB)"
CMAKE_BUILD_PARALLEL_LEVEL=$jobs cargo build --release -j "$jobs"

echo
echo "Done ($BACKEND): $(pwd)/target/release/hypura"
echo "Next: ./target/release/hypura profile"
