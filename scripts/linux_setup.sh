#!/usr/bin/env bash
# Bootstrap a fresh Ubuntu 24.04 GPU box (RunPod, Vast.ai, ...) for Hypura:
# installs build deps + Rust, checks that Vulkan sees a real GPU, builds release.
#
#   bash scripts/linux_setup.sh          # from a clone of the repo
#
# Containers: set NVIDIA_DRIVER_CAPABILITIES=all on the pod/instance, otherwise
# the NVIDIA Vulkan driver is not mounted and only llvmpipe (CPU) is visible.
set -euo pipefail

SUDO=""
[ "$(id -u)" -ne 0 ] && SUDO="sudo"
export DEBIAN_FRONTEND=noninteractive

echo "== apt packages"
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq build-essential cmake ninja-build pkg-config git curl \
    libclang-dev libvulkan-dev glslc spirv-headers vulkan-tools >/dev/null

echo "== Rust"
if ! command -v cargo >/dev/null && [ ! -x "$HOME/.cargo/bin/cargo" ]; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
# shellcheck disable=SC1091
. "$HOME/.cargo/env"
cargo --version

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
    echo "         MIG slices may not expose Vulkan at all. Building anyway (CPU-only)."
fi

echo "== build"
cd "$(dirname "$0")/.."
git submodule update --init --recursive
# The Vulkan shader sources are memory-hungry to compile: ~2 GB per job.
mem_gb=$(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo)
jobs=$(( mem_gb / 3 )); [ "$jobs" -lt 1 ] && jobs=1
[ "$jobs" -gt "$(nproc)" ] && jobs=$(nproc)
CMAKE_BUILD_PARALLEL_LEVEL=$jobs cargo build --release -j "$jobs"

echo
echo "Done: $(pwd)/target/release/hypura"
echo "Next: ./target/release/hypura profile"
