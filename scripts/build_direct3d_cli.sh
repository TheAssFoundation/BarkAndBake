#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
# Build the separate ROCm trellis-cli that the experimental Direct3D-V3 backend uses.
# The v0.8.1 and Surface Detail runtimes are not touched.
set -euo pipefail

commit=6b9d57fb556641497e5b1e09a4b6b021e9c551c5   # trellis.cpp v0.9.1
repository="${BARK_DIRECT3D_REPOSITORY:-https://github.com/pwilkin/trellis.cpp}"
source_dir="${BARK_DIRECT3D_SOURCE:-${XDG_CACHE_HOME:-$HOME/.cache}/bark-and-bake/trellis.cpp-${commit:0:12}}"
prefix="${BARK_DIRECT3D_PREFIX:-$HOME/.local/opt/bark-and-bake-native-rocm-v0.9.1-direct3d}"
rocm="${ROCM_PATH:-/opt/rocm}"
arch="${BARK_HIP_ARCH:-gfx1201}"
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
patch_file="$here/patches/trellis-v0.9.1-direct3d-report.patch"

if [[ "${1:-}" == "--help" ]]; then
    printf '%s\n' \
        'Builds trellis.cpp v0.9.1 with ROCm for the Direct3D-V3 backend and installs it for Bark & Bake.' \
        'Needs git, cmake, ninja and a ROCm install. Downloads the runtime source from GitHub once.' \
        '' \
        "  BARK_DIRECT3D_PREFIX   install folder (default: $prefix)" \
        "  BARK_DIRECT3D_SOURCE   source and build folder (default: $source_dir)" \
        "  ROCM_PATH              ROCm install (default: $rocm)" \
        "  BARK_HIP_ARCH          GPU target (default: $arch, RX 9070 XT)" \
        '  BARK_DIRECT3D_NO_PATCH=1   build the unmodified runtime, without the patch-scale report' \
        '  BARK_DIRECT3D_CMAKE_ARGS   replace the ROCm CMake options'
    exit 0
fi
for tool in git cmake ninja; do
    command -v "$tool" >/dev/null || { printf 'Missing %s. Install it and run this again.\n' "$tool" >&2; exit 1; }
done
if [[ -n "${BARK_DIRECT3D_CMAKE_ARGS:-}" ]]; then
    read -r -a backend_args <<<"$BARK_DIRECT3D_CMAKE_ARGS"
else
    [[ -x "$rocm/llvm/bin/clang++" ]] || { printf 'No ROCm compiler at %s/llvm/bin. Set ROCM_PATH.\n' "$rocm" >&2; exit 1; }
    backend_args=(-DCMAKE_PREFIX_PATH="$rocm" -DCMAKE_C_COMPILER="$rocm/llvm/bin/clang"
                  -DCMAKE_CXX_COMPILER="$rocm/llvm/bin/clang++" -DGGML_HIP=ON
                  -DCMAKE_HIP_ARCHITECTURES="$arch" -DAMDGPU_TARGETS="$arch")
fi

if [[ ! -d "$source_dir/.git" ]]; then
    mkdir -p "$(dirname -- "$source_dir")"
    git clone --no-checkout "$repository" "$source_dir"
fi
git -C "$source_dir" cat-file -e "$commit^{commit}" 2>/dev/null || git -C "$source_dir" fetch origin "$commit"
git -C "$source_dir" checkout --quiet --force --detach "$commit"
git -C "$source_dir" submodule update --init --recursive

patched=false
if [[ "${BARK_DIRECT3D_NO_PATCH:-}" != 1 && -f "$patch_file" ]]; then
    if git -C "$source_dir" apply --check "$patch_file" 2>/dev/null; then
        git -C "$source_dir" apply "$patch_file"
        patched=true
    else
        printf 'The patch-scale report did not apply; building the unmodified runtime.\n' >&2
    fi
fi

# PNG textures only: Bark & Bake checks lossless atlases, as with the v0.8.1 runtime.
cmake -S "$source_dir" -B "$source_dir/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DTRELLIS_WEBP=OFF "${backend_args[@]}"
cmake --build "$source_dir/build" --target trellis-cli

mkdir -p "$prefix"
install -m 755 "$source_dir/build/trellis-cli" "$prefix/trellis-cli"
# The runtime loads ggml from beside the executable.
find "$source_dir/build" -maxdepth 1 -name 'lib*.so*' -exec cp -a {} "$prefix/" \;
usage="$("$prefix/trellis-cli" --help 2>&1 || true)"
for flag in direct3d --texture-mesh --d3d-max-tokens; do
    [[ "$usage" == *"$flag"* ]] || { printf 'The built runtime does not list %s.\n' "$flag" >&2; exit 1; }
done
printf '{"commit": "%s", "patch_scale_report": %s, "backend_options": "%s", "built": "%s"}\n' \
    "$commit" "$patched" "${backend_args[*]}" "$(date --utc +%Y-%m-%dT%H:%M:%SZ)" >"$prefix/build-info.json"
printf 'Installed %s\nRestart Bark & Bake. Direct3D-V3 then appears under Backend.\n' "$prefix/trellis-cli"
