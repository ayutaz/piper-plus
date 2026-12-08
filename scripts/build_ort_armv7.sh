#!/usr/bin/env bash
# Cross-compile the same upstream ORT release used by the other native packages.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
sdk=${1:?Usage: build_ort_armv7.sh SDK_DIRECTORY}
mkdir -p "$sdk"
sdk=$(cd "$sdk" && pwd)
version=$(sed -n 's/.*set(ONNXRUNTIME_VERSION "\([0-9.]*\)").*/\1/p' "$root/cmake/OnnxRuntime.cmake")
# This commit is the peeled upstream v1.20.0 tag, not a moving branch.
test "$version" = 1.20.0
commit=c4fb724e810bb496165b9015c77f402727392933
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

release_fallback_enabled() {
  test "${PIPER_PLUS_ARMV7_RELEASE_FALLBACK:-0}" = 1
}

confirm_pinned_commit_unavailable() {
  local body status
  local -a auth=()
  body="$work/github-commit-response.json"
  # Unauthenticated calls from shared Actions runners are rate limited (403)
  # before the real 404 can be seen. A read-only token only changes the quota;
  # anything other than 404/410 "Not Found" still refuses the fallback.
  if [ -n "${GITHUB_TOKEN:-}" ]; then
    auth=(--header "Authorization: Bearer $GITHUB_TOKEN")
  fi
  status=$(curl --silent --show-error --location --retry 2 \
    --connect-timeout 10 --max-time 45 \
    --header 'Accept: application/vnd.github+json' \
    --header 'User-Agent: piper-plus-armv7-build' \
    ${auth[@]+"${auth[@]}"} \
    --output "$body" --write-out '%{http_code}' \
    "https://api.github.com/repos/microsoft/onnxruntime/commits/$commit" || true)
  case "$status" in
    404|410)
      grep -Eq '"message"[[:space:]]*:[[:space:]]*"Not Found"' "$body"
      ;;
    *)
      echo "Pinned ONNX Runtime commit API check returned HTTP $status; refusing fallback" >&2
      return 1
      ;;
  esac
}

prepare_signed_release_fallback() {
  local archive bundle nupkg extract_dir nuget_dir
  archive="$work/piper-plus-cpp-linux-armv7.tar.gz"
  bundle="$work/piper-plus-cpp-linux-armv7.tar.gz.cosign.bundle"
  nupkg="$work/microsoft.ml.onnxruntime.1.20.0.nupkg"
  extract_dir="$work/release"
  nuget_dir="$work/nuget"

  # This is a recovery path for PR verification only. The release workflow
  # never sets PIPER_PLUS_ARMV7_RELEASE_FALLBACK, so published builds remain
  # source builds from the pinned upstream commit above.
  curl --fail --silent --show-error --location --retry 3 \
    "https://github.com/ayutaz/piper-plus/releases/download/v2.1.0/piper-plus-cpp-linux-armv7.tar.gz" \
    --output "$archive"
  curl --fail --silent --show-error --location --retry 3 \
    "https://github.com/ayutaz/piper-plus/releases/download/v2.1.0/piper-plus-cpp-linux-armv7.tar.gz.cosign.bundle" \
    --output "$bundle"
  printf '%s  %s\n' \
    f042c01dfa5d46521d9fca2aafdb8b9fa7a1accd78b3358b952283adc5760c26 "$archive" \
    | sha256sum --check --strict
  printf '%s  %s\n' \
    f13c3170021f582a8345cdfe2969a8e10587ec4a53c088dd80f0a8d447a08aa4 "$bundle" \
    | sha256sum --check --strict
  cosign verify-blob \
    --rekor-url https://rekor.sigstore.dev \
    --certificate-identity \
      'https://github.com/ayutaz/piper-plus/.github/workflows/cosign-release-artifacts.yml@refs/tags/v2.1.0' \
    --certificate-oidc-issuer https://token.actions.githubusercontent.com \
    --certificate-github-workflow-sha 8b0a1c0b07a42730ddc6a08f8b73cd9f51b1a3b8 \
    --bundle "$bundle" "$archive"

  curl --fail --silent --show-error --location --retry 3 \
    'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.20.0/microsoft.ml.onnxruntime.1.20.0.nupkg' \
    --output "$nupkg"
  printf '%s  %s\n' \
    f12216976b3762ddb49c98c18ed7447553684465a6cef9e02d115707dcaa0daa6c226c7692071e44466a29211c9404e4388996f441cb357d26064cc6cb304321 "$nupkg" \
    | sha512sum --check --strict
  unzip -p "$nupkg" '*.nuspec' > "$work/onnxruntime.nuspec"
  grep -F '<version>1.20.0</version>' "$work/onnxruntime.nuspec"
  grep -F 'commit="c4fb724e810bb496165b9015c77f402727392933"' "$work/onnxruntime.nuspec"

  mkdir -p "$extract_dir" "$nuget_dir"
  tar --extract --gzip --file "$archive" --no-same-owner --directory "$extract_dir" \
    piper-plus/lib/libonnxruntime.so \
    piper-plus/lib/libonnxruntime.so.1 \
    piper-plus/lib/libonnxruntime.so.1.20.0 \
    piper-plus/lib/libonnxruntime_providers_shared.so
  unzip -q "$nupkg" 'build/native/include/*.h' LICENSE ThirdPartyNotices.txt \
    -d "$nuget_dir"
  mkdir -p "$sdk/include" "$sdk/lib"
  cp -a "$extract_dir"/piper-plus/lib/libonnxruntime*.so* "$sdk/lib/"
  cp -a "$nuget_dir"/build/native/include/*.h "$sdk/include/"
  cp "$nuget_dir/LICENSE" "$nuget_dir/ThirdPartyNotices.txt" "$sdk/"
  test -s "$sdk/lib/libonnxruntime.so"
  test -s "$sdk/include/onnxruntime_cxx_api.h"
  arm-linux-gnueabihf-readelf -h "$sdk/lib/libonnxruntime.so" | grep 'Class:.*ELF32'
  arm-linux-gnueabihf-readelf -h "$sdk/lib/libonnxruntime.so" | grep 'Machine:.*ARM'
}

git -C "$work" init
git -C "$work" remote add origin https://github.com/microsoft/onnxruntime.git
if ! git -C "$work" fetch --depth 1 origin "$commit"; then
  if release_fallback_enabled && confirm_pinned_commit_unavailable; then
    echo "Pinned ONNX Runtime commit is unavailable; using verified piper-plus v2.1.0 ARMv7 runtime and matching NuGet headers for PR verification" >&2
    if [ -n "${GITHUB_OUTPUT:-}" ]; then
      printf 'used_fallback=true\n' >> "$GITHUB_OUTPUT"
    fi
    prepare_signed_release_fallback
    exit 0
  fi
  echo "Unable to fetch pinned ONNX Runtime commit; refusing unverified fallback" >&2
  exit 1
fi
git -C "$work" checkout --detach FETCH_HEAD
test "$(git -C "$work" rev-parse HEAD)" = "$commit"
test "$(tr -d '\r\n' < "$work/VERSION_NUMBER")" = "$version"
git -C "$work" submodule update --init --recursive --depth 1
# GitLab regenerated the archive referenced by this older ORT release, so its
# archive digest no longer matches. Fetch exactly the dependency's Git commit
# instead of accepting different bytes or selecting a newer Eigen version.
eigen_commit=$(sed -n 's|^eigen;https://gitlab.com/libeigen/eigen/-/archive/\([0-9a-f]*\)/.*|\1|p' "$work/cmake/deps.txt")
[[ "$eigen_commit" =~ ^[0-9a-f]{40}$ ]]
mkdir "$work/eigen"
git -C "$work/eigen" init
git -C "$work/eigen" remote add origin https://gitlab.com/libeigen/eigen.git
git -C "$work/eigen" fetch --depth 1 origin "$eigen_commit"
git -C "$work/eigen" checkout --detach FETCH_HEAD
test "$(git -C "$work/eigen" rev-parse HEAD)" = "$eigen_commit"
root_args=()
if [ "$(id -u)" = 0 ]; then
  root_args+=(--allow_running_as_root)
fi
"$work/build.sh" --config Release --update --build --arm --build_shared_lib \
  --skip_tests --skip_submodule_sync --parallel 2 --cmake_generator Ninja \
  --compile_no_warning_as_error "${root_args[@]}" \
  --use_preinstalled_eigen --eigen_path "$work/eigen" \
  --cmake_extra_defines "CMAKE_TOOLCHAIN_FILE=$root/cmake/linux-armv7-toolchain.cmake" \
  onnxruntime_BUILD_UNIT_TESTS=OFF
mkdir -p "$sdk/include" "$sdk/lib"
cp -a "$work"/build/Linux/Release/libonnxruntime*.so* "$sdk/lib/"
find "$work/include/onnxruntime/core/session" -maxdepth 1 -name '*.h' \
  -exec cp '{}' "$sdk/include/" \;
cp "$work/LICENSE" "$work/ThirdPartyNotices.txt" "$sdk/"
test -s "$sdk/lib/libonnxruntime.so"
test -s "$sdk/include/onnxruntime_cxx_api.h"
arm-linux-gnueabihf-readelf -h "$sdk/lib/libonnxruntime.so" | grep 'Class:.*ELF32'
arm-linux-gnueabihf-readelf -h "$sdk/lib/libonnxruntime.so" | grep 'Machine:.*ARM'
if [ -n "${GITHUB_OUTPUT:-}" ]; then
  printf 'used_fallback=false\n' >> "$GITHUB_OUTPUT"
fi
