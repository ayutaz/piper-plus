#!/usr/bin/env bash
# Download and unpack the official Microsoft ONNX Runtime NuGet package.
# Usage: install_onnxruntime_nuget.sh VERSION RID DESTINATION
set -euo pipefail

version=${1:?missing ONNX Runtime version}
rid=${2:?missing NuGet runtime identifier}
destination=${3:?missing destination directory}

case "$version:$rid" in
  1.20.0:linux-x64|1.20.0:linux-arm64|1.20.0:osx-arm64|1.20.0:osx-x64)
    sha512=f12216976b3762ddb49c98c18ed7447553684465a6cef9e02d115707dcaa0daa6c226c7692071e44466a29211c9404e4388996f441cb357d26064cc6cb304321
    ;;
  1.24.4:linux-x64|1.24.4:linux-arm64|1.24.4:osx-arm64)
    sha512=f5dd415dfcafcb3a7461f10a08f0337ea22c1ba8f8af81316daabf7496075add181aecb0de3cabebebdb9f5da3afbe507480aaf34b76e1189409088ccc5c2eac
    ;;
  *)
    echo "Unsupported ONNX Runtime package: version=$version rid=$rid" >&2
    exit 2
    ;;
esac

package="microsoft.ml.onnxruntime.${version}.nupkg"
url="https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${version}/${package}"
tmp_root=$(mktemp -d)
trap 'rm -rf "$tmp_root"' EXIT

# --retry covers timeouts and HTTP 408/429/5xx; a 404 still fails at once.
curl --fail --silent --show-error --location --retry 3 --retry-delay 5 \
  "$url" --output "$tmp_root/$package"
printf '%s  %s\n' "$sha512" "$tmp_root/$package" | shasum -a 512 -c -

mkdir -p "$destination/lib" "$destination/include"
(cd "$tmp_root" && cmake -E tar xf "$package")
cp -R "$tmp_root/runtimes/$rid/native/." "$destination/lib/"
cp -R "$tmp_root/build/native/include/." "$destination/include/"
# cmake --install (cmake/InstallOrtNotices.cmake.in) ships these with the
# library when CMake is given this directory as ONNXRUNTIME_DIR.
cp "$tmp_root/LICENSE" "$tmp_root/ThirdPartyNotices.txt" "$destination/"

# The macOS NuGet payload is named libonnxruntime.dylib, while its install
# name is versioned (for example @rpath/libonnxruntime.1.20.0.dylib). Keep the
# unversioned package filename and add the versioned symlink expected by the
# linker and the test runners.
if [[ "$rid" == osx-* && -f "$destination/lib/libonnxruntime.dylib" ]]; then
  ln -sf "libonnxruntime.dylib" "$destination/lib/libonnxruntime.${version}.dylib"
fi

# Linux consumers commonly resolve the SONAME `libonnxruntime.so.1`, while
# the NuGet payload keeps only the unversioned file name.
if [[ "$rid" == linux-* && -f "$destination/lib/libonnxruntime.so" ]]; then
  ln -sf "libonnxruntime.so" "$destination/lib/libonnxruntime.so.1"
fi
