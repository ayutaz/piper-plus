#!/usr/bin/env bash
# Download the pinned official ONNX Runtime Android AAR with endpoint fallback.
# Usage: download_ort_android.sh VERSION OUTPUT_PATH
set -euo pipefail

version=${1:?missing ONNX Runtime version}
output=${2:?missing output path}

case "$version" in
  1.20.0)
    sha256=07a8f71ef890afed8c6087a56220e6d558a492804276ee2dd7cb7f6262242027
    ;;
  *)
    echo "Unsupported ONNX Runtime Android version: $version" >&2
    exit 2
    ;;
esac

package="onnxruntime-android-${version}.aar"
relative="maven2/com/microsoft/onnxruntime/onnxruntime-android/${version}/${package}"
output_dir=$(dirname "$output")
mkdir -p "$output_dir"

for host in repo.maven.apache.org repo1.maven.org; do
  tmp="${output}.tmp.$$"
  echo "Downloading official Android AAR from ${host}"
  if curl --fail --show-error --silent --location \
      --retry 5 --retry-delay 5 --retry-max-time 120 \
      "https://${host}/${relative}" -o "$tmp" \
      && printf '%s  %s\n' "$sha256" "$tmp" | sha256sum -c -; then
    mv "$tmp" "$output"
    exit 0
  fi
  rm -f "$tmp"
  echo "Endpoint ${host} did not provide the expected official bytes; trying the next official endpoint." >&2
done

echo "Failed to download and verify ONNX Runtime Android ${version} from official Maven Central endpoints" >&2
exit 1
