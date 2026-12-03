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

artifact_fallback() {
  test "$version" = "1.20.0" || return 1
  test "${GITHUB_EVENT_NAME:-}" = "pull_request" || return 1
  test "${GITHUB_REPOSITORY:-}" = "ayutaz/piper-plus" || return 1
  test -n "${GITHUB_TOKEN:-}" || return 1

  local api_base="https://api.github.com/repos/ayutaz/piper-plus"
  local run_id=46845377566
  local artifact_name="ort-android-aar-1.20.0"
  local artifact_digest="sha256:427aa6bf08a18a3f0b5d50a2e987bae39a0f7b15a4703903ff49d4b27dfb74cd"
  local run_metadata="${output}.run-metadata.json"
  local metadata="${output}.artifact-metadata.json"
  local archive="${output}.artifact.zip"
  local tmp="${output}.artifact.tmp.$$"

  curl --fail --show-error --silent --location --retry 3 --retry-all-errors \
    --header "Accept: application/vnd.github+json" \
    --header "Authorization: Bearer ${GITHUB_TOKEN}" \
    "${api_base}/actions/runs/${run_id}" --output "$run_metadata" || return 1
  jq -e \
    --arg repository "${GITHUB_REPOSITORY}" \
    --arg head_sha "04cff810949b2647ac3a2c3c2983a997162767b7" \
    '.event == "pull_request" and
     .head_repository.full_name == $repository and
     .head_sha == $head_sha and
     .conclusion == "success"' \
    "$run_metadata" >/dev/null || return 1

  curl --fail --show-error --silent --location --retry 3 --retry-all-errors \
    --header "Accept: application/vnd.github+json" \
    --header "Authorization: Bearer ${GITHUB_TOKEN}" \
    "${api_base}/actions/runs/${run_id}/artifacts?name=${artifact_name}" \
    --output "$metadata" || return 1
  jq -e \
    --arg name "$artifact_name" \
    --arg digest "$artifact_digest" \
    --argjson run_id "$run_id" \
    '.total_count == 1 and
     (.artifacts | length == 1) and
     .artifacts[0].id == 15586782472 and
     .artifacts[0].name == $name and
     .artifacts[0].expired == false and
     .artifacts[0].digest == $digest and
     .artifacts[0].workflow_run.id == $run_id' \
    "$metadata" >/dev/null || return 1

  curl --fail --show-error --silent --location --retry 3 --retry-all-errors \
    --header "Accept: application/vnd.github+json" \
    --header "Authorization: Bearer ${GITHUB_TOKEN}" \
    "${api_base}/actions/artifacts/15586782472/zip" --output "$archive" || return 1
  printf '%s  %s\n' \
    427aa6bf08a18a3f0b5d50a2e987bae39a0f7b15a4703903ff49d4b27dfb74cd "$archive" \
    | sha256sum -c - || return 1
  unzip -Z1 "$archive" | grep -Fx 'onnxruntime-android.aar' >/dev/null || return 1
  unzip -p "$archive" onnxruntime-android.aar > "$tmp" || return 1
  printf '%s  %s\n' "$sha256" "$tmp" | sha256sum -c - || return 1
  mv "$tmp" "$output" || return 1
  rm -f "$run_metadata" "$metadata" "$archive"
}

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

if artifact_fallback; then
  echo "Recovered verified Android AAR from the same-repository CI artifact" >&2
  exit 0
fi

echo "Failed to download and verify ONNX Runtime Android ${version} from official Maven Central endpoints" >&2
exit 1
