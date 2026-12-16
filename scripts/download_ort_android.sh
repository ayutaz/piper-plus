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

# Retry policy for the Maven Central endpoints (Issue #1222). Maven Central
# answers bursts of CI traffic with HTTP 429; a fixed curl retry delay turns
# off curl's exponential backoff, so both hosts gave up within about 25
# seconds. HTTP 408/429/5xx and transport errors are retried on the
# same host: the wait is the Retry-After seconds when given, otherwise
# base_delay doubling per retry, never more than max_delay, and at most
# retry_budget seconds of waiting per host. Other HTTP errors move on to the
# next host at once, and so do bytes that fail the SHA-256 check.
max_attempts=8
base_delay=5
max_delay=60
retry_budget=180

is_uint() {
  case "$1" in
    '' | *[!0-9]*) return 1 ;;
    *) return 0 ;;
  esac
}

fetch_official() {
  local url=$1 dest=$2
  local headers="${dest}.headers"
  local attempt=1 waited=0 delay=$base_delay
  local status rc wait retry_after remaining
  while :; do
    rm -f "$dest" "$headers"
    rc=0
    status=$(curl --silent --show-error --location \
      --connect-timeout 20 --max-time 600 \
      --dump-header "$headers" --write-out '%{http_code}' \
      --output "$dest" "$url") || rc=$?
    if [ "$rc" -eq 0 ] && [ "$status" = "200" ]; then
      rm -f "$headers"
      return 0
    fi
    case "$rc:$status" in
      0:408 | 0:429 | 0:500 | 0:502 | 0:503 | 0:504) ;;
      0:*)
        echo "HTTP ${status} from ${url}; not retrying this endpoint." >&2
        rm -f "$dest" "$headers"
        return 1
        ;;
      *) ;; # transport error (DNS, connect, reset, timeout): retry
    esac
    if [ "$attempt" -ge "$max_attempts" ]; then
      echo "Giving up on ${url} after ${attempt} attempts (HTTP ${status}, curl exit ${rc})." >&2
      rm -f "$dest" "$headers"
      return 1
    fi
    remaining=$((retry_budget - waited))
    if [ "$remaining" -le 0 ]; then
      echo "Giving up on ${url}: ${retry_budget}s retry budget spent (HTTP ${status}, curl exit ${rc})." >&2
      rm -f "$dest" "$headers"
      return 1
    fi
    wait=$delay
    retry_after=""
    if [ -f "$headers" ]; then
      # With --location the file holds every response; the last header wins.
      retry_after=$(grep -i '^retry-after:' "$headers" | tail -n 1 | cut -d: -f2- | tr -d ' \t\r') || true
    fi
    if is_uint "$retry_after"; then
      if [ "${#retry_after}" -gt 6 ]; then
        wait=$max_delay
      else
        wait=$((10#$retry_after))
      fi
    fi
    [ "$wait" -gt "$max_delay" ] && wait=$max_delay
    [ "$wait" -lt 1 ] && wait=1
    [ "$wait" -gt "$remaining" ] && wait=$remaining
    echo "Attempt ${attempt} for ${url} got HTTP ${status} (curl exit ${rc}); retrying in ${wait}s." >&2
    sleep "$wait"
    waited=$((waited + wait))
    attempt=$((attempt + 1))
    delay=$((delay * 2))
    [ "$delay" -gt "$max_delay" ] && delay=$max_delay
  done
}

artifact_fallback() {
  test "$version" = "1.20.0" || return 1
  # Pull requests and pushes to dev only (Issue #1222): tags and manual runs
  # (the release workflow) still take the bytes from Maven Central alone.
  case "${GITHUB_EVENT_NAME:-}" in
    pull_request) ;;
    push) test "${GITHUB_REF:-}" = "refs/heads/dev" || return 1 ;;
    *) return 1 ;;
  esac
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
  if fetch_official "https://${host}/${relative}" "$tmp" \
      && printf '%s  %s\n' "$sha256" "$tmp" | sha256sum -c -; then
    mv "$tmp" "$output"
    exit 0
  fi
  rm -f "$tmp" "${tmp}.headers"
  echo "Endpoint ${host} did not provide the expected official bytes; trying the next official endpoint." >&2
done

if artifact_fallback; then
  echo "Recovered verified Android AAR from the same-repository CI artifact" >&2
  exit 0
fi

echo "Failed to download and verify ONNX Runtime Android ${version} from official Maven Central endpoints" >&2
exit 1
