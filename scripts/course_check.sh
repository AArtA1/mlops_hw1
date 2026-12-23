#!/usr/bin/env bash
# Run the course checker (a Linux binary) in a container that can reach only the local kind cluster.
#
#   scripts/course_check.sh            dry run: nothing is uploaded, no attempt is used
#   scripts/course_check.sh --submit   real submission: uses an attempt and uploads the report
#
# Environment: CHECKER (path to the binary), CHECK_USER (user name in the report).
set -euo pipefail
cd "$(dirname "$0")/.."

CLUSTER=mlops-hw2
CHECKER=${CHECKER:-$PWD/hw2-linux-arm64.uu}
CHECK_USER=${CHECK_USER:-$(id -un)}

mode=(-manifests -no-upload)
if [ "${1:-}" = --submit ]; then mode=(-manifests); fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
kind get kubeconfig --internal --name "$CLUSTER" > "$tmp/config"
install -m 755 "$CHECKER" "$tmp/checker"

docker run --rm --network kind --platform linux/arm64 \
  --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp:mode=1777 \
  -e USER="$CHECK_USER" -e HOME=/tmp -e KUBECONFIG=/run/kind/config -e PATH=/bin:/usr/local/bin:/usr/bin \
  -v "$tmp:/run/kind:ro" -v "$PWD:/work" -w /work \
  --entrypoint /run/kind/checker registry.k8s.io/kubectl:v1.37.0 "${mode[@]}"
