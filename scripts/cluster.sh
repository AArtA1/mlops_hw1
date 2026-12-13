#!/usr/bin/env bash
# Create a local kind cluster with metrics-server for the HPA.
# It gets a kubeconfig of its own, so the contexts in ~/.kube/config are neither used nor changed.
set -euo pipefail

CLUSTER=mlops-hw2
METRICS_SERVER=v0.9.1
export KUBECONFIG="$HOME/.kube/$CLUSTER"

if ! kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
  kind create cluster --name "$CLUSTER" --wait 120s
fi

kubectl apply -f "https://github.com/kubernetes-sigs/metrics-server/releases/download/$METRICS_SERVER/components.yaml"
# The kubelet certificate in kind is self-signed.
kubectl -n kube-system patch deployment metrics-server --type=strategic -p '
spec:
  template:
    spec:
      containers:
        - name: metrics-server
          args:
            - --cert-dir=/tmp
            - --secure-port=10250
            - --kubelet-preferred-address-types=InternalIP,ExternalIP,Hostname
            - --kubelet-use-node-status-port
            - --metric-resolution=15s
            - --kubelet-insecure-tls'
kubectl -n kube-system rollout status deployment/metrics-server --timeout=180s

echo
echo "Run this in the shell you use for the cluster:"
echo "  export KUBECONFIG=$KUBECONFIG"
