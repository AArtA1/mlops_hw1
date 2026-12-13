"""Check k8s/ against every criterion of homework 2 in a temporary namespace.

Usage: uv run scripts/check_k8s.py [--kubeconfig ~/.kube/mlops-hw2] [--new-image IMAGE] [--keep]

Works only with a local kind cluster. Any other context is refused before the first request is sent.
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
LOCAL_PORT = 18081
EXAMPLE = json.loads((ROOT / "examples" / "infer.json").read_text())
DISTRICT_EXAMPLE = json.loads((ROOT / "examples" / "infer_district.json").read_text())

# Runs inside the cluster: eight clients with keep-alive connections for two minutes.
LOAD = """
import http.client, sys, threading, time
host, path, body = sys.argv[1:]
end = time.time() + 120
def client():
    while time.time() < end:
        connection = http.client.HTTPConnection(host, 8080, timeout=5)
        try:
            for _ in range(500):
                if time.time() > end: return
                connection.request("POST", path, body); connection.getresponse().read()
        except OSError: time.sleep(0.2)
        finally: connection.close()
threads = [threading.Thread(target=client) for _ in range(8)]
[t.start() for t in threads]; [t.join() for t in threads]
"""
FETCH = "import sys, urllib.request as u; print(u.urlopen(sys.argv[1], timeout=5).read().decode())"


class Cluster:
    def __init__(self, kubeconfig: str, namespace: str) -> None:
        self.base = ["kubectl", "--kubeconfig", kubeconfig]
        self.namespace = namespace
        self._refuse_remote()

    def _refuse_remote(self) -> None:
        view = json.loads(self._run([*self.base, "config", "view", "--minify", "-o", "json"]))
        context, server = view["current-context"], view["clusters"][0]["cluster"]["server"]
        if not context.startswith("kind-") or urlsplit(server).hostname not in ("127.0.0.1", "localhost"):
            sys.exit(f"refusing to run: {context} ({server}) is not a local kind cluster")

    @staticmethod
    def _run(command: list[str], stdin: str | None = None) -> str:
        result = subprocess.run(command, input=stdin, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"{' '.join(command[3:])}: {result.stderr.strip()}")
        return result.stdout.strip()

    def __call__(self, *args: str, stdin: str | None = None) -> str:
        return self._run([*self.base, "-n", self.namespace, *args], stdin)

    def get(self, *args: str) -> dict:
        return json.loads(self("get", *args, "-o", "json"))

    def pods(self) -> list[dict]:
        items = self.get("pods", "-l", "app.kubernetes.io/name=inference")["items"]
        return [pod for pod in items if "deletionTimestamp" not in pod["metadata"]]

    def ready_pods(self) -> list[str]:
        return [
            pod["metadata"]["name"]
            for pod in self.pods()
            if any(
                c["type"] == "Ready" and c["status"] == "True" for c in pod["status"].get("conditions", [])
            )
        ]

    def rollout(self) -> None:
        self("rollout", "status", "deployment/inference", "--timeout=180s")

    @contextmanager
    def forward(self, target: str = "service/inference"):
        command = [*self.base, "-n", self.namespace, "port-forward", target, f"{LOCAL_PORT}:8080"]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            line = process.stdout.readline()
            if "Forwarding" not in line:
                raise RuntimeError(f"port-forward failed: {line.strip()}")
            yield
        finally:
            process.terminate()
            process.wait()


def http(path: str, body: dict | None = None) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{LOCAL_PORT}{path}", json.dumps(body).encode() if body else None
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{path}: {error.code} {error.read().decode()}") from None


def wait_for(what: str, condition, timeout: float, interval: float = 2) -> float:
    start = time.monotonic()
    while not condition():
        if time.monotonic() - start > timeout:
            raise AssertionError(f"{what}: not reached in {timeout:.0f} s")
        time.sleep(interval)
    return time.monotonic() - start


def price(body: dict, model: str = "california-housing") -> float:
    return http(f"/v2/models/{model}/infer", body)["outputs"][0]["data"][0]


def check_deployment(k: Cluster) -> str:
    k("wait", "--for=condition=complete", "job/model-download", "--timeout=180s")
    k.rollout()
    deployment = k.get("deployment", "inference")
    [container] = deployment["spec"]["template"]["spec"]["containers"]
    tag = container["image"].split("@")[0].rpartition(":")[2]
    assert deployment["status"]["readyReplicas"] == 2
    assert tag and "/" not in tag and tag != "latest", container["image"]
    for kind in ("requests", "limits"):
        assert {"cpu", "memory"} <= container["resources"][kind].keys()
    assert container["readinessProbe"] and container["livenessProbe"]
    return f"2 replicas ready, {container['image']}"


def check_access(k: Cluster) -> str:
    assert k.get("service", "inference")["spec"]["type"] == "ClusterIP"
    image = k.get("deployment", "inference")["spec"]["template"]["spec"]["containers"][0]["image"]
    url = f"http://inference.{k.namespace}.svc.cluster.local:8080/v2/models/california-housing"
    answer = k(
        "run", "dns-client", f"--image={image}", "--restart=Never", "--rm", "-i", "--quiet",
        "--command", "--", "python", "-c", FETCH, url,
    )  # fmt: skip
    assert json.loads(answer)["name"] == "california-housing"
    with k.forward():
        assert http("/v2/models/california-housing")["inputs"][0]["shape"] == [-1, 8]
        value = price(EXAMPLE)
    assert abs(value - 3.3178) < 1e-3
    return f"DNS from another pod and port-forward work, prediction {value:.4f}"


def check_config(k: Cluster) -> str:
    original = k.get("configmap", "inference-config")["data"]["MODEL_NAME"]

    def rename(name: str) -> None:
        k(
            "patch",
            "configmap",
            "inference-config",
            "--type=merge",
            "-p",
            json.dumps({"data": {"MODEL_NAME": name}}),
        )
        k("rollout", "restart", "deployment/inference")
        k.rollout()
        with k.forward():
            assert http(f"/v2/models/{name}")["name"] == name
            price(EXAMPLE, name)

    rename("renamed-model")
    rename(original)
    return f"{original} -> renamed-model -> {original}"


def check_volume(k: Cluster) -> str:
    def job_state() -> tuple:
        job = k.get("job", "model-download")
        return job["metadata"]["uid"], job["status"].get("succeeded"), job["status"]["completionTime"]

    def file_state(pod: str) -> str:
        return k("exec", pod, "--", "sh", "-c", 'stat -c "%i %Y" "$MODEL_PATH" && sha256sum "$MODEL_PATH"')

    job = job_state()
    log = k("logs", "job/model-download")
    files = set()
    for pod in k.ready_pods():
        files.add(file_state(pod))
        try:
            k("exec", pod, "--", "touch", "/models/probe")
        except RuntimeError as error:
            assert "Read-only file system" in str(error), error
        else:
            raise AssertionError("the model volume is writable")
        with k.forward(f"pod/{pod}"):
            price(EXAMPLE)
    old = set(k.ready_pods())
    k("delete", "pod", sorted(old)[0], "--wait=false")
    wait_for("replacement", lambda: len(k.ready_pods()) == 2 and set(k.ready_pods()) != old, 90)
    [new] = set(k.ready_pods()) - old
    files.add(file_state(new))
    with k.forward(f"pod/{new}"):
        price(EXAMPLE)
    assert len(files) == 1, files
    assert job_state() == job
    return f"same read-only file in old and new replicas; {log}"


def check_recovery(k: Cluster) -> str:
    old = set(k.ready_pods())
    k("delete", "pod", *old, "--wait=false")
    seconds = wait_for("two new replicas", lambda: len(set(k.ready_pods()) - old) == 2, 90, 1)
    return f"both pods deleted, two new ones ready in {seconds:.0f} s"


def check_update(k: Cluster, new_image: str) -> str:
    def version() -> str:
        with k.forward():
            server, model = http("/v2")["version"], http("/v2/models/california-housing")
        assert model["properties"]["image_version"] == server
        return server

    before = version()
    k("set", "image", "deployment/inference", f"inference={new_image}")
    k.rollout()
    updated = version()
    k("rollout", "undo", "deployment/inference")
    k.rollout()
    after = version()
    assert before == after != updated, (before, updated, after)
    return f"{before} -> {updated} -> {after}"


def check_features(k: Cluster) -> str:
    k("rollout", "status", "deployment/inference-postgres", "--timeout=180s")

    def set_income(value: float) -> None:
        sql = f"UPDATE district_features SET med_inc = {value} WHERE district_id = 1"
        k(
            "exec",
            "deployment/inference-postgres",
            "--",
            "sh",
            "-c",
            f'psql -q -U "$POSTGRES_USER" "$POSTGRES_DB" -c "{sql}"',
        )

    with k.forward():
        before, raw = price(DISTRICT_EXAMPLE), price(EXAMPLE)
        set_income(9)
        richer = price(DISTRICT_EXAMPLE)
        set_income(4.445)
        restored = price(DISTRICT_EXAMPLE)
    assert before == raw == restored and richer > before, (before, raw, richer, restored)
    return f"med_inc 4.445 -> 9: prediction {before:.4f} -> {richer:.4f}, restored {restored:.4f}"


def check_hpa(k: Cluster) -> str:
    def status() -> dict:
        return k.get("hpa", "inference")["status"]

    wait_for("HPA metrics", lambda: status().get("currentMetrics"), 180)
    wait_for("idle state with 2 replicas", lambda: len(k.ready_pods()) == 2, 240)
    image = k.get("deployment", "inference")["spec"]["template"]["spec"]["containers"][0]["image"]
    path = "/v2/models/california-housing/infer"
    k(
        "run", "load", f"--image={image}", "--restart=Never", "--command", "--",
        "python", "-c", LOAD, "inference", path, json.dumps(EXAMPLE),
    )  # fmt: skip
    up = wait_for("3 replicas", lambda: len(k.ready_pods()) == 3, 180)
    k("wait", "--for=jsonpath={.status.phase}=Succeeded", "pod/load", "--timeout=180s")
    down = wait_for("2 replicas", lambda: len(k.ready_pods()) == 2 and len(k.pods()) == 2, 300)
    return f"3 replicas {up:.0f} s after the load started, 2 replicas {down:.0f} s after it ended"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kubeconfig", default=str(Path.home() / ".kube" / "mlops-hw2"))
    parser.add_argument("--new-image", default="ghcr.io/aarta1/mlops_hw1:2.1.0")
    parser.add_argument("--keep", action="store_true", help="leave the namespace for inspection")
    args = parser.parse_args()

    k = Cluster(args.kubeconfig, f"hw2-check-{int(time.time())}")
    k("create", "namespace", k.namespace)
    checks = [
        ("deployment, image, resources, probes", lambda: check_deployment(k)),
        ("service: DNS, port-forward, inference", lambda: check_access(k)),
        ("model name from the ConfigMap", lambda: check_config(k)),
        ("model on the volume", lambda: check_volume(k)),
        ("recovery after pod deletion", lambda: check_recovery(k)),
        ("bonus: update and rollback", lambda: check_update(k, args.new_image)),
        ("bonus: features from the database", lambda: check_features(k)),
        ("bonus: HPA 2 -> 3 -> 2", lambda: check_hpa(k)),
    ]
    failed = 0
    try:
        k("apply", "-f", str(ROOT / "k8s"))
        for title, check in checks:
            try:
                print(f"PASS  {title}: {check()}", flush=True)
            except (AssertionError, RuntimeError, OSError, ValueError, KeyError) as error:
                failed += 1
                print(f"FAIL  {title}: {type(error).__name__}: {error}", flush=True)
    finally:
        if not args.keep:
            k("delete", "namespace", k.namespace, "--wait=false")
    print(f"\n{len(checks) - failed} of {len(checks)} passed")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
