"""Run the load test matrix in Docker and write loadtest/results.json.

Usage: python loadtest/run.py IMAGE [--duration 15]
"""

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
K6 = "grafana/k6:2.4.0"
NETWORK = SERVER = "oip-loadtest"
USERS = [1, 10, 50, 100, 200]
# (workers, rows per request)
SCENARIOS = [(1, 1), (2, 1), (4, 1), (4, 32), (4, 256)]


def docker(*args: str, check: bool = True) -> str:
    return subprocess.run(["docker", *args], check=check, capture_output=True, text=True).stdout.strip()


def start_server(image: str, workers: int) -> None:
    docker("rm", "-f", SERVER, check=False)
    limits = ["--cpus", "4", "--memory", "16g"]
    docker(
        "run",
        "-d",
        "--name",
        SERVER,
        "--network",
        NETWORK,
        *limits,
        "-e",
        f"WEB_CONCURRENCY={workers}",
        image,
    )
    for _ in range(60):
        if docker("inspect", "-f", "{{.State.Health.Status}}", SERVER) == "healthy":
            return
        time.sleep(1)
    raise RuntimeError("server did not become healthy")


def k6(users: int, batch: int, duration: int) -> subprocess.Popen:
    env = {"BASE_URL": f"http://{SERVER}:8080", "VUS": users, "BATCH": batch, "DURATION": f"{duration}s"}
    flags = [part for key, value in env.items() for part in ("-e", f"{key}={value}")]
    command = ["docker", "run", "--rm", "--network", NETWORK, "-v", f"{HERE}:/scripts:ro", *flags, K6]
    return subprocess.Popen(
        [*command, "run", "--quiet", "/scripts/script.js"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def measure(users: int, batch: int, duration: int) -> dict:
    process = k6(users, batch, duration)
    time.sleep(duration / 2)
    cpu, memory = docker("stats", "--no-stream", "--format", "{{.CPUPerc}}|{{.MemUsage}}", SERVER).split("|")
    out, err = process.communicate()
    if process.returncode:
        raise RuntimeError(err)
    result = json.loads(out.strip().splitlines()[-1])
    return result | {"cpu_percent": float(cpu.rstrip("%")), "memory": memory.split("/")[0].strip()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--duration", type=int, default=15)
    args = parser.parse_args()

    docker("network", "create", NETWORK, check=False)
    runs = []
    try:
        for workers, batch in SCENARIOS:
            start_server(args.image, workers)
            k6(10, batch, 3).communicate()  # warm-up
            for users in USERS:
                run = {"workers": workers, "batch": batch, "users": users} | measure(
                    users, batch, args.duration
                )
                runs.append(run)
                print(
                    f"workers={workers} batch={batch:3} users={users:3} rps={run['rps']:7.0f} "
                    f"p50={run['p50']:6.1f} p95={run['p95']:6.1f} p99={run['p99']:6.1f} ms "
                    f"failed={run['failed']:.2%} cpu={run['cpu_percent']:.0f}% mem={run['memory']}",
                    flush=True,
                )
    finally:
        docker("rm", "-f", SERVER, check=False)
        docker("network", "rm", NETWORK, check=False)

    stand = {
        "date": time.strftime("%Y-%m-%d"),
        "host": platform.platform(),
        "docker": docker("info", "--format", "{{.ServerVersion}}, {{.Architecture}}, {{.NCPU}} CPU"),
        "duration_s": args.duration,
    }
    (HERE / "results.json").write_text(json.dumps({"stand": stand, "runs": runs}, indent=1) + "\n")


if __name__ == "__main__":
    main()
