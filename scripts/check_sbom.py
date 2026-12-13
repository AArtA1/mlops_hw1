"""Fail if a CycloneDX SBOM lists a Python package outside the homework allowlist.

asyncpg is the one addition of homework 2, needed for the feature store.

Usage: python scripts/check_sbom.py sbom.json
"""

import json
import sys

ALLOWED = {"fastapi", "uvicorn", "grpcio", "onnx", "safetensors", "asyncpg"}
# Pulled in by fastapi, uvicorn and onnx. A new name here means a dependency update added a package.
TRANSITIVE = {
    "annotated-doc",
    "annotated-types",
    "anyio",
    "click",
    "h11",
    "idna",
    "ml-dtypes",
    "numpy",
    "opentelemetry-api",
    "protobuf",
    "pydantic",
    "pydantic-core",
    "starlette",
    "typing-extensions",
    "typing-inspection",
}


def main(path: str) -> int:
    with open(path, encoding="utf-8") as file:
        components = json.load(file)["components"]
    packages = {
        component["name"].lower().replace("_", "-"): component.get("version", "?")
        for component in components
        if component.get("purl", "").startswith("pkg:pypi/")
    }
    if not ALLOWED & packages.keys():
        print("no known Python packages in the SBOM, is it the right image?")
        return 1
    for name, version in sorted(packages.items()):
        kind = "direct" if name in ALLOWED else "transitive" if name in TRANSITIVE else "NOT ALLOWED"
        print(f"{name:22} {version:12} {kind}")
    return int(bool(packages.keys() - ALLOWED - TRANSITIVE))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
