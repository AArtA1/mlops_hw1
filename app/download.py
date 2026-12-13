"""Put the model file on the volume. Runs as the model-download Job: python -m app.download

Environment: MODEL_URL, MODEL_SHA256, MODEL_PATH.
"""

import hashlib
import os
import urllib.request
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url: str, expected_sha256: str, target: Path) -> bool:
    """Return False if the right file is already there."""
    if target.is_file() and sha256(target) == expected_sha256:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response:
        partial.write_bytes(response.read())
    actual = sha256(partial)
    if actual != expected_sha256:
        partial.unlink()
        raise RuntimeError(f"SHA256 mismatch: expected {expected_sha256}, got {actual}")
    partial.replace(target)  # atomic, so servers waiting for the file never see half of it
    return True


def main() -> None:
    target = Path(os.environ["MODEL_PATH"])
    fresh = download(os.environ["MODEL_URL"], os.environ["MODEL_SHA256"], target)
    print(f"{target}: {'downloaded' if fresh else 'already present'}, {target.stat().st_size} bytes")


if __name__ == "__main__":
    main()
