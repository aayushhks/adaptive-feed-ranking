"""Reproduce the full offline benchmark from the publisher's KuaiRand-Pure archive."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import tarfile
from tempfile import TemporaryDirectory

from .baseline import run as popularity_run
from .experiment import run as compare
from .feeds import STANDARD


ARCHIVE_MD5 = "0820331067a3784d9691136f772b35a7"
ARCHIVE_SHA256 = "c814bf6f3624c0cfae83c57de3df26b2ed206e5c57bab4c4dcbfabbabe20cbf0"
SOURCE = "https://zenodo.org/records/10439422"
IMPLEMENTATION = tuple("feedrank/" + name for name in ("feeds.py", "models.py", "experiment.py", "baseline.py", "benchmark.py")) + ("requirements.txt",)


def digest(path, algorithm="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def logs_from(archive, dest):
    if digest(archive, "md5") != ARCHIVE_MD5 or digest(archive) != ARCHIVE_SHA256:
        raise ValueError("archive differs from the pinned KuaiRand-Pure release")
    with tarfile.open(archive, "r:gz") as tar:
        for name in STANDARD:
            member = tar.getmember("KuaiRand-Pure/data/" + name)
            if not member.isfile() or not 0 < member.size < 150_000_000:
                raise ValueError("unexpected dataset member: " + name)
            # Copy exactly two regular CSV streams. Do not unpack arbitrary archive paths.
            with tar.extractfile(member) as src, (dest/name).open("xb") as out:
                shutil.copyfileobj(src, out)


def environment():
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name") and ":" in line:
                cpu = line.split(":", 1)[1].strip()
                break
    return {"python": platform.python_version(), "os": platform.system(), "arch": platform.machine(),
            "cpu": cpu, "numerical_threads": 1,
            "packages": {p: version(p) for p in ("numpy","scipy","pandas","scikit-learn","threadpoolctl")}}


def execute(archive, output, limit=None):
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if limit is not None and limit < 1:
        raise ValueError("users must be positive")
    start = datetime.now(timezone.utc).isoformat()
    root = Path(__file__).resolve().parents[1]
    report = {"dataset": "KuaiRand-Pure", "source": SOURCE, "archive_sha256": ARCHIVE_SHA256,
              "started_utc": start, "environment": environment(),
              "source_sha256": {p: digest(root/p) for p in IMPLEMENTATION},
              "user_limit": limit, "timing_boundary": "warm single-process recommendation call, no HTTP"}
    with TemporaryDirectory() as tmp:
        logs_from(archive, Path(tmp))
        report["popularity"] = popularity_run(tmp)
        # None means every user in each period, in seeded random order.
        report["comparison"] = compare(tmp, limit=limit)
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        f.write(payload)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--users", type=int, help="optional sample limit; default: all users")
    args = p.parse_args()
    result = execute(args.archive, args.output, args.users)
    print(json.dumps(result["comparison"]["test"]["metrics"], indent=2))
