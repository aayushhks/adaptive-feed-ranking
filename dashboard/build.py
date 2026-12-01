"""Build a standalone static dashboard from the committed benchmark evidence."""
import argparse
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ("index.html", "styles.css", "app.mjs", "report.mjs", "mark.svg")
REPORTS = ("kuairand-pure.json", "reload.json")


def build(output):
    output = Path(output).resolve()
    protected = ("feedrank", "dashboard", "tests", "benchmarks", "data", "runs", ".git")
    if output == ROOT or any(output.is_relative_to(ROOT / name) for name in protected):
        raise ValueError("choose a separate build directory, not a source or data directory")
    allowed = set(ASSETS) | {"reports"} | {"reports/" + name for name in REPORTS}
    if output.exists() and any(
        p.is_symlink() or p.relative_to(output).as_posix() not in allowed for p in output.rglob("*")
    ):
        raise ValueError("build directory contains unrelated files; choose an empty directory")
    output.mkdir(parents=True, exist_ok=True)
    (output / "reports").mkdir(exist_ok=True)
    for name in ASSETS:
        copyfile(ROOT / "dashboard" / name, output / name)
    for name in REPORTS:
        copyfile(ROOT / "benchmarks" / name, output / "reports" / name)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    print(build(parser.parse_args().output))
