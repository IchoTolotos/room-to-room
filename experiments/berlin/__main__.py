"""Run the CPU multi-group alignment experiment, starting with the public Berlin data."""

import argparse
import subprocess
from pathlib import Path

from .prepare import prepare
from .solve import solve_plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Berlin directory with sparse/0 and images_4")
    parser.add_argument("work", type=Path, help="New experiment directory")
    parser.add_argument("--jobs", default=2, type=int, choices=range(1, 9))
    parser.add_argument("--mapper", choices=["incremental", "global", "both"], default="incremental")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    tsx = root / "node_modules" / ".bin" / "tsx"
    if not tsx.exists():
        parser.error("Run npm ci in the project root first")
    source, work = args.source.resolve(), args.work.resolve()
    if work.exists():
        parser.error("Use a new empty output path")
    prepare(source, work)

    def alignment(*params):
        subprocess.run([tsx, root / "scripts" / "alignment.ts", *params], cwd=root, check=True)

    alignment("plan", work)
    methods = ["incremental", "global"] if args.mapper == "both" else [args.mapper]
    for method in methods:
        solve_plans(work, jobs=args.jobs, method=method)
        alignment("score", work, method)


if __name__ == "__main__":
    main()
