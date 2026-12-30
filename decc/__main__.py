"""Default, entirely offline analysis. Run from the repository root."""

import argparse
import os
import subprocess
import sys

from .archive import OUT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="Also regenerate all plans and audit packet encoding"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep reproducibility checks enabled.")
    modules = [
        "report",
        "outdoor_model",
        "planning",
        "matched",
        "trajectory",
        "deployment",
        "diagnostics",
        "audit",
    ]
    if args.full:
        modules += ["check_encoding", "check_storage", "codec", "recompute_diagnostics"]
    for module in modules:
        print(f"\nRunning {module}", flush=True)
        subprocess.run(
            [sys.executable, "-m", f"decc.{module}"],
            check=True,
            cwd=ROOT,
            env=dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1"),
        )
    print(f"\nResults written to {OUT}")
    print("Read docs/REPRODUCIBILITY.md before interpreting the historical sensing scores.")


if __name__ == "__main__":
    main()
