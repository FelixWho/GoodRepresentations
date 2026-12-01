"""Compatibility entry point for the shared Shapes3D experiment."""
from pathlib import Path

from experiments.shapes3d_sweeps.run import main as run_sweeps


def main():
    run_sweeps(default_output=Path(__file__).parent / "results")


if __name__ == "__main__":
    main()
