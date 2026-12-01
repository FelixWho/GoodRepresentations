"""Prepare the official Shapes3D HDF5 for memory-mapped training and sweeps."""
import argparse
from pathlib import Path

from common.datasets.shapes3d import DEFAULT_ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf5", type=Path)
    parser.add_argument("output", type=Path, nargs="?", default=DEFAULT_ROOT)
    args = parser.parse_args()
    prepare(args.hdf5, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
