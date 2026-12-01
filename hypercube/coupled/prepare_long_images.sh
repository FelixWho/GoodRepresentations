#!/usr/bin/env bash
# Prepare pod-local copies so random image reads stay off shared experiment storage.
set -euo pipefail
data=${1:?local data directory}
root=${2:?campaign directory}
mkdir -p "$data"
python - <<'PY' || python -m pip install --disable-pip-version-check scipy scikit-learn matplotlib h5py
import h5py, matplotlib, scipy, sklearn
PY
python - "$data" <<'PY'
import sys
import torch
from torchvision.datasets import CIFAR10
assert torch.cuda.is_available()
print("Training device:", torch.cuda.get_device_name(), flush=True)
for train in (True, False):
    CIFAR10(sys.argv[1], train=train, download=True)
PY
if [[ ! -f "$data/shapes3d/manifest.json" ]]; then
    curl --fail --location --retry 3 --output "$data/3dshapes.h5" https://storage.googleapis.com/3d-shapes/3dshapes.h5
    python -m hypercube.coupled.shapes "$data/3dshapes.h5" "$data/shapes3d"
fi
python - "$data" "$root" <<'PY'
import json, sys
from pathlib import Path
from hypercube.coupled.core import parameters
from hypercube.coupled.shapes import dataset_manifest
from hypercube.coupled.worker import long_methods
data, root = map(Path, sys.argv[1:])
manifest = dataset_manifest(data / "shapes3d")
if manifest != json.loads((root / "shapes_manifest.json").read_text()):
    raise ValueError("Shapes3D manifest differs from the archived experiment")
for method in long_methods(root):
    for domain in ("cifar10", "shapes-A", "shapes-B"):
        parameters(method, root / "pilots" / f"pilot-{domain}.json", domain)
PY

