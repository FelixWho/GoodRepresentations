# Coupled diffusion and hypercube regularization

This suite compares five regularizers across synthetic factors, CIFAR-10 and Shapes3D. Each command trains or evaluates one model on one device. The [protocol and local Phase 0 measurements](../docs/coupled_diffusion.md) specify the losses, splits, metrics and interpretation.

| Method | Base objective | Diffusion |
|---|---|---|
| M0 | Full SIGReg | |
| M1 | Archived vertex + moments | |
| M2 | Archived unbounded uniform + moments | |
| M3 | M1 | Paired RBF field |
| M4 | M2 | Paired RBF field |

Run from the repository root with PyTorch, matching torchvision, NumPy, SciPy, scikit-learn, Pillow and Matplotlib. The Shapes3D converter also uses h5py. Defaults write under `hypercube/results/coupled/`. Supply the original archived `hypercube/results/` tree for synthetic experiments.

### Prepare the datasets

CIFAR-10 uses the official train and test files. For Shapes3D, download the official HDF5 file and convert it once to a memory-mapped image array. The converter checks all 480,000 factor rows against the image indexing order and records the pixel digest and physical factor levels. Point both workers at copies of this same prepared dataset. [Shapes3D data and format](https://github.com/google-deepmind/3d-shapes)

```bash
python -c 'from torchvision.datasets import CIFAR10; CIFAR10("data", download=True)'
python -m common.datasets.shapes3d /path/to/3dshapes.h5 data/shapes3d
```

Shapes3D training draws a Gaussian latent and its Ornstein–Uhlenbeck partner with correlation \(\rho=0.95\). Both pass through the normal CDF and the six factor grids to select the two original images. Protocol A uses every proposed pair. Protocol B rejects a pair if either endpoint has a held-out hue/shape combination, so its pair distribution is conditional on both endpoints being allowed. Quantization can give the same image twice. [DSReg, Appendix C.6](https://arxiv.org/pdf/2610.09457v1#page=36)

The archived image experiments used two brightness variations of one image. Use a fresh output directory for OU runs and recalibrate Shapes3D diffusion pilots on OU pairs.

### Phase 0 and single-run commands

Run the pilot on each training domain. The binary pilot needs no archive. The continuous pilot uses the original verified input panels. The image pilots need the corresponding prepared data. Review the JSON diagnostics before supplying a pilot to the diffusion arms.

```bash
python -m hypercube.coupled.pilot binary
python -m hypercube.coupled.pilot continuous
python -m hypercube.coupled.pilot cifar10 --data data --device cuda
python -m hypercube.coupled.pilot shapes-A --data data/shapes3d --device cuda
python -m hypercube.coupled.pilot shapes-B --data data/shapes3d --device cuda
```

Examples below use seed 0. Synthetic M0–M2 read the original archived weights and measurements. The binary comparison uses M0, M1 and M3. Each image model writes one final encoder, reused by its evaluations. Both Shapes3D protocols evaluate factor recovery, interpolation and composition. Protocol B fits and tests factor recovery and interpolation on seen combinations and reports composition separately on seen and withheld targets.

```bash
out=hypercube/results/coupled
python -m hypercube.coupled.synthetic binary M0 0
python -m hypercube.coupled.synthetic binary M3 0 --pilot "$out/pilot-binary.json"
python -m hypercube.coupled.images train shapes-A M0 0 --data data/shapes3d --smoke
python -m hypercube.coupled.images evaluate shapes-A M0 0 --data data/shapes3d --smoke
```

### Two single-GPU workers

Use the same repository revision and result root on both workers. Assign `baseline` to the first and `diffusion` to the second. The phase runner executes seeds 0–4 for synthetic and 0–2 for images. Run the seed-0 Shapes3D smoke phase for each protocol before its full phase. Smoke artifacts have their own directory. Each arm records a timestamped attempt log and exit code. A completed checkpoint can be reevaluated. Interrupted image training restarts that arm from initialization. Each full image arm has 2,000 updates.

```bash
# Worker 1
bash hypercube/coupled/campaign.sh baseline binary
DATA=data bash hypercube/coupled/campaign.sh baseline cifar10
DATA=data/shapes3d bash hypercube/coupled/campaign.sh baseline shapes-A smoke

# Worker 2, after reviewing that domain's training-only pilot
PILOT=hypercube/results/coupled/pilot-binary.json bash hypercube/coupled/campaign.sh diffusion binary
DATA=data PILOT=hypercube/results/coupled/pilot-cifar10.json bash hypercube/coupled/campaign.sh diffusion cifar10
```

Use the same commands with `continuous`, `shapes-A` and `shapes-B`, changing the data and pilot paths with the domain. Omit `smoke` for the full image phase. Set `OUT`, `ARCHIVE`, or `DEVICE` to override the default locations or device. Merge nonoverlapping arm directories first when using separate volumes.

### Read the results

```bash
python -m hypercube.coupled.report
```

The report writes `report.md`, per-metric seed means and sample SDs in `summary.csv`, paired synthetic differences in `paired.csv` when pairs are available, and expected/completed/failed coverage in `coverage.csv`. The full design has 40 synthetic and 45 image method/seed arms, including archive reuse. Figures 1–5 cover synthetic recovery, CIFAR-10 accuracy, Shapes3D response, interpolation and composition. Raw responses, frozen assignments, all sweeps, per-example gallery retrievals, configs and image-training logs stay in their method/seed directories. The report can also summarize a partial campaign.

For two dedicated pods sharing a network volume, use `python -m hypercube.coupled.worker baseline ROOT DATA` on one and `diffusion` on the other. Place the synthetic archive under `ROOT/archive`, CIFAR-10 under `DATA`, and prepared Shapes3D under `DATA/shapes3d`. Each worker runs its assigned jobs first, then claims available jobs from the other queue. A shared file lock protects each running job. Failed diagnostics block dependent training. The queue and logs live in `ROOT/queue.json` and `ROOT/logs`, and the last worker writes `ROOT/results/report.md`. On Runpod, `bash hypercube/coupled/runpod_worker.sh ROLE ROOT DATA EXPECTED_POD_ID` runs the worker and requests that same pod's shutdown on exit.
