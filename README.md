# Open-Set Domain Adaptation for Cell Detection

Code accompanying the manuscript:

> **[Manuscript title]**
> [Authors]. [Journal], [Year].

This repository contains the training scripts for all models compared in the
manuscript. Source domain: **BCData**; target domain: **NETData (NETUF)**.

| Folder         | Model                                                                       | Training data                |
| -------------- | --------------------------------------------------------------------------- | ---------------------------- |
| `baseline/`    | Source-only baseline (trained on BCData, evaluated on target)               | BCData                       |
| `upper_bound/` | Upper bound (supervised training directly on the target domain)             | NETData                      |
| `closeset/`    | Closed-set domain adaptation                                                | BCData + NETData (unlabeled) |
| `openset_da/`  | Proposed open-set domain adaptation (two-step training)                     | BCData + NETData (unlabeled) |

## Repository structure

```
.
├── baseline/
│   ├── BCData_baseline.py            # source-only baseline
│   └── run_job_bcdata_baseline.sh    # SLURM job script
├── upper_bound/
│   ├── upper_bound.py                # target-supervised upper bound
│   └── run_job_upper_bound.sh
├── closeset/
│   ├── closeset_model_train.py       # closed-set domain adaptation
│   └── run_job_closeset.sh
└── openset_da/
    ├── da_data_gpu.py                # datasets / data loading
    ├── da_networks.py                # network definitions (U-Net encoder/decoder, separators, discriminator)
    ├── da_utilities.py               # losses, optimizer manager, schedulers, GPU helpers
    ├── step_1.py                     # open-set DA, step 1
    ├── step_2.py                     # open-set DA, step 2 (uses step 1 models)
    ├── run_job_step_1.sh
    └── run_job_step_2.sh
```

## Requirements

- Python 3
- PyTorch and torchvision (a CUDA-capable GPU is recommended)
- numpy, scipy, scikit-learn, matplotlib, pillow, h5py, tqdm

```bash
pip install torch torchvision numpy scipy scikit-learn matplotlib pillow h5py tqdm
```

## Data

The datasets are not included in this repository. All scripts use paths relative
to the working directory, so place (or symlink) the data in the directory the
scripts are run from with the following layout:

```
BCData/
├── images/
│   ├── train/        *.png
│   ├── validation/   *.png
│   └── test/         *.png
└── annotations/
    ├── train/      {positive,negative}/*.h5
    ├── validation/ {positive,negative}/*.h5
    └── test/       {positive,negative}/*.h5
NETData/
└── NETUF/
    ├── train/        *.png  and  *_withcontour.mat
    ├── validation/   *.png  and  *_withcontour.mat
    └── test/         *.png  and  *_withcontour.mat
```

- BCData: [link to BCData]
- NETData: [link / availability statement]

## Usage

The `.sh` files are SLURM job scripts used on our HPC cluster. Before running,
edit the `#SBATCH` header (partition, time, `--mail-user`, `--chdir`) and the
`module` / `conda activate` lines to match your environment. `--chdir` should
point to the directory containing the script and the data folders described above.

Each script can also be run directly with Python from that directory.

### 1. Baseline (source only)

```bash
cd baseline
sbatch run_job_bcdata_baseline.sh      # or: python -u BCData_baseline.py
```

Outputs are written to `baseline_output/`.

### 2. Upper bound (target supervised)

```bash
cd upper_bound
sbatch run_job_upper_bound.sh          # or: python -u upper_bound.py
```

Outputs are written to `upper_bound_output/`.

### 3. Closed-set domain adaptation

```bash
cd closeset
sbatch run_job_closeset.sh             # or: python -u closeset_model_train.py
```

Outputs are written to `closeset_output/`.

### 4. Open-set domain adaptation (proposed)

Step 1 is initialized from the source-only baseline model. Copy or symlink the
baseline output folder into `openset_da/` so that
`baseline_output/intermidiate_best_model.pth` exists in the working directory:

```bash
cd openset_da
ln -s ../baseline/baseline_output baseline_output

sbatch run_job_step_1.sh               # or: python -u step_1.py
# after step 1 finishes:
sbatch run_job_step_2.sh               # or: python -u step_2.py
```

Step 1 saves its models to `openset_output/step_1/`; step 2 loads them from there
and writes its models, evaluation results and visualizations to
`openset_output/step_2/`.

## Output folders

```
baseline/baseline_output/          # checkpoints, best model, loss/F1 curves, training history
upper_bound/upper_bound_output/    # checkpoints, best model, loss/F1 curves, training history
closeset/closeset_output/          # best model, checkpoints, training curves
openset_da/openset_output/
├── step_1/                        # g_f_step1.pth, g_y_step1.pth, g_c_step1.pth, g_b_step1.pth
└── step_2/                        # g_f_final.pth, g_y_final.pth, final_results_summary.txt, visualizations
```

SLURM logs are written to a log subfolder inside each output folder.

## Citation

If you use this code, please cite:

```bibtex
@article{[key],
  title   = {[Manuscript title]},
  author  = {[Authors]},
  journal = {[Journal]},
  year    = {[Year]}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

## Contact

Nannan Wang — nannan.wang@cuanschutz.edu
