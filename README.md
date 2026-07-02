# LAGS with GW-HGNN

This repository contains the GW-HGNN implementation for joint power allocation and image-group (IG) selection in low-altitude Gaussian Splatting (LAGS). The model takes three inputs:

- equivalent wireless channel
- image-group data size
- Gaussian Splatting objective

and directly outputs:

- power allocation for each UAV
- binary IG selection results for each UAV

The code accompanies the paper [LAGS: Low-Altitude Gaussian Splatting with Groupwise Heterogeneous Graph Learning](https://arxiv.org/abs/2604.16910).

## Overview

![System overview](assets/readme/groupwise_transmission.png)

GW-HGNN formulates the joint resource-allocation problem as a heterogeneous graph learning task. Drone nodes model inter-UAV interference and power allocation, while IG nodes model the value and size of each image group. The network jointly decides:

- how much transmit power each UAV should use
- which image groups should be uploaded for reconstruction

## Model Architecture

![GW-HGNN architecture](assets/readme/gw_hgnn.png)

In the current codebase:

- `Eqvl_Channel` is the equivalent channel matrix
- `DVolume` is the IG data size
- `Compati` stores the Gaussian Splatting objective / IG utility

## Qualitative Result

![Qualitative comparison](assets/readme/demo.png)

Demo video: [assets/readme/lags_demo.mp4](assets/readme/lags_demo.mp4)

## Repository Layout

- `GNN_optimizer.py`: core GW-HGNN model, training loop, loss, and reusable inference utilities
- `GNN_data.py`: dataset preparation for train/validation/test splits
- `test.py`: user-facing inference entrypoint
- `GNN_CSV/Data`: channel matrices and auxiliary data
- `GNN_CSV/PKL`: pretrained checkpoints

## Quick Start

### 1. Environment

The current code requires Python with:

- `torch`
- `numpy`
- `tqdm`

### 2. Pretrained Checkpoints

By default, `test.py` automatically resolves checkpoints from:

`GNN_CSV/PKL/K{num_UAV}_L{num_IG}_P{power}.pt`

For example, when `K=5`, `I=4`, and `Pmax=100`, the default checkpoint is:

`GNN_CSV/PKL/K5_L4_P100.00.pt`

You can also pass a custom checkpoint through `--checkpoint`.

## Inference

### Command Line Interface

`test.py` accepts `.npy`, `.npz`, `.json`, `.csv`, and `.txt` inputs.

```bash
python test.py \
  --channel path/to/channel.npy \
  --group-size path/to/group_size.npy \
  --gaussian-objective path/to/gaussian_objective.npy \
  --power 100 \
  --combining-mode mrc \
  --output outputs/result.json
```

The script prints:

- power allocation
- selected IG indices for each UAV
- binary IG selection matrix
- per-UAV capacity and scheduled demand
- total Gaussian objective

### Python API

```python
import numpy as np
from test import infer_resource_allocation

channel = np.load("path/to/channel.npy")
group_size = np.load("path/to/group_size.npy")
gaussian_objective = np.load("path/to/gaussian_objective.npy")

result = infer_resource_allocation(
    channel=channel,
    group_size=group_size,
    gaussian_objective=gaussian_objective,
    power=100.0,
    combining_mode="mrc",
)

print(result["power_allocation"])
print(result["selected_group_indices"])
```

## Input Format

### Equivalent Channel

- single sample: `[K, K]`
- batched input: `[B, K, K]`

This should be the already combined equivalent channel matrix used by the optimizer.

### Image-Group Size

- single sample: `[K, I]`
- batched input: `[B, K, I]`

Each value is the data size of one image group.

### Gaussian Objective

- single sample: `[K, I]`
- batched input: `[B, K, I]`

Each value represents the reconstruction utility / Gaussian Splatting objective contribution of one image group.

## MRC and IRC Support

Both combining strategies are supported.

- use `--combining-mode mrc` for MRC-based equivalent channels
- use `--combining-mode irc` for IRC-based equivalent channels

In the bundled dataset:

- MRC channel files are `H_train.npy`, `H_valid.npy`, `H_test.npy`
- IRC channel files are `H_irc_train.npy`, `H_irc_valid.npy`, `H_irc_test.npy`

Important note:

- the inference interface supports both MRC and IRC
- you should make sure the input channel and checkpoint correspond to the same training setup
- if you trained a dedicated IRC checkpoint, pass it explicitly with `--checkpoint`

Example with MRC:

```bash
python test.py \
  --channel GNN_CSV/Data/H_test.npy \
  --group-size path/to/group_size.npy \
  --gaussian-objective path/to/gaussian_objective.npy \
  --combining-mode mrc
```

Example with IRC:

```bash
python test.py \
  --channel GNN_CSV/Data/H_irc_test.npy \
  --group-size path/to/group_size.npy \
  --gaussian-objective path/to/gaussian_objective.npy \
  --combining-mode irc
```

## Training

To train the model from scratch:

```bash
python GNN_optimizer.py
```

The script now auto-creates its log and checkpoint directories when needed.

## Output Format

`test.py` returns and optionally saves:

- `power_allocation`
- `soft_group_selection`
- `raw_group_selection`
- `group_selection`
- `selected_group_indices`
- `capacity`
- `continuous_demand`
- `scheduled_demand`
- `constraint_violation`
- `objective_value`
- `metadata`

## Citation

If you use this code, please cite:

```bibtex
@article{wang2026lags,
  title   = {LAGS: Low-Altitude Gaussian Splatting with Groupwise Heterogeneous Graph Learning},
  author  = {Wang, Yikun and Wan, Yujie and Zuo, Wei and Wang, Shuai and Wu, Yik-Chung and Xu, Chengzhong and Arslan, Huseyin},
  journal = {arXiv preprint arXiv:2604.16910},
  year    = {2026}
}
```
