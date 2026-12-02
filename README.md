# MTUForceNet

**Reduced-marker muscle-force estimation with multi-output spatial and temporal neural networks.**

[Repository](https://github.com/BerryChen1128/MTUForceNet) | [MIT license](LICENSE)

A PyTorch reference implementation of multi-output muscle-force regression from
reduced 3D marker coordinates. It includes a single-frame CNN with independent
scalar output heads, seven marker-set ablations, FNN/LSTM/TCN/CNN-LSTM baselines,
and a subject-independent training pipeline with training-only normalization.

## Dataset Availability

Due to institutional ethics restrictions and participant privacy protections, the human gait and sEMG dataset is not publicly hosted in this repository. De-identified data may be made available from the corresponding authors upon reasonable request subject to institutional ethics approval. To allow immediate verification of the network architectures, zero-leakage partitioning, and training workflow, a synthetic dummy-data mode (`python train.py --dummy`) is provided. Synthetic random tensors are used solely to verify tensor shapes, parameter counts, and zero-leakage pipeline execution, not to reproduce manuscript accuracy.

## Quick start

Use Python 3.12 in an environment with the dependencies installed:

```sh
git clone https://github.com/BerryChen1128/MTUForceNet.git
cd MTUForceNet
python -m pip install -r requirements.txt
python test_protocol.py
python train.py --dummy
python benchmark.py
```

To prevent bytecode caches during verification:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B test_protocol.py
PYTHONDONTWRITEBYTECODE=1 python3 -B train.py --dummy
```

Dummy mode creates anonymous synthetic arrays in memory and runs all five
subject folds, nested validation, development-only epoch selection, a fresh
refit and holdout evaluation. It defaults to two epochs and seed 42 for a short
CPU smoke test. Arrays, scalers and checkpoints are not written to disk.

Examples of other model and marker choices:

```sh
python train.py --dummy --model FNN
python train.py --dummy --model LSTM
python train.py --dummy --model TCN
python train.py --dummy --model CNN-LSTM
python train.py --dummy --configuration Model-8-Heel
python train.py --dummy --max-epochs 100 --seeds 42 1024 2026
```

CPU is the default. `--device cuda` or `--device mps` selects a supported
accelerator. CPU determinism is strict; accelerator operations without a
deterministic implementation issue warnings. CUDA uses a configured cuBLAS
workspace and deterministic cuDNN settings. `benchmark.py` reports measured CPU
latency and analytical MACs at batch size one. BatchNorm accounting includes
normalization and affine scaling, with two MACs per output element.

## Modules

| File | Purpose |
| --- | --- |
| `models.py` | Single-frame CNN, seven marker subsets and four baselines |
| `dataset_split.py` | Subject-level stratification and continuous-trial causal windows |
| `preprocessing.py` | Local-origin coordinates and training-only input/target scalers |
| `metrics.py` | Standardized MSE, physical RMSE, channel-wise R-squared and bilateral peak metrics |
| `benchmark.py` | Trainable parameter counts, analytical MACs and CPU latency |
| `data.py` | External-array validation and in-memory synthetic examples |
| `train.py` | Optimization, nested validation, cross-validation and final refitting |
| `test_protocol.py` | Partition, normalization, formula, architecture and causality tests |
| `requirements.txt` | Runtime dependency ranges |
| `LICENSE` | MIT license |
| `.gitignore` | Exclusions for data, weights, environments and generated artifacts |

## Models and marker subsets

The spatial CNN processes one frame of `(B, N_m, 3)` coordinates. Two convolutional
blocks use widths 64/128, kernel size three, ReLU, batch normalization and pooling.
A shared 128-unit representation feeds 92 independent linear scalar heads.
Weights use Xavier uniform initialization with zero biases; outputs have no
activation. Temporal baselines consume causal 15-frame histories and predict the
final frame. Single-frame and temporal models use identical scorable endpoints.

Marker names are site-major, with left then right at each site. Each configuration
contains bilateral ASIS, Knee.Lat and Ankle.Lat, plus the following distal sites:

| Configuration | Additional bilateral sites | Marker count |
| --- | --- | --- |
| Model-12 | Heel, Toe.Lat, Toe.Tip | 12 |
| Model-10a | Heel, Toe.Tip | 10 |
| Model-10b | Toe.Lat, Toe.Tip | 10 |
| Model-8 | Toe.Tip | 8 |
| Model-8-ToeLat | Toe.Lat | 8 |
| Model-8-Heel | Heel | 8 |
| Model-6 | None | 6 |

## Data interface

The expected arrays are:

```text
markers: (N, N_m, 3)
forces:  (N, 92)
```

`N` is the number of original ordered frames. The external NPZ adapter uses
`coords` for markers and `force` for forces. Keep external data outside this
repository. The required fields are:

| Key | Shape and meaning |
| --- | --- |
| `coords` | `(N, N_m, 3)` finite marker coordinates |
| `force` | `(N, 92)` finite total MTU forces in newtons |
| `marker_names` | `(N_m,)` unique strings, including `L.ASIS` and the chosen marker subset |
| `muscle_names` | `(92,)` unique names forming 46 homologous `_l` / `_r` pairs |
| `subject_id` | `(N,)` anonymous string labels, such as `subject_01` |
| `group` | `(N,)` anonymous group 0 or 1, constant per subject |
| `trial_id` | `(N,)` trial labels, unique within each subject |
| `segment_id` | `(N,)` continuous-segment labels within each trial |
| `frame_idx` | `(N,)` integer frame numbers |
| `time_s` | `(N,)` timestamps in seconds |

The reference split configuration expects 18 subjects, nine per group. Four
explicitly chosen holdout subjects, two per group, remain fixed throughout model
comparison. The remaining subjects enter stratified five-fold cross-validation;
each training fold reserves one subject per group for nested validation.
Anonymous dummy identifiers use the `synthetic-g0-00` form. No original subject
mapping is included. The adapter uses `allow_pickle=False` and rejects files
inside the repository directory.

```sh
python train.py --data ../private_inputs/data.npz \
  --holdout-subjects subject_01 subject_02 subject_03 subject_04
```

After fixing the model and marker configuration on development data, add
`--evaluate-holdout` for final evaluation. External-data mode defaults to all
three seeds and at most 100 epochs. Keep any real-data stdout outside a public
source distribution.

## Leakage controls and metrics

Partitions are formed by subject before any batch shuffling. Causal windows are
built in original row order, never crossing subject, trial, segment or temporal
discontinuities. Inputs are centered at instantaneous `L.ASIS`, then Min-Max
scaled using only training frames; validation/test coordinates are clipped to
`[0, 1]`. Target channels use training-only population means and standard
deviations, with a `0.001 N` floor. Physical metrics inverse-transform predictions
to newtons.

All heads share an unweighted standardized MSE objective. Training uses AdamW,
a validation-driven learning-rate scheduler and early stopping. Nested-validation
loss alone selects checkpoints and schedules learning rates. Final epoch selection
uses development data only, followed by a freshly initialized development refit.

Metrics include standardized MSE, the mean of per-channel physical RMSEs and the
mean of defined per-channel R-squared values. FMPD is calculated after averaging
trial peaks per subject. Bilateral MSE compares the 46 left/right peak pairs
within a trial; bilateral RMSE is its square root. Summaries include population
and anonymous group-level FMPD means and bin counts.

## License

MIT. See `LICENSE`.
