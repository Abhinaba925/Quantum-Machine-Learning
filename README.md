# Quantum Machine Learning and Optimization

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Qiskit](https://img.shields.io/badge/Qiskit-Quantum%20Circuits-6929C4)
![Qiskit Aer](https://img.shields.io/badge/Qiskit%20Aer-Simulation-4B32C3)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Baselines-F7931E)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626)

This repository contains notebook experiments in quantum machine learning,
quantum circuit primitives, and quantum-inspired optimization. The main
experiment trains a variational quantum classifier (VQC) for pulsar candidate
detection on the HTRU2-style dataset and compares it with strong classical
machine learning baselines.

The VQC notebook was updated after diagnosing why the earlier classifier did
not learn: the old normalized Hamming-weight readout after a deep ZZ-style
feature map concentrated predictions around 0.5. The current implementation
uses quantile-based feature scaling, a lightweight data re-uploading circuit,
single-qubit readout, checkpointed SPSA training, and validation-tuned
thresholding. A second fix reversed the CNOT chain so it flows into the
measured qubit: before that, three of the eight features could not reach the
readout at all.

## Current VQC Snapshot

| Item | Current implementation |
|---|---|
| Task | Binary pulsar vs non-pulsar classification |
| Dataset handling | Balanced by downsampling the majority class |
| Quantum subset | 160 train, 160 validation, 160 held-out test samples |
| Feature scaling | `QuantileTransformer(output_distribution="uniform")`, then scaled to `[0, pi]` |
| Circuit | 8 qubits, 4 data re-uploading blocks, CNOT chain 7→…→0, 65 trainable parameters |
| Readout | Single measured qubit: `P(q0 = 1)` |
| Optimizer | SPSA, 300 steps, batch size 16 |
| Shots | 1024 during training, 4096 during final evaluation |
| Current VQC test F1 | `0.9193` (95% CI 0.871–0.959) |
| Current VQC ROC-AUC | `0.9382` |

## Project Highlights

- Fixed VQC pipeline for binary pulsar detection.
- Quantile scaling for heavily skewed HTRU2 features.
- Data re-uploading ansatz with `Ry` feature encoding and trainable `Ry/Rz`
  rotations.
- Single-qubit probability readout that avoids Hamming-weight concentration.
- Entangling chain directed into the readout qubit, with an exact statevector
  check that every feature influences the output.
- Batched Qiskit Aer circuit execution for faster simulation.
- Checkpointed SPSA training with binary cross-entropy loss.
- Validation-selected decision threshold, applied to the VQC and to every
  classical baseline.
- Bootstrap confidence intervals and paired F1-difference tests.
- Classical baselines on both the quantum-sized subset and the full balanced
  dataset.
- SWAP test simulations for quantum state overlap estimation, compared with
  exact density-matrix values.
- Minimum vertex cover experiments with brute force, exact solvers, and D-Wave
  annealing (simulated-annealing fallback without credentials).

## Repository Architecture

```text
Quantum-Machine-Learning/
|-- Variational_Quantum_Classifier.ipynb  # Fixed VQC pipeline and evaluation
|-- Swap Test.ipynb                       # SWAP test circuit simulations
|-- min_vertex_cover.ipynb                # Quantum optimization experiments
|-- pulsar_stars.csv                      # HTRU2-style pulsar dataset
|-- requirements.txt                      # Python dependencies
|-- .gitattributes                        # Stable line-ending rules
|-- .gitignore                            # Local artifact exclusions
`-- README.md                             # Project documentation
```

Generated during VQC runs:

```text
vqc_checkpoint.npz  # SPSA checkpoint with theta, step, and evaluation history
```

Keep `vqc_checkpoint.npz` to resume or skip completed VQC training. Delete it
only when you want to retrain the VQC from scratch.

## System Workflow

```mermaid
flowchart LR
    A["pulsar_stars.csv"] --> B["Load data and assign HTRU2 column names"]
    B --> C["Explore class balance and feature distributions"]
    C --> D["Downsample majority class"]
    D --> E["Stratified train/test split"]
    E --> F["Fit QuantileTransformer on training data"]
    F --> G["Scale transformed features to [0, pi]"]
    G --> H["Create balanced quantum train/val/test subsets"]
    H --> I["Build and print VQC circuit"]
    I --> J["Batched Qiskit Aer simulation"]
    J --> K["SPSA + BCE training"]
    K --> L["Validation F1 threshold selection"]
    L --> M["Held-out test metrics"]
    G --> N["Classical baseline models"]
    N --> M
```

## VQC Architecture

```mermaid
flowchart TB
    X["Input vector x in R^8"] --> S["Quantile transform to uniform features"]
    S --> A["Angle scaling: x' in [0, pi]^8"]
    A --> Q["8-qubit register plus 1 classical bit"]
    Q --> R1["Repeat 4 times: Ry data re-uploading"]
    R1 --> R2["Trainable Ry/Rz rotations on each qubit"]
    R2 --> E["CNOT chain into qubit 0: 7→6→…→0"]
    E --> F["Final trainable Ry on qubit 0"]
    F --> M["Measure qubit 0 only"]
    M --> P["Probability readout: P(q0 = 1)"]
    P --> T["Validation-tuned threshold"]
    T --> O["Pulsar / non-pulsar prediction"]
```

## Why The VQC Improved

| Previous issue | Effect | Current fix |
|---|---|---|
| Deep ZZ-style feature map | Expressive circuit made outputs concentrate | Lightweight `Ry` angle encoding with data re-uploading |
| Hamming-weight readout over all 8 qubits | Predictions stayed near 0.5 | Single-qubit readout with full `[0, 1]` range |
| MinMax scaling on skewed features | Most angles were squashed together | Quantile transform spreads each feature uniformly |
| Random wide initialization | Circuit could start in saturated regions | Small near-identity initialization |
| Per-circuit execution | Slow training loop | Batched backend execution |
| CNOT chain 0→1→…→7, readout on qubit 0 | Features 5–7 outside the light cone; 51 of 80 parameters had no effect | Chain reversed to 7→…→0; all features verified to reach the readout |

The notebook reports that the old readout produced nearly constant class means
around 0.5. After the readout fix the VQC reached F1 `0.8816`; after reversing
the CNOT chain so every feature reaches the readout it reaches F1 `0.9193` on
the 160-sample held-out quantum test subset.

## Mathematical Steps

### 1. Balanced Dataset Construction

The original dataset is imbalanced, with many more non-pulsar samples than
pulsar samples. The notebook keeps all pulsar examples and randomly downsamples
the non-pulsar class:

```math
D_{balanced} = D_{pulsar} \cup sample(D_{non-pulsar}, |D_{pulsar}|)
```

### 2. Leak-Free Quantile Scaling

The quantile transformer is fit only on the training side of the split and then
reused for validation and test data:

```math
u_j = Q_j(x_j), \quad u_j \in [0, 1]
```

Each transformed feature is mapped to a quantum rotation angle:

```math
x'_j = \pi u_j
```

This is important because several HTRU2 features are highly skewed. Quantile
scaling spreads the useful signal across the available rotation range more
effectively than MinMax scaling.

### 3. Data Re-Uploading Circuit

For each layer, the current VQC re-encodes the input, applies trainable
rotations, and then a CNOT chain that flows into the readout qubit
(`CX(7,6), CX(6,5), ..., CX(1,0)`):

```math
U_{layer}^{(\ell)}(x', \theta) =
U_{entangle}
\prod_{j=1}^{n}
R_z(\theta_{\ell,j,2})R_y(\theta_{\ell,j,1})R_y(x'_j)
```

The full model uses four re-uploading blocks followed by a final trainable
`Ry` on qubit 0 (rotations on other qubits after the last chain, or an `Rz`
right before a Z measurement, cannot change the readout):

```math
U(x', \theta) =
U_{final}(\theta)
\prod_{\ell=1}^{L} U_{layer}^{(\ell)}(x', \theta)
```

where `n = 8`, `L = 4`, and the current parameter count is:

```math
L \times 2n + 1 = 65
```

### 4. Measurement and Prediction

Only qubit 0 is measured. The model probability is:

```math
p(y=1 | x, \theta) = P(c_0 = 1 | x, \theta)
```

The predicted class uses a validation-selected threshold `tau`:

```math
\hat{y} =
\begin{cases}
1, & p(y=1|x,\theta) \ge \tau \\
0, & otherwise
\end{cases}
```

The current validation-selected threshold is:

```math
\tau = 0.420
```

### 5. Loss and SPSA Training

The VQC optimizes binary cross-entropy:

```math
\mathcal{L}(\theta) =
-\frac{1}{m}\sum_{i=1}^{m}
\left[
y_i\log(p_i) + (1-y_i)\log(1-p_i)
\right]
```

SPSA estimates a gradient from two mini-batch loss evaluations:

```math
\hat{g}_k =
\frac{\mathcal{L}(\theta_k + c_k\Delta_k) -
\mathcal{L}(\theta_k - c_k\Delta_k)}
{2c_k}\Delta_k
```

The parameters are updated as:

```math
\theta_{k+1} = \theta_k - a_k\hat{g}_k
```

The notebook saves `vqc_checkpoint.npz` after each SPSA step so interrupted
training can resume from the latest parameters. The checkpoint stores the
configuration that produced it and is ignored if that configuration changes.

## Model Evaluation Snapshot

Quantum simulation is intentionally run on a small balanced subset because
shot-based circuit simulation becomes expensive as samples, shots, qubits, and
optimizer steps increase. Classical models are evaluated both on the same
160-sample held-out test subset and on the full balanced dataset.

Updated plots from the current notebook metrics:

![Updated VQC and baseline performance plots](assets/vqc_updated_plots.svg)

### Same Quantum-Sized Test Subset

All models use the same 160 training rows, and every model's decision
threshold is tuned for F1 on the same 160 validation rows.

| Model | Accuracy | Balanced Accuracy | Precision | Recall | F1 Score | ROC-AUC | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| VQC | 0.9187 | 0.9187 | 0.9136 | 0.9250 | 0.9193 | 0.9382 | 0.8376 |
| SVM (RBF) | 0.9250 | 0.9250 | 0.9359 | 0.9125 | 0.9241 | 0.9758 | 0.8503 |
| Random Forest | 0.9312 | 0.9312 | 1.0000 | 0.8625 | 0.9262 | 0.9730 | 0.8708 |
| Gradient Boosting | 0.9188 | 0.9188 | 0.9467 | 0.8875 | 0.9161 | 0.9786 | 0.8391 |
| Logistic Regression | 0.9312 | 0.9312 | 1.0000 | 0.8625 | 0.9262 | 0.9730 | 0.8708 |
| K-Nearest Neighbors | 0.9125 | 0.9125 | 0.9714 | 0.8500 | 0.9067 | 0.9594 | 0.8315 |

VQC confusion matrix on the same test subset:

```text
Rows: true class, columns: predicted class
[[73  7]
 [ 6 74]]
```

### Uncertainty (2,000 bootstrap resamples of the 160 test samples)

| Model | F1 95% CI | ROC-AUC 95% CI | F1 minus VQC, 95% CI |
|---|---|---|---|
| VQC | [0.871, 0.959] | [0.896, 0.974] | - |
| SVM (RBF) | [0.878, 0.963] | [0.954, 0.992] | [-0.041, +0.051] |
| Random Forest | [0.877, 0.965] | [0.949, 0.991] | [-0.039, +0.052] |
| Gradient Boosting | [0.868, 0.956] | [0.960, 0.993] | [-0.044, +0.034] |
| Logistic Regression | [0.877, 0.965] | [0.949, 0.991] | [-0.039, +0.052] |
| K-Nearest Neighbors | [0.851, 0.951] | [0.927, 0.986] | [-0.060, +0.035] |

Every F1-difference interval contains 0, so at this test size the VQC's F1 is
not distinguishable from the classical models. Classical models do have
clearly higher ROC-AUC.

### Full Balanced Dataset Baselines

The VQC is not run on the full balanced dataset because the notebook keeps the
quantum simulation deliberately small. These full-dataset results (threshold
0.5) show the classical ceiling for the current preprocessing setup.

| Model | Accuracy | Balanced Accuracy | Precision | Recall | F1 Score | ROC-AUC | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| SVM (RBF) | 0.9360 | 0.9360 | 0.9735 | 0.8963 | 0.9333 | 0.9618 | 0.8747 |
| Random Forest | 0.9350 | 0.9350 | 0.9777 | 0.8902 | 0.9319 | 0.9685 | 0.8734 |
| Gradient Boosting | 0.9319 | 0.9319 | 0.9691 | 0.8923 | 0.9291 | 0.9725 | 0.8665 |
| Logistic Regression | 0.9390 | 0.9390 | 0.9716 | 0.9045 | 0.9368 | 0.9710 | 0.8802 |
| K-Nearest Neighbors | 0.9360 | 0.9360 | 0.9756 | 0.8943 | 0.9332 | 0.9583 | 0.8750 |

### Cross-Validation Baseline Check

5-fold CV on the balanced training split, with the quantile scaler refit
inside each fold.

| Model | Mean CV F1 | Std |
|---|---:|---:|
| SVM (RBF) | 0.9475 | 0.0094 |
| Random Forest | 0.9469 | 0.0068 |
| Gradient Boosting | 0.9411 | 0.0107 |
| Logistic Regression | 0.9326 | 0.0095 |
| K-Nearest Neighbors | 0.9397 | 0.0089 |

## Notebook Guide

### Variational Quantum Classifier

Use this notebook for the complete VQC machine learning pipeline:

1. Load the HTRU2-style pulsar dataset.
2. Inspect class balance and feature distributions.
3. Create a balanced dataset by downsampling the majority class.
4. Fit the quantile transformer on training data only.
5. Build and print the VQC circuit for inspection.
6. Train the VQC with checkpointed SPSA and binary cross-entropy.
7. Select the decision threshold using validation F1.
8. Evaluate the VQC with accuracy, balanced accuracy, precision, recall, F1,
   ROC-AUC, MCC, and a confusion matrix.
9. Compare against classical baselines on the same subset and full balanced
   data.

### SWAP Test

Use this notebook to study how depolarizing noise affects SWAP test estimates
of state overlap for 1-, 2- and 3-qubit states. A single ancilla controls the
CSWAP of every qubit pair, the overlap is estimated as `2 P(ancilla = 0) - 1`
with shot-noise error bars, and the estimates are compared with the exact
`Tr(rho_A rho_B)` from a density-matrix calculation.

### Minimum Vertex Cover

Use this notebook to compare optimization strategies for a graph problem:

- Erdos-Renyi graph generation.
- Exact solving with `dimod.ExactSolver` and an early-stopping brute force.
- Annealing on the vertex-cover QUBO in one job with `num_reads`, using the
  D-Wave QPU when credentials are configured and simulated annealing otherwise.
- Validity checks on every sample, and the probability that a single read finds
  the true minimum, across graph sizes from 4 to 20 nodes.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter notebook
```

## Reproducibility Notes

- The VQC notebook uses fixed random seeds for preprocessing, subset selection,
  initialization, and SPSA perturbations.
- The dataset file has no header row; the notebook assigns HTRU2 feature names
  during loading.
- The quantile transformer is fit on training data only to prevent leakage.
- The VQC uses balanced 160/160/160 train, validation, and test subsets.
- Final VQC metrics use 4096 shots per circuit to reduce readout noise.
- `vqc_checkpoint.npz` is generated during training. Keep it to resume; delete
  it to retrain from step 1.
- Quantum simulation runtime grows quickly with more qubits, samples, shots, and
  SPSA steps.
- D-Wave QPU runs need configured D-Wave Ocean credentials; without them the
  vertex cover notebook falls back to simulated annealing.
- `requirements.txt` lists the versions the notebooks were last run with.

