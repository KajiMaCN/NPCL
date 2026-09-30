# NPCL

Neighborhood–Path Complementary Learning with Hypergraphs and Metapaths for Biomedical Association Prediction

[中文](README_zh.md)

NPCL predicts biomedical associations by learning complementary neighborhood and path representations. Mediator-anchored hypergraphs aggregate shared structural context, while metapath instances preserve the connections between mediators, bridging entities and candidate targets. Low-rank intermediate-state fusion links the two views, and selective and cumulative attention capture connection relevance and accumulated evidence for association scoring.

This repository contains the main-task model, prepared inputs for four biomedical datasets, dataset-specific configurations, and the complete five-fold training, validation and test pipeline.

![Overview of the NPCL framework.](assets/methods.png)

*Overview of the NPCL framework.*

## Highlights

- **Neighborhood–path complementary learning.** Similar neighborhoods can support different candidate connections. NPCL extracts shared neighborhood context through hypergraphs and preserves mediator–bridge–target correspondences through metapaths, capturing both common context and candidate-specific differences.
- **Cross-view fusion before aggregation.** NPCL introduces neighborhood states before metapath scoring and aggregation, then feeds path information back through support relations into hypergraph target states. A shared low-rank mapping enables complementary updates as the two views form their representations.
- **Joint modeling of relevance and cumulative support.** To retain connection-count information that normalized attention can obscure, NPCL combines selective and cumulative attention heads, preserving both relative connection importance and relevance-weighted cumulative support.

## Quick start

### 1. Install

Use Python 3.11. A CUDA-enabled GPU is recommended for full experiments, and CPU execution is supported.

Run the following commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The dependencies are PyTorch 2.6.0, NumPy and scikit-learn. For GPU execution, use a PyTorch build compatible with your CUDA environment.

### 2. Check the pipeline

```bash
python -B -m unittest discover -s tests -v
```

The CPU tests use synthetic data to check graph construction, training, validation selection, test prediction and metric computation, including NoncoRNA's rotating-supervision workflow.

### 3. Train and test one fold

```bash
python -m npcl --dataset CTD --fold 1 --device cuda:0
```

This trains one complete fold with the settings in [configs/CTD.json](configs/CTD.json), then evaluates the validation-selected checkpoint on the test split.

## Training and evaluation

Each dataset uses its configuration in [configs/](configs) and the fixed splits in [data/](data). The main pipeline uses:

- five folds, with separate training, validation and test data;
- training associations only for the target-relation propagation graph;
- validation AUROC for checkpoint selection;
- a validation-selected MCC threshold, fixed before test evaluation;
- filtered ranking over all target candidates, excluding other known positives;
- up to 200 training epochs, with early stopping after a minimum of 40 epochs and a patience of 25 validation checks.

PrimeKG, CTD and Open Targets use seed 42, balanced positive/negative classification splits and source-query mini-batches. NoncoRNA uses fold-offset seeds, degree-matched negatives and four rotating supervision partitions. Its support relations are constructed from the current structural training positives.

Run a complete five-fold experiment for any dataset:

```bash
python -m npcl --dataset OpenTargets --device cuda:0
python -m npcl --dataset CTD --device cuda:0
python -m npcl --dataset PrimeKG --device cuda:0
python -m npcl --dataset NoncoRNA --device cuda:0
```

Each command runs the five folds sequentially and aggregates their test results.

| Dataset argument | Source | Target | Mediator | Predicted association |
|:---|:---|:---|:---|:---|
| `OpenTargets` | Drug | Target | Disease | Drug–target |
| `CTD` | Chemical | Gene | Disease | Chemical–gene |
| `PrimeKG` | Drug | Target | Disease | Drug–target |
| `NoncoRNA` | ncRNA | Drug | Phenotype | ncRNA–drug |

Use `--fold 1` through `--fold 5` to run an individual fold, `--device cpu` for CPU execution, or `--data-root` to change the input directory. To save a new experiment separately:

```bash
python -m npcl --dataset PrimeKG --device cuda:0 --output runs/new_experiment
```

Use a new output directory for each run. Set the hidden dimension, fusion rank, dropout and learning rate in the corresponding dataset configuration.

## Output files

By default, a complete experiment produces:

```text
runs/<dataset>/
├── fold1/
│   ├── config.json          # settings used for this fold
│   ├── history.jsonl        # training loss and validation history
│   ├── best.pt              # validation-selected model
│   ├── result.json          # validation/test metrics and MCC threshold
│   └── predictions.npz      # classification logits and ranking scores
├── fold2/
├── fold3/
├── fold4/
├── fold5/
└── summary.json             # five-fold test means and standard deviations
```

Metrics in JSON files are fractions. The console summary displays percentages. Ranking metrics account for ties, and five-fold standard deviations use `ddof=0`.

Checkpoints and predictions are saved during execution and excluded from version control by `.gitignore`.

## Data

The repository includes ready-to-use benchmark inputs and fixed splits:

```text
data/
├── OpenTargets/
├── CTD/
├── PrimeKG/
└── NoncoRNA/
```

Each dataset directory contains:

- `data.npz`: node attributes, node identifiers and types, positive associations, and support relations or evidence records.
- `fold1.npz`–`fold5.npz`: training, validation and test splits, with supervision-rotation assignments for NoncoRNA.

| Dataset | Sources | Targets | Mediators | Positive associations |
|:---|---:|---:|---:|---:|
| Open Targets | 1,249 | 537 | 549 | 2,174 |
| CTD | 697 | 620 | 376 | 9,685 |
| PrimeKG | 784 | 406 | 470 | 3,808 |
| NoncoRNA | 523 | 65 | 102 | 1,970 |

The table summarizes the processed benchmark subsets. Open Targets uses the `openTargetsSafe` inputs. NoncoRNA's archived folds 0–4 correspond to folds 1–5 here.

## Repository layout

```text
.
├── assets/
│   └── methods.png          # manuscript method figure
├── configs/                 # dataset-specific training settings
├── data/                    # prepared inputs and fixed five-fold splits
├── npcl/
│   ├── __main__.py          # experiment entry point and fold aggregation
│   ├── data.py              # data loading and fold-local graph construction
│   ├── model.py             # complete NPCL architecture
│   ├── engine.py            # training, validation selection and test prediction
│   ├── metrics.py           # classification and filtered ranking metrics
│   └── protocol.py          # degree-matched negative sampling
├── tests/
│   └── test_pipeline.py     # lightweight CPU regression tests
└── requirements.txt
```

## Citation

**Neighborhood–Path Complementary Learning with Hypergraphs and Metapaths for Biomedical Association Prediction**

Zhihao Ma, Yu Chen, Xidong Xi, and Guitao Cao.
