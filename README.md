# Multimodal Learning for Drug Response Prediction in Cancer
This coursework submission shows how to rebuild the dataset from source data, reproduce the main modeling results, and run the demo. For the final model and application, see [CellWhisper_GAT_MHA](REPO_URL_PLACEHOLDER).

## Project design
The models use a drug’s molecular graph and a cancer cell line’s gene expression profile to predict the PRISM drug response area under the curve (AUC) for that drug–cell line pair.<br>
Each model has two branches. One encodes the gene expression profile, and the other uses a graph attention network (GAT) to encode the drug’s molecular graph. All model variants use GAT for the molecular branch, following a prior study. The experiments compare five gene expression embedding methods (list to be added) and two ways to combine the embeddings: concatenation and multi-head attention (MHA).<br>
Model names follow the format `gene.expression.embedding_graph.embedding_combine`. The three parts identify the gene expression embedding method, the molecular graph embedding method, and the method used to combine them.<br>
The main model comparison uses the same fixed data split from notebook `09B`. The target adaptation experiments use separate held-out sets of drug–cell line pairs for acquisition and testing.

See [Report.pdf](Report.pdf) for detailed data source, data process methods, model architectures, technical specifications, and performance metrics.

## Setup

These commands are for Ubuntu 24.04 LTS and Python 3.12. They install the CPU build of PyTorch for the quick start, report, and source data preparation.

1. Check your Ubuntu version and install Git and Python 3.12.

   ```bash
   cat /etc/os-release
   sudo apt update
   sudo apt install git python3.12 python3.12-venv
   python3.12 --version
   ```

2. Clone the repository and enter the project folder.

   ```bash
   git clone https://github.com/yinliu-123/data785-prism-drug-response.git
   cd data785-prism-drug-response
   ```

3. Create and activate a virtual environment.

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

4. Install PyTorch and the project dependencies.

   ```bash
   python -m pip install "torch==2.13.0+cpu" --index-url https://download.pytorch.org/whl/cpu
   python -m pip install -r requirements.txt
   ```

5. Extract the demo and report artifacts. Download [grading-repo-artifacts.zip](https://github.com/yinliu-123/data785-prism-drug-response/releases/download/coursework-artifacts-v1/grading-repo-artifacts.zip). Place the ZIP next to `run_project.py`, then run these commands from the project folder.

   ```bash
   .venv/bin/python -m zipfile -e grading-repo-artifacts.zip .
   ls -d demo_inputs/ results/
   ```

   The last command should list both directories.

If you open a new terminal, run `source .venv/bin/activate` from the project folder before running the commands below.

## Quick start

Run these commands from the project folder with the virtual environment active. The demo supports two modes for the five full-cohort models listed below. Both modes score the same eight drug–cell line validation pairs. The bundles in `demo_inputs/` package those pairs in the formats required by the different models.

Use `--model` to select a model. The default is `CellWhisperer_GAT_MHA`. To see the command options, run:

```bash
python run_project.py demo --help
```

### Score with pretrained weights

Add `--pretrained` to load the selected model’s best checkpoint from `results/`. The demo scores the eight validation pairs and checks the predictions against the archived validation output.

```bash
python run_project.py demo --model CellWhisperer_GAT_MHA --pretrained
```

### Run a short training demo

Run the demo without `--pretrained` to start with fresh weights.The demo trains for one epoch on 16 training pairs, with four optimizer steps, scores the same eight validation pairs, and saves the demo weights. This run shows how the training and scoring workflow works. Use the report for full validation metrics.

```bash
python run_project.py demo --model CNN_GAT_MHA
```

Both modes report RMSE on the eight demo validation pairs and write `predictions.csv` and `metrics.json` to a new output directory. Use `--output PATH` to choose that directory.

### Available models

All five models were trained on the full base cohort. Model names follow the `ExpressionBranch_GraphBranch_Fusion` format.

| Model | Best checkpoint epoch |
|---|---:|
| `CNN_GAT_concat` | 28 |
| `CNN_GAT_MHA` | 26 |
| `Transformer_GAT_MHA` | 28 |
| `CellWhisperer_GAT_MHA` | 26 |
| `Geneformer12L_GAT_MHA` | 18 |

## Reproduce the report tables on CPU

From the project folder, run the following command with the virtual environment active:

```bash
python run_project.py report
```

The command reproduces the report tables from archived results without rerunning training or fine-tuning. It creates a new folder under `report_outputs/` with these files:

- **Model training:** `validation_comparison.csv` contains the metrics for [Table X placeholder], recomputed from archived validation predictions and checked against the original run reports. `learning_curves.png` shows the training curves.
- **Fine-tuning:** `adaptation_comparison.csv` contains the recomputed metrics for [Table Y placeholder].

## Rebuild from source

This workflow prepares the training inputs for all five full-cohort models on
CPU. Use the [training notebooks](#train-from-the-rebuilt-bundles) separately
to fit the models.

1. Download [grading-repo-source-data.zip](https://github.com/yinliu-123/data785-prism-drug-response/releases/download/coursework-artifacts-v1/grading-repo-source-data.zip)
   and extract it into the project folder. From that folder, run:

   ```bash
   ls -d run_project.py PRISM__screening/ DepMap_expression/
   ```

   All three paths should be listed. If either folder is missing, check
   whether the ZIP extracted into an extra subfolder.
2. Download the HGNC archive file. Go to [HGNC archive](https://www.genenames.org/download/archive/), scroll to the bottom and find 'Current tab separated hgnc_complete_set file', download the file`hgnc_complete_set.txt' linked to it. This file gets update frequently. The nearest archive version is 'hgnc_complete_set_2026-10-06.txt', look for archive after this one for a exactly reproduce if the file get updated. Store the file under the project folder.
3. Download the files used to generate the CellWhisperer and Geneformer
   embeddings. Replace the example path with the location
   of your 'hgnc_complete_set.txt' and run the script below.
   ```bash
   python scripts/setup_embedding_assets.py --download --hgnc "path/to/hgnc_complete_set.txt"
   ```

On a fresh setup, the script downloads the Geneformer files and the official CellWhisperer checkpoint (about 1.46 GB). It extracts the projection weights required by the rebuild. If you already have the verified projection weights or a local checkpoint, the script will skip the checkpoint download.
Verify that the set up with:

   ```bash
   python scripts/setup_embedding_assets.py
   ```

   To reuse a local copy of the full CellWhisperer checkpoint, add
   `--cellwhisperer-checkpoint PATH` to the setup command. For a cache in a
   different directory, use `--output PATH` when setting up the assets and
   `--model-assets PATH` when rebuilding.
3. Run the rebuild from the same project folder and virtual environment.

   ```bash
   python scripts/rebuild_from_source.py
   ```

The command writes these bundles to `rebuild/training_inputs/colab/`.

| Training bundle | Models |
|---|---|
| `09_base_training_bundle.zip` | `CNN_GAT_concat`, `CNN_GAT_MHA`, `Transformer_GAT_MHA` |
| `15_full_cellwhisperer_bundle.zip` | `CellWhisperer_GAT_MHA` |
| `17_full_geneformer_12l_bundle.zip` | `Geneformer12L_GAT_MHA` |

The verification report is saved to `rebuild/training_inputs/rebuild_verification.json`.

For another rebuild, use `--output PATH` to choose a new output directory.
Pass `--compare PATH` with a directory
containing the original full training ZIPs to check
the rebuilt model inputs against the archived training ZIPs. The comparison
checks the member contents because notebook source, ZIP metadata, and
serialized tensor containers may differ. The command writes its checks to
`rebuild_verification.json`.

### Source inputs

Place the original files in these paths relative to the project root, or
pass a directory with the same layout to `--source-root`.

| Source | Files |
|---|---|
| PRISM Repurposing Secondary Screen | `PRISM__screening/secondary-screen-dose-response-curve-parameters.csv` and `secondary-screen-cell-line-info.csv` |
| DepMap expression and model metadata | `DepMap_expression/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv` and `Model.csv` |
| Project structure decisions | `data/processed/drug_graphs/drug_smiles_manual_supplied.csv` |
| XGDP reference snapshot | `Reference/XGDP_source/landmark_genes.txt`, `source_commit.txt`, and `utils_preproc.py` |
| DepMap raw counts | `DepMap_expression/OmicsExpressionRawReadCountHumanAllGenes.csv` |

For the embedding rebuild, supply the pinned model assets in
`tmp/10_embedding_models/` or pass `--model-assets PATH`. The runner's
`EMBEDDING_ASSETS` list gives the precise filenames and layout. These are the
HGNC mapping snapshot, Geneformer 12L and V1 weights/configs, the three 30M
Geneformer dictionaries, and the extracted CellWhisperer CLIP v1 projection.
The embedding notebooks record checkpoints, revisions, and checksums in their
generated provenance files. The breast TPM and raw-count embedding notebooks
run first to reproduce the cross-check used by the full-cohort embedding work.

### What the rebuild produces

| Notebooks | Output |
|---|---|
| 01 and 02 | PRISM response labels, breast subset, matched DepMap profiles and expression |
| 03 | Ordered 978-gene landmark inputs and gene manifest |
| 04 and 05 | Selected SMILES, graph tables, graph tensors, and matched response pairs |
| 09A and 09B | Seed-42 adaptation pools and fixed tests, then the grouped base split and `09_base_training_bundle.zip` |
| 10, 13, 14, 14B, 16, and 16B | Full-cohort CellWhisperer and Geneformer 12L embeddings and the corresponding training ZIPs |

The base ZIP supplies `pairs_with_splits.csv`, `expression.csv`, and
`graphs.pt` to notebooks 09C, 09D, and 19. The embedding build adds
`cellwhisperer.csv` to the bundle for notebook 15 and `geneformer_12l.csv`
to the bundle for notebook 17. The five full-cohort training notebooks
consume these ZIPs on a GPU runtime. Quick Start includes a compact Geneformer V1 breast pilot bundle.
The full historical breast bundle is separate from this base-cohort rebuild.

`rebuild_source_manifest.json` records the exact source and model-asset
sizes and SHA-256 hashes used in the project. The local verification used
Python 3.12 with the versions in `requirements.txt`. Install those
dependencies in a fresh environment before using the runner outside this
workspace. For a CPU-only setup, use the CPU build of the listed PyTorch
version for your platform.

### Train from the rebuilt bundles

Upload the selected trainer and its matching ZIP to a GPU Colab session.
Use the Files panel to upload the ZIP to session storage, then run the
notebook. The input cell checks the archive before training. The prepared
bundle contains the base train and validation labels. Run the adaptation
notebooks separately using the rebuilt reservation tables.

For a fresh full-length rerun, set the full-mode `max_epochs` to 30 in
notebooks 09C, 09D, or 15. Those local templates are set to 10. Notebooks 17
and 19 already use 30. The original CNN and CellWhisperer runs used
continuations. Their archived notebooks and run configurations preserve the
original procedure. GPU hardware and library differences can affect the
exact training trajectory.

Source catalogs are available from the [Broad PRISM Repurposing resource](https://depmap.org/repurposing/),
the [DepMap data portal](https://depmap.org/portal/download/), and the
[HGNC archive](https://www.genenames.org/download/archive/). Select files that
match the source manifest.
