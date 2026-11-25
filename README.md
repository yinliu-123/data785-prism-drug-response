# Multimodal Learning for Drug Response Prediction in Cancer
This coursework submission shows how to rebuild the dataset from source data, reproduce the main modeling results, and run the demo. For the final model and application, see [CellWhisper_GAT_MHA](REPO_URL_PLACEHOLDER).

## Project design
The models use a drug’s molecular graph and a cancer cell line’s gene expression profile to predict the PRISM drug response area under the curve (AUC) for that drug–cell line pair.<br>
Each model has two branches. One encodes the gene expression profile, and the other uses a graph attention network (GAT) to encode the drug’s molecular graph. All model variants use GAT for the molecular branch, following a prior study. The experiments compare five gene expression embedding methods (list to be added) and two ways to combine the embeddings: concatenation and multi-head attention (MHA).<br>
Model names follow the format `gene.expression.embedding_graph.embedding_combine`. The three parts identify the gene expression embedding method, the molecular graph embedding method, and the method used to combine them.<br>
The main model comparison uses the same fixed data split from notebook `09B`. The target adaptation experiments use separate held-out sets of drug–cell line pairs for acquisition and testing.

See [Report.pdf](Report.pdf) for detailed data source, data process methods, model architectures, technical specifications, and performance metrics.

## Setup

These Windows instructions set up the quick start, report, and source data
preparation. You can complete these steps without a GPU.

1. Install [Python 3.12](https://www.python.org/downloads/) if you do not
   already have it.
2. Clone the repository to download a copy of the project. Install
   [Git for Windows](https://git-scm.com/download/win) if you do not have Git.
   In File Explorer, open the folder where you want to keep the project. Click
   the address bar, type `powershell`, and press Enter. Paste the command
   below into PowerShell and press Enter. Wait for it to create the
   `data785-prism-drug-response` folder.

   ```powershell
   git clone https://github.com/yinliu-123/data785-prism-drug-response.git
   ```

3. In File Explorer, open the project folder that contains `run_project.py`
   and `requirements.txt`. Click the address bar, type `powershell`, and press
   Enter. This opens PowerShell in the project folder.
4. Paste the command below into PowerShell and press Enter. It creates a
   folder named `.venv` for this project's Python packages.

   ```powershell
   py -3.12 -m venv .venv
   ```

5. Paste the next command and press Enter. It installs the CPU build of
   PyTorch. Wait for the PowerShell prompt to return before continuing.

   ```powershell
   .\.venv\Scripts\python.exe -m pip install "torch==2.13.0+cpu" --index-url https://download.pytorch.org/whl/cpu
   ```

6. Paste the next command and press Enter. It installs the remaining packages
   listed in `requirements.txt`.

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

When you run commands from the sections below, replace the opening `python`
with `.\.venv\Scripts\python.exe` so the commands use the packages you just
installed. On macOS or Linux, the executable inside an existing `.venv` is
`./.venv/bin/python`.

The local submission checkout already contains the demo and report artifacts.
For a fresh clone, extract the separately supplied artifact ZIP into the
repository root so `demo_inputs/` and `results/` sit next to `run_project.py`.

## Quick start

From the project folder, use the local Python environment with PyTorch,
PyTorch Geometric, NumPy, and pandas. These demos use the compact bundles in
`demo_inputs/` and the archived best weights in `results/`.

```powershell
python run_project.py demo --help
python run_project.py demo --model CNN_GAT_MHA
python run_project.py demo --model CellWhisperer_GAT_MHA --pretrained
```

Model names follow `ExpressionBranch_GraphBranch_Fusion`. Choose the model using
`--model`. The default is `CellWhisperer_GAT_MHA`. Add `--pretrained` to score
with the selected experiment's best checkpoint.

| Model | Reference cohort | Best checkpoint epoch |
|---|---|---:|
| `CNN_GAT_concat` | Full base | 28 |
| `CNN_GAT_MHA` | Full base | 26 |
| `Transformer_GAT_MHA` | Full base | 28 |
| `CellWhisperer_GAT_MHA` | Full base | 26 |
| `Geneformer12L_GAT_MHA` | Full base | 18 |
| `GeneformerV1_GAT_MHA` | Breast pilot | 10 |

Fresh mode takes four optimizer steps on 16 training pairs, then scores eight
validation pairs and saves demo weights. Pretrained mode scores the same eight
pairs for the selected model and checks the predictions against the archived
validation output. The demo RMSE applies to those eight pairs. Each invocation
writes `predictions.csv` and `metrics.json` to a new results directory. Use
`--output` to specify a new directory yourself.

## Reproduce the report tables on CPU

```powershell
python run_project.py report
```

This recomputes RMSE, Pearson correlation, and R-squared from the archived
validation predictions and checks them against the original run reports.
It writes `validation_comparison.csv`, `learning_curves.png`, and
`adaptation_comparison.csv` to a new folder under `report_outputs/`.
The adaptation table includes the frozen model, uncertainty sampling,
the primary random draw, and the mean across twenty random draws.
Notebooks 20â€“23 walk through the fine-tuning analyses. Their default
mode opens the saved evidence. To rerun adaptation, stage the rebuilt
CellWhisperer bundle under `colab/`, the rebuilt known-target split and
graph tensors under `data/processed/`, and the full CellWhisperer
embedding matrix under `results/full_raw_count_cellwhisperer/` using
the same relative paths as in the rebuild output.

## Rebuild from source

Quick Start uses archived inputs. To regenerate the full-cohort training
inputs from the original data, run the preparation notebooks in a fresh output
directory with the rebuild command below. This step runs on CPU and does not
train the response models.

```powershell
python scripts/rebuild_from_source.py --output rebuild/base
python scripts/rebuild_from_source.py --output rebuild/embeddings --with-embeddings
```

Use a new output directory each time. Pass `--compare PATH` with a directory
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
| DepMap raw counts, embedding rebuild only | `DepMap_expression/OmicsExpressionRawReadCountHumanAllGenes.csv` |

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
| 10, 13, 14, 14B, 16, and 16B, with embeddings enabled | Full-cohort CellWhisperer and Geneformer 12L embeddings and the corresponding training ZIPs |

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
match the source manifest. The setup command below prepares the model assets before the embedding rebuild.

### Set up embedding assets

If you already have the project cache, verify it locally:

```powershell
python scripts/setup_embedding_assets.py
```

To populate an empty cache, provide the exact HGNC snapshot matching
`rebuild_source_manifest.json`. The optional download flag fetches missing
Geneformer files and the official CellWhisperer checkpoint. The setup
extracts just the projection tensors from that checkpoint. The upstream
checkpoint download is about 1.46 GB. To use an existing copy, pass
`--cellwhisperer-checkpoint PATH`.

```powershell
python scripts/setup_embedding_assets.py --download --hgnc "path/to/hgnc_complete_set.txt"
python scripts/rebuild_from_source.py --output rebuild/embeddings --with-embeddings
```

Setup checks each file against the manifest before placing it in
`tmp/10_embedding_models/`. Use `--output PATH` to stage elsewhere, and pass
the same path to the rebuild with `--model-assets PATH`. Prep and download
are separate from model training.
