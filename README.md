# Multimodal Learning for Drug Response Prediction in Cancer
This coursework submission shows how to run the demo， rebuild the dataset from source data, reproduce the main modeling results, and run fine-tune. For the final model and application, see [CellWhisper_GAT_MHA](https://github.com/yinliu-123/CellWhisper_GAT_MHA).

## Project design
The models use a drug’s molecular graph and a cancer cell line’s gene expression profile to predict the PRISM drug response area under the curve (AUC) for that drug–cell line pair.<br>
Each model has two branches. One encodes the gene expression profile, and the other uses a graph attention network (GAT) to encode the drug’s molecular graph. All model variants use GAT for the molecular branch, following a prior study. The experiments compare 4 gene expression embedding methods including CNN, transformer, pretrained model Geneformer and pretrained model CellWhisper and two ways to combine the embeddings: concatenation and multi-head attention (MHA).<br>
Model names follow the format `gene.expression.embedding_graph.embedding_combine`. The three parts identify the gene expression embedding method, the molecular graph embedding method, and the method used to combine them.<br>
The main model comparison uses the same fixed data split from notebook `09B`. The target adaptation experiments use separate held-out sets of drug–cell line pairs for acquisition and testing.

See [Reports.pdf](Reports.pdf) for detailed data sources, preprocessing methods, model architectures, technical specifications, and performance metrics.

## Setup

These commands are for Ubuntu 24.04 LTS and Python 3.12. Other Linux distributions with Python 3.12 can follow the same steps, but the package installation commands may differ. They install the CPU build of PyTorch for the quick start, report, and source data preparation.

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

5. Extract the demo and report artifacts. Download [grading-repo-artifacts-full-cohort.zip](https://github.com/yinliu-123/data785-prism-drug-response/releases/download/coursework-artifacts-v1/grading-repo-artifacts-full-cohort.zip). Place the ZIP next to `run_project.py`, then run these commands from the project folder.

   ```bash
   .venv/bin/python -m zipfile -e grading-repo-artifacts-full-cohort.zip .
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

- **Model training:** `validation_comparison.csv` contains the metrics for Table 2, recomputed from archived validation predictions and checked against the original run reports. `learning_curves.png` shows the training curves.
- **Fine-tuning:** `adaptation_comparison.csv` contains the recomputed metrics in Table 3 and [full fine-tuning results](reports/fine_tuning_results.csv) for every archived target and label budget. 

## Rebuild from source

This workflow prepares the training inputs for all five full-cohort models on
CPU. 

1. Download [grading-repo-source-data.zip](https://github.com/yinliu-123/data785-prism-drug-response/releases/download/coursework-artifacts-v1/grading-repo-source-data.zip)
   and place it alongside `run_project.py`. From the project folder with the
   virtual environment active, extract the ZIP and check the resulting paths:

   ```bash
   python -m zipfile -e grading-repo-source-data.zip .
   ls -d run_project.py PRISM__screening/ DepMap_expression/
   ```

   All three paths should be listed. If either folder is missing, check
   whether the ZIP extracted into an extra subfolder.
2. Download [grading-repo-embedding-assets.zip](https://github.com/yinliu-123/data785-prism-drug-response/releases/download/coursework-artifacts-v1/grading-repo-embedding-assets.zip)
   and place it alongside `run_project.py`. It contains the exact HGNC
   snapshot, Geneformer files, and CellWhisperer projection weights used for
   the rebuild. From the project folder with the virtual environment active,
   extract the ZIP and verify its files against the project manifest:

   ```bash
   python -m zipfile -e grading-repo-embedding-assets.zip .
   python scripts/setup_embedding_assets.py
   ```

   The verification command should report `All 9 assets verified` in
   `tmp/10_embedding_models/`.
3. Run the rebuild from the same project folder and virtual environment.
   This may take 10–15 minutes.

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

The repository includes the manual SMILES file and XGDP reference files needed for the data rebuild. See
[`rebuild_source_manifest.json`](rebuild_source_manifest.json) for the exact
input filenames and checksums. 

### What the rebuild produces

| Notebooks | Output |
|---|---|
| 01 and 02 | PRISM drug response labels and matched DepMap expression profiles for the full and breast cohorts |
| 03 | Expression inputs for 978 landmark genes and a manifest that records their order |
| 04 and 05 | Selected SMILES, molecular graph tables and tensors, and drug–cell line pairs linked to those graphs |
| 09A | Fine-tuning cohorts reserved with seed 42, including target assignments, acquisition candidates and labels, and fixed test labels |
| 09B | `09_base_training_bundle.zip` contains split assignments (`pairs_with_splits.csv`), landmark gene expression (`expression.csv`), landmark gene order (`landmark_gene_manifest.csv`), molecular graph tensors (`graphs.pt`), `protocol.json`, `manifest.json`, and `09C_source.ipynb`. |
| 10 and 13 | Breast-cohort embeddings for comparing TPM and raw-count inputs |
| 14 and 14B | `15_full_cellwhisperer_bundle.zip` contains `pairs_with_splits.csv`, `expression.csv`, `landmark_gene_manifest.csv`, `graphs.pt`, full-cohort CellWhisperer embeddings (`cellwhisperer.csv`), `embedding_provenance.json`, `protocol.json`, `manifest.json`, and `15_source.ipynb`. |
| 16 and 16B | `17_full_geneformer_12l_bundle.zip` contains `pairs_with_splits.csv`, `expression.csv`, `landmark_gene_manifest.csv`, `graphs.pt`, full-cohort Geneformer 12L embeddings (`geneformer_12l.csv`), `embedding_provenance.json`, `protocol.json`, `manifest.json`, and `17_source.ipynb`. |

The rebuild prepares these inputs on CPU. The five training notebooks use the resulting bundles in a separate GPU runtime.

See [`rebuild_source_manifest.json`](rebuild_source_manifest.json) for the filenames, sizes, and SHA-256 checksums of the original source files and embedding assets.

### Train from the rebuilt bundles

Choose a model from the table. The notebooks are in `notebooks/`, and the rebuild writes the training bundles to `rebuild/training_inputs/colab/`.

| Model | Training notebook | Training bundle |
|---|---|---|
| `CNN_GAT_concat` | `09C_colab_base_training.ipynb` | `09_base_training_bundle.zip` |
| `CNN_GAT_MHA` | `09D_colab_base_cross_attention.ipynb` | `09_base_training_bundle.zip` |
| `Transformer_GAT_MHA` | `19_colab_base_landmark_transformer_mha.ipynb` | `09_base_training_bundle.zip` |
| `CellWhisperer_GAT_MHA` | `15_colab_full_cellwhisperer_mha.ipynb` | `15_full_cellwhisperer_bundle.zip` |
| `Geneformer12L_GAT_MHA` | `17_colab_full_geneformer_12l_mha.ipynb` | `17_full_geneformer_12l_bundle.zip` |

#### Example: Train `Transformer_GAT_MHA` in Google Colab

1. **Open the notebook.** In [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook** and select `notebooks/19_colab_base_landmark_transformer_mha.ipynb`.
2. **Select a GPU.** Choose **Runtime → Change runtime type**, select **T4 GPU** if available, and connect to the runtime.

   A full 30-epoch run can take about two hours on a T4 and may be interrupted
   on the free tier. For a shorter free-tier run, change `max_epochs` from `30`
   to `10` in the `'full'` configuration before running the notebook. This
   still trains on the full training split, but the checkpoint and validation
   metrics may differ from the reported run. [Colab resource limits](https://research.google.com/colaboratory/faq.html#resource-limits)

3. **Upload the bundle.** Open the **Files** panel in the left sidebar and click **Upload to session storage**. Select `rebuild/training_inputs/colab/09_base_training_bundle.zip` from your computer. Wait for the upload to finish. The notebook expects the ZIP at `/content/09_base_training_bundle.zip` and checks it before extracting it.
4. **Train the model.** Leave `RUN_MODE = 'full'` and `RESUME_RUN = None` for a new training run. Choose **Runtime → Run all**. The notebook trains on the full base split up to the `max_epochs` limit, with early stopping. Set `RUN_MODE = 'smoke'` before running if you want a one-epoch check on a small subset.
5. **Find and export the results.** Training saves its outputs in a new timestamped folder under `/content/xgdp19_results/`. The final notebook cell exports two ZIPs alongside that folder:
   - `*_best_weights_reports.zip` contains the best checkpoint, validation predictions, and run reports.
   - `*_full.zip` contains the full run directory, including the optimizer checkpoints needed to resume training.
6. **Download the ZIP you need.** In the **Files** panel, open `xgdp19_results`, then use the menu next to the ZIP and select **Download**. Download it before ending the session because Colab runtime storage is temporary.

The other notebooks follow the same workflow with their matching bundles and result folders. For a fresh 30-epoch run with 09C, 09D, or 15, set `max_epochs` to `30` in the `full` configuration before running. Notebooks 17 and 19 already use that setting.

### Fine-tune CellWhisperer on reserved targets

Fine-tuning loads the pretrained CellWhisperer weights from the demo and report
ZIP and uses data produced by [Rebuild from source](#rebuild-from-source).
You can skip [Train from the rebuilt bundles](#train-from-the-rebuilt-bundles).

The [full fine-tuning results](reports/fine_tuning_results.csv) list fixed-test
RMSE and MAE for every archived target and label budget. The demo and report ZIP
from [Setup](#setup) includes each run's fixed-test predictions, selected pairs,
per-seed metrics, and protocol under `results/`.

Each experiment starts from the archived epoch-26 CellWhisperer checkpoint.
It compares the frozen base model with regression heads fine-tuned using
uncertainty sampling and 20 independent random draws (seeds 42–61). Seed 42
is the primary random comparison. Both methods use the same label budget and
are evaluated on the same reserved test pairs.

| Experiment | Analysis notebook | Archived label budgets per target and method | Runner options |
|---|---|---:|---|
| Known drugs | [20](notebooks/20_known_drug_cellwhisperer_adaptation.ipynb) | 10 | `--kind known --axis graph_id --budget 10` |
| Known cell lines | [21](notebooks/21_known_cell_line_cellwhisperer_adaptation.ipynb) | 10, 25 | `--kind known --axis depmap_id --budget 10` or `--budget 25` |
| Held-out drug | [22](notebooks/22_new_drug_cellwhisperer_adaptation.ipynb) | 25, 50 | `--kind new --axis graph_id --budget 25` or `--budget 50` |
| Held-out cell line | [23](notebooks/23_new_cell_line_cellwhisperer_adaptation.ipynb) | 50, 100 | `--kind new --axis depmap_id --budget 50` or `--budget 100` |

#### Example: Fine-tune on the held-out drug with 25 labels

1. Complete [Setup](#setup), including extracting the demo and report ZIP into
   the project folder. The runner loads the archived checkpoint and its
   reference predictions from `results/`.
2. Complete [Rebuild from source](#rebuild-from-source). The runner reads the
   seed-42 acquisition and test splits, the CellWhisperer bundle and full
   expression embeddings, and the held-out drug's molecular graph from the
   rebuild output.
3. From the project folder with the virtual environment active, run the
   following command on CPU. If you chose a different rebuild directory, pass
   that path to `--rebuild-dir`.

   ```bash
   python scripts/run_known_drug_cellwhisperer_adaptation.py \
     --rebuild-dir rebuild/training_inputs \
     --kind new --axis graph_id --budget 25 \
     --output rebuild/adaptation/new_drug_budget25
   ```

4. Open `rebuild/adaptation/new_drug_budget25/summary.csv` to compare the
   frozen model, uncertainty sampling, and random sampling. The same folder
   contains the adapted heads (`adapted_heads.pt`), selected pairs
   (`selected_pairs.csv`), and test predictions (`fixed_test_predictions.csv`).
   Use a new `--output` directory for each rerun. To run another experiment,
   substitute the options from the table and choose a matching output path.
