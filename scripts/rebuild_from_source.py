"""Rebuild the training bundles for all five full-cohort PRISM models."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'rebuild' / 'training_inputs'
NOTEBOOK_STEPS = ('01_', '02_', '03_', '04_', '05_', '09A_', '09B_',
                  '10_', '13_', '14_', '14B_', '16_', '16B_')
SOURCE_INPUTS = (
    'PRISM__screening/secondary-screen-dose-response-curve-parameters.csv',
    'PRISM__screening/secondary-screen-cell-line-info.csv',
    'DepMap_expression/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv',
    'DepMap_expression/Model.csv',
    'DepMap_expression/OmicsExpressionRawReadCountHumanAllGenes.csv',
    'Reference/XGDP_source/landmark_genes.txt',
    'Reference/XGDP_source/source_commit.txt',
    'Reference/XGDP_source/utils_preproc.py',
    'data/processed/drug_graphs/drug_smiles_manual_supplied.csv',
)
TRAINERS = (
    '09C_colab_base_training.ipynb',
    '09D_colab_base_cross_attention.ipynb',
    '15_colab_full_cellwhisperer_mha.ipynb',
    '17_colab_full_geneformer_12l_mha.ipynb',
    '19_colab_base_landmark_transformer_mha.ipynb',
)
EMBEDDING_ASSETS = (
    'hgnc_complete_set.txt',
    'geneformer-12L-30M/config.json',
    'geneformer-12L-30M/pytorch_model.bin',
    'Geneformer-V1-10M/config.json',
    'Geneformer-V1-10M/model.safetensors',
    'cellwhisperer_projection.pt',
    'geneformer/gene_dictionaries_30m/ensembl_mapping_dict_gc30M.pkl',
    'geneformer/gene_dictionaries_30m/gene_median_dictionary_gc30M.pkl',
    'geneformer/gene_dictionaries_30m/token_dictionary_gc30M.pkl',
)
BASE_ARCHIVE = '09_base_training_bundle.zip'
BASE_MEMBERS = ('pairs_with_splits.csv', 'expression.csv', 'landmark_gene_manifest.csv', 'graphs.pt')
EMBEDDING_ARCHIVES = {
    '15_full_cellwhisperer_bundle.zip': 'cellwhisperer.csv',
    '17_full_geneformer_12l_bundle.zip': 'geneformer_12l.csv',
}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy_input(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def execute_notebook(path):
    document = json.loads(path.read_text(encoding='utf-8-sig'))
    namespace = {'display': lambda *_args, **_kwargs: None}
    start = perf_counter()
    print(f'Running {path.name}', flush=True)
    for index, cell in enumerate(document['cells']):
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source'])
            exec(compile(source, f'{path} cell {index}', 'exec'), namespace)
    print(f'Finished {path.name} in {perf_counter() - start:.1f} s', flush=True)


def verify_bundle(path, expected_members, reference):
    import io
    import pandas as pd
    import torch

    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f'ZIP integrity check failed: {path}')
        manifest = json.loads(archive.read('manifest.json'))
        for member, expected in manifest.items():
            if hashlib.sha256(archive.read(member)).hexdigest() != expected:
                raise ValueError(f'Invalid bundled hash: {path} / {member}')
        if not set(expected_members) <= manifest.keys():
            raise ValueError(f'Missing model inputs in {path}')
        pairs = pd.read_csv(io.BytesIO(archive.read('pairs_with_splits.csv')))
        assert pairs.split.value_counts().to_dict() == {'train': 604956, 'validation': 31822}
        assert pairs.groupby(['graph_id', 'depmap_id']).split.nunique().max() == 1
        if reference is None:
            return {'sha256': sha256(path), 'split_counts': pairs.split.value_counts().to_dict()}
        with zipfile.ZipFile(reference) as saved:
            modes = {}
            for member in expected_members:
                actual = archive.read(member)
                expected = saved.read(member)
                if actual == expected:
                    modes[member] = 'byte-identical'
                elif member == 'graphs.pt':
                    load = lambda data: torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
                    left, right = load(actual), load(expected)
                    assert left.keys() == right.keys()
                    for key in left:
                        assert left[key].keys() == right[key].keys()
                        for field in left[key]:
                            assert torch.equal(left[key][field], right[key][field]), (key, field)
                    modes[member] = 'identical tensors'
                else:
                    pd.testing.assert_frame_equal(
                        pd.read_csv(io.BytesIO(actual)), pd.read_csv(io.BytesIO(expected)),
                        check_exact=member not in EMBEDDING_ARCHIVES.values(), rtol=1e-5, atol=1e-7,
                    )
                    modes[member] = 'same parsed values within configured tolerance'
            return {'sha256': sha256(path), 'reference': str(reference), 'members': modes}


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT,
                        help='New rebuild directory (default: rebuild/training_inputs in the repository).')
    parser.add_argument('--source-root', type=Path, default=ROOT, help='Directory holding source inputs.')
    parser.add_argument('--model-assets', type=Path, help='Directory with the pinned embedding assets.')
    parser.add_argument('--compare', type=Path, help='Directory holding reference training ZIPs.')
    args = parser.parse_args()
    source = args.source_root.resolve()
    output = args.output.resolve()
    reference = args.compare.resolve() if args.compare else None
    assets = (args.model_assets or source / 'tmp/10_embedding_models').resolve()
    inputs = {name: source / name for name in SOURCE_INPUTS}
    inputs.update({f'tmp/10_embedding_models/{name}': assets / name for name in EMBEDDING_ASSETS})
    missing = [str(path) for path in inputs.values() if not path.is_file()]
    if missing:
        parser.error('Missing source inputs:\n  ' + '\n  '.join(missing))
    archives = {BASE_ARCHIVE: BASE_MEMBERS}
    archives.update({name: (*BASE_MEMBERS, member) for name, member in EMBEDDING_ARCHIVES.items()})
    if reference:
        for name in archives:
            if not (reference / name).is_file():
                parser.error(f'Missing reference ZIP: {reference / name}')
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f'Output already exists: {output}. Choose a new directory with --output PATH.')
    for name, path in inputs.items():
        copy_input(path, output / name)
    for name in ('PROJECT_CONTEXT.md', 'scripts/xgdp_atom_features.py'):
        copy_input(ROOT / name, output / name)
    for name in TRAINERS:
        copy_input(ROOT / 'notebooks' / name, output / 'notebooks' / name)

    # Existing local installs use these paths. A clean install uses its environment.
    for path in (ROOT / '.project_packages', ROOT / '.project_packages/transcriptome_embeddings'):
        if path.is_dir():
            sys.path.append(str(path))
    os.chdir(output)
    for prefix in NOTEBOOK_STEPS:
        path, = (ROOT / 'notebooks').glob(f'{prefix}*.ipynb')
        execute_notebook(path)

    summary = {
        name: verify_bundle(output / 'colab' / name, members, reference / name if reference else None)
        for name, members in archives.items()
    }
    (output / 'rebuild_verification.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
