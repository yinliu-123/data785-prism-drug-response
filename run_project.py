"""Command-line entry point for the PRISM drug-response project."""
import argparse
import ast
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
from tempfile import mkdtemp
import zipfile



ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Experiment:
    notebook: str
    bundle: str
    expression: str
    run: str
    variant: str


BASE_BUNDLE = '09_base_training_bundle.zip'
MODELS = {
    'CNN_GAT_concat': Experiment(
        '09C_colab_base_training.ipynb', BASE_BUNDLE, 'expression.csv',
        '2026-11-23_125119_prism_base_token_concat_full_seed42_8976d8_to_epoch30', 'concat'),
    'CNN_GAT_MHA': Experiment(
        '09D_colab_base_cross_attention.ipynb', BASE_BUNDLE, 'expression.csv',
        '2026-11-23_134437_prism_base_cross_attention_full_seed42_29dc35_to_epoch30', 'cross_attention'),
    'Transformer_GAT_MHA': Experiment(
        '19_colab_base_landmark_transformer_mha.ipynb', BASE_BUNDLE, 'expression.csv',
        '2026-11-24_112307_prism_base_landmark_transformer_mha_full_seed42_e9168b', 'transformer'),
    'CellWhisperer_GAT_MHA': Experiment(
        '15_colab_full_cellwhisperer_mha.ipynb', '15_full_cellwhisperer_bundle.zip', 'cellwhisperer.csv',
        '2026-11-23_223256_full_cellwhisperer_mha_full_seed42_cfb7a9_cap30', 'cellwhisperer'),
    'Geneformer12L_GAT_MHA': Experiment(
        '17_colab_full_geneformer_12l_mha.ipynb', '17_full_geneformer_12l_bundle.zip', 'geneformer_12l.csv',
        '2026-11-24_085250_full_geneformer_12l_mha_full_seed42_d3198f', 'geneformer_12l'),
    'GeneformerV1_GAT_MHA': Experiment(
        '12_colab_breast_geneformer_v1_mha.ipynb', '12_breast_geneformer_v1_bundle.zip', 'geneformer_v1.csv',
        '2026-11-23_203219_breast_geneformer_v1_mha_full_seed42_5ee583', 'geneformer_v1'),
}


def build_model(experiment, embeddings, torch):
    from torch import nn
    from torch.nn import functional as F
    from torch_geometric.nn import GATConv
    from torch_geometric.utils import to_dense_batch

    path = ROOT / 'notebooks' / experiment.notebook
    cells = json.loads(path.read_text(encoding='utf-8-sig'))['cells']
    scope = dict(torch=torch, nn=nn, F=F, GATConv=GATConv, to_dense_batch=to_dense_batch)
    exec(compile(''.join(cells[3]['source']), str(path), 'exec'), scope)
    factory = scope['TokenInteractionModel']
    variant = experiment.variant
    if variant in ('concat', 'cross_attention'):
        return factory(fusion=variant)
    template = factory(fusion='cross_attention')
    scope.update(INITIAL=template.state_dict(), DEVICE=torch.device('cpu'),
                 feature_frames={variant: embeddings})
    constructor = next(node for node in ast.parse(''.join(cells[4]['source'])).body
                       if isinstance(node, ast.FunctionDef) and node.name == 'new_model')
    exec(compile(ast.Module(body=[constructor], type_ignores=[]), str(path), 'exec'), scope)
    return scope['new_model'](variant)


def demo(args):
    import numpy as np
    import pandas as pd
    import torch

    from scripts.run_known_drug_cellwhisperer_adaptation import (
        batch_features,
    )
    from torch_geometric.data import Data

    torch.manual_seed(42)
    torch.set_num_threads(2)
    experiment = MODELS[args.model]
    run = ROOT / 'results' / experiment.run / experiment.variant
    with zipfile.ZipFile(ROOT / 'demo_inputs' / experiment.bundle) as archive:
        manifest = json.loads(archive.read('manifest.json'))

        def read_input(name):
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != manifest[name]:
                raise ValueError(f'Input hash mismatch: {name}')
            return io.BytesIO(data)

        pairs = pd.read_csv(read_input('pairs_with_splits.csv'))
        train = pairs.loc[pairs.split.eq('train')].sort_values('pair_order').head(16)
        val = pairs.loc[pairs.split.eq('validation')].sort_values('pair_order').head(8)
        assert (len(train), len(val)) == (16, 8)
        assert train.merge(val, on=['graph_id', 'depmap_id']).empty
        embeddings = pd.read_csv(read_input(experiment.expression), index_col=0)
        raw = torch.load(read_input('graphs.pt'), map_location='cpu', weights_only=True)
    graph_ids = set(train.graph_id) | set(val.graph_id)
    graphs = {key: Data(x=raw[key]['x'].float(), edge_index=raw[key]['edge_index'].long())
              for key in graph_ids}

    model = build_model(experiment, embeddings, torch)
    if args.pretrained:
        checkpoint = torch.load(run / 'checkpoints/best_weights.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'], strict=True)
    mode = 'pretrained' if args.pretrained else 'fresh'
    if args.output is None:
        results = ROOT / 'results'
        out = Path(mkdtemp(prefix=f'cpu_demo_{args.model}_{mode}_', dir=results))
    else:
        out = args.output
        out.mkdir(parents=True, exist_ok=False)
    if not args.pretrained:
        model.requires_grad_(True).train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        for start in range(0, len(train), 4):
            rows = train.iloc[start:start + 4]
            graph, expression = next(batch_features(rows, graphs, embeddings))
            target = torch.tensor(rows.auc.to_numpy(), dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(graph, expression), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        torch.save({'model': model.state_dict(), 'training_rows': len(train),
                    'optimizer_steps': 4, 'model_name': args.model}, out / 'demo_weights.pt')

    model.eval()
    with torch.inference_mode():
        graph, expression = next(batch_features(val, graphs, embeddings))
        predictions = model(graph, expression).numpy()
    assert np.isfinite(predictions).all()
    summary = dict(model=args.model, mode=mode, device='cpu', training_rows=0 if args.pretrained else len(train),
                   validation_rows=len(val), rmse=float(np.sqrt(np.mean((predictions - val.auc)**2))))
    if args.pretrained:
        keys = ['broad_id', 'depmap_id', 'graph_id']
        reference = pd.read_csv(run / 'predictions/validation_best.csv')
        expected = val[keys].merge(reference[keys + ['predicted_auc']], on=keys,
                                   how='left', validate='one_to_one').predicted_auc.to_numpy()
        np.testing.assert_allclose(predictions, expected, atol=3e-5, rtol=1e-5)
        summary.update(checkpoint_epoch=checkpoint['epoch'], max_reference_difference=float(np.max(abs(predictions - expected))))
    val.assign(predicted_auc=predictions).to_csv(out / 'predictions.csv', index=False)
    (out / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(f'Saved outputs to {out}')



def report_results(args):
    from scripts.generate_report import generate_report

    output = args.output
    if output is None:
        outputs = ROOT / 'report_outputs'
        outputs.mkdir(exist_ok=True)
        output = Path(mkdtemp(prefix='report_', dir=outputs))
        output.rmdir()
    generate_report(ROOT, MODELS, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('demo', help='Run a small drug-response demo on CPU.')
    command.add_argument('--model', choices=MODELS, default='CellWhisperer_GAT_MHA')
    command.add_argument('--pretrained', action='store_true', help="Use the selected model's archived best weights.")
    command.add_argument('--output', type=Path, help='Path to a new output directory.')
    command.set_defaults(run=demo)
    report = commands.add_parser('report', help='Regenerate comparison tables and learning curves.')
    report.add_argument('--output', type=Path, help='Path to a new report directory.')
    report.set_defaults(run=report_results)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
