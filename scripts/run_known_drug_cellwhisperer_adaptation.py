"""Run fixed-budget CellWhisperer fine-tuning for known or held-out targets."""
import argparse
import ast
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.project_packages').is_dir():
    sys.path.append(str(ROOT / '.project_packages'))
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATConv
from torch_geometric.utils import to_dense_batch

KEYS = ['experiment', 'graph_id', 'depmap_id']
PAIR = ['graph_id', 'depmap_id']
BASE = ROOT / 'results/2026-11-23_223256_full_cellwhisperer_mha_full_seed42_cfb7a9_cap30'
NOTEBOOK = ROOT / 'notebooks/15_colab_full_cellwhisperer_mha.ipynb'
CHECKPOINT = BASE / 'cellwhisperer/checkpoints/best_weights.pt'
BUDGET = 10
MC_PASSES = 50
MC_SEED = 42
RANDOM_SEEDS = tuple(range(42, 62))
STEPS = 50
LR = 1e-4
L2 = 0.1


def load_base(*, pretrained=True):
    # Reuse the exact architecture and adapter constructor from the training notebook.
    scope = dict(torch=torch, nn=nn, F=F, GATConv=GATConv, to_dense_batch=to_dense_batch)
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    source = lambda index: ''.join(notebook['cells'][index]['source'])
    exec(compile(source(3), str(NOTEBOOK), 'exec'), scope)
    adapter = next(node for node in ast.parse(source(4)).body
                   if isinstance(node, ast.FunctionDef) and node.name == 'new_model')
    template = scope['TokenInteractionModel'](fusion='cross_attention')
    scope.update(INITIAL=template.state_dict(), DEVICE=torch.device('cpu'),
                 feature_frames={'cellwhisperer': np.empty((0, 2048))})
    exec(compile(ast.Module(body=[adapter], type_ignores=[]), str(NOTEBOOK), 'exec'), scope)
    model = scope['new_model']('cellwhisperer')
    if pretrained:
        checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
        assert checkpoint['epoch'] == 26 and checkpoint['fusion'] == 'cellwhisperer'
        model.load_state_dict(checkpoint['model'], strict=True)
    return model.requires_grad_(False).eval()


def batch_features(rows, graphs, embeddings):
    yield from (
        (Batch.from_data_list([graphs[x] for x in subset.graph_id]),
         torch.from_numpy(embeddings.loc[subset.depmap_id].to_numpy(dtype=np.float32))[:, None, :])
        for start in range(0, len(rows), 32)
        for subset in [rows.iloc[start:start + 32]]
    )


@torch.no_grad()
def fused_features(model, batches, stochastic=False):
    model.train(stochastic)
    values = []
    for graph, expression in batches:
        drug, valid = model.drug_encoder(graph)
        cell = model.cell_encoder(expression)
        drug, cell, _ = model.fusion(drug, cell, valid)
        drug_mean = drug.masked_fill(~valid[..., None], 0).sum(1) / valid.sum(1, keepdim=True)
        values.append(torch.cat([drug_mean, cell.mean(1)], dim=1))
    return torch.cat(values)


@torch.no_grad()
def uncertainty(model, batches, seed):
    torch.manual_seed(seed)
    draws = torch.stack([model.head(fused_features(model, batches, stochastic=True)).flatten()
                         for _ in range(MC_PASSES)])
    model.eval()
    return draws.std(0, unbiased=True).numpy()


def fit_head(model, features, auc):
    from copy import deepcopy
    head = deepcopy(model.head).requires_grad_(True).eval()
    origin = [param.detach().clone() for param in head.parameters()]
    optimizer = torch.optim.Adam(head.parameters(), lr=LR)
    observed = torch.tensor(auc, dtype=torch.float32)
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        mse = F.mse_loss(head(features).flatten(), observed)
        anchor = sum((param - initial).square().sum()
                     for param, initial in zip(head.parameters(), origin, strict=True))
        loss = mse + L2 * anchor
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
    return head


def rmse(values):
    return float(np.sqrt(np.mean(np.square(values))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rebuild-dir', type=Path, default=ROOT,
                        help='Directory containing the rebuilt training inputs (default: project root).')
    parser.add_argument('--axis', choices=['graph_id', 'depmap_id'], default='graph_id')
    parser.add_argument('--kind', choices=['known', 'new'], default='known')
    parser.add_argument('--budget', type=int, default=BUDGET)
    args = parser.parse_args()
    budget = args.budget
    out = args.output
    axis = args.axis
    kind = args.kind
    target_column = 'drug' if axis == 'graph_id' else 'cell_line'
    split = args.rebuild_dir / 'data/processed/target_adaptation_seed42'
    bundle = args.rebuild_dir / 'colab/15_full_cellwhisperer_bundle.zip'
    features = args.rebuild_dir / 'results/full_raw_count_cellwhisperer/cellwhisperer_clip_v1_raw_counts.csv'
    graph_path = args.rebuild_dir / 'data/processed/drug_gnn_inputs/graph_tensors.pt'
    reference = BASE / 'cellwhisperer/predictions/validation_best.csv'
    required = [CHECKPOINT, reference, NOTEBOOK, bundle, features]
    required.extend(split / name for name in ('targets.csv', 'acquisition_candidates.csv',
                    'pair_assignments.csv', 'acquisition_labels.csv', 'fixed_test_labels.csv'))
    if kind == 'new' and axis == 'graph_id':
        required.append(graph_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.error('Missing fine-tuning inputs:\n  ' + '\n  '.join(missing))
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    model = load_base()
    with zipfile.ZipFile(bundle) as archive:
        raw = torch.load(io.BytesIO(archive.read('graphs.pt')), map_location='cpu', weights_only=True)
        base = pd.read_csv(io.BytesIO(archive.read('pairs_with_splits.csv')), usecols=PAIR).drop_duplicates()
    graphs = {key: Data(x=value['x'].float(), edge_index=value['edge_index'].long())
              for key, value in raw.items()}
    embeddings = pd.read_csv(features, index_col=0)
    targets = pd.read_csv(split / 'targets.csv').query("kind == @kind and axis == @axis")
    assert len(targets) == (5 if kind == 'known' else 1)
    if not 1 <= budget <= targets.pool_pairs.min():
        parser.error('--budget must be positive and fit every selected pool')
    candidates = pd.read_csv(split / 'acquisition_candidates.csv')
    assert list(candidates.columns) == PAIR + ['experiment']
    assignments = pd.read_csv(split / 'pair_assignments.csv')
    assert len(base.merge(assignments.query("partition != 'base'"), on=PAIR)) == 0
    if kind == 'new':
        assert not base[axis].isin(targets.target_id).any()
        assert targets.base_pairs.eq(0).all()
        if axis == 'graph_id':
            graph_id = targets.target_id.item()
            assert graph_id not in graphs
            held_out = torch.load(graph_path, map_location='cpu', weights_only=True)[graph_id]
            assert held_out['x'].shape[1] == 334 and torch.isfinite(held_out['x']).all()
            graphs[graph_id] = Data(x=held_out['x'].float(), edge_index=held_out['edge_index'].long())
    stored = pd.read_csv(reference).head(16)
    with torch.no_grad():
        got = model.head(fused_features(model, list(batch_features(stored, graphs, embeddings)))).flatten()
    np.testing.assert_allclose(got.numpy(), stored.predicted_auc, atol=3e-5, rtol=1e-5)
    (out / 'protocol.json').write_text(json.dumps(dict(
        checkpoint=CHECKPOINT.relative_to(ROOT).as_posix(), checkpoint_epoch=26,
        target_axis=axis, labels_per_arm=budget, mc_passes=MC_PASSES, mc_seed=MC_SEED,
        random_seeds=RANDOM_SEEDS, primary_random_seed=RANDOM_SEEDS[0],
        optimizer='Adam', steps=STEPS, lr=LR, l2_toward_origin=L2,
        fit_dropout=False, fixed_test_used_for_selection=False,
        duplicate_response_policy='mean AUC across compound aliases per graph and cell pair'), indent=2))
    if kind == 'new':
        protocol_path = out / 'protocol.json'
        protocol = json.loads(protocol_path.read_text())
        protocol.update(target_kind=kind, target_ids=targets.target_id.tolist())
        protocol_path.write_text(json.dumps(protocol, indent=2))
    selections, scores, pools = [], [], {}
    for i, target in enumerate(targets.itertuples(index=False)):
        pool = candidates[candidates.experiment.eq(target.experiment)].sort_values(PAIR).reset_index(drop=True)
        assert len(pool) == target.pool_pairs and not pool.duplicated(KEYS).any()
        assert pool[axis].eq(target.target_id).all()
        assert base[axis].eq(target.target_id).any() == (kind == 'known')
        batches = list(batch_features(pool, graphs, embeddings))
        pool['mc_std'] = uncertainty(model, batches, MC_SEED + i)
        pools[target.experiment] = (pool, fused_features(model, batches))
        ranked = pool.sort_values(['mc_std', *PAIR], ascending=[False, True, True]).index[:budget]
        draws = [('A_uncertainty', -1, ranked)]
        draws.extend(('B_random', seed, np.random.default_rng(seed).choice(len(pool), budget, replace=False))
                     for seed in RANDOM_SEEDS)
        for arm, seed, indices in draws:
            selections.append(pool.loc[indices].assign(arm=arm, seed=seed, pool_index=indices,
                                                       acquisition_rank=np.arange(1, budget + 1)))
        scores.append(pool.assign(**{target_column: target.name}))
        print(f'Selected {budget} pairs per arm for {target.name}', flush=True)

    selected = pd.concat(selections, ignore_index=True)
    selected.to_csv(out / 'selected_pairs.csv', index=False)
    pd.concat(scores, ignore_index=True).to_csv(out / 'candidate_uncertainty.csv', index=False)
    labels = pd.read_csv(split / 'acquisition_labels.csv', usecols=KEYS + ['auc'])
    labels = selected[KEYS].drop_duplicates().merge(labels, on=KEYS, validate='one_to_many')
    labels = labels.groupby(KEYS, as_index=False).agg(auc=('auc', 'mean'), response_rows=('auc', 'size'))
    labeled = selected.merge(labels, on=KEYS, validate='many_to_one')
    assert len(labeled) == len(selected)
    labeled.to_csv(out / 'selected_labels.csv', index=False)
    heads = {}
    for (exp, arm, seed), picked in labeled.groupby(['experiment', 'arm', 'seed'], sort=False):
        assert len(picked) == budget and picked[PAIR].drop_duplicates().shape[0] == budget
        heads[exp, arm, int(seed)] = fit_head(model, pools[exp][1][picked.pool_index.to_numpy()],
                                        picked.auc.to_numpy())
    torch.save({key: head.state_dict() for key, head in heads.items()}, out / 'adapted_heads.pt')

    # Load fixed test responses only after every selection and optimizer update is complete.
    fixed = pd.read_csv(split / 'fixed_test_labels.csv', usecols=KEYS + ['auc'])
    fixed = fixed.groupby(KEYS, as_index=False).agg(auc=('auc', 'mean'), response_rows=('auc', 'size'))
    metrics, predictions = [], []
    for target in targets.itertuples(index=False):
        exp = target.experiment
        test = fixed[fixed.experiment.eq(exp)].sort_values(PAIR).reset_index(drop=True)
        assert len(test) == target.test_pairs and not test.duplicated(KEYS).any()
        assert test.merge(pools[exp][0], on=KEYS).empty
        features = fused_features(model, list(batch_features(test, graphs, embeddings)))
        arms = [('base', -1, model.head)]
        arms.extend((arm, seed, head) for (experiment, arm, seed), head in heads.items()
                    if experiment == exp)
        with torch.no_grad():
            for arm, seed, head in arms:
                pred = head(features).flatten().numpy()
                preds = test.assign(arm=arm, seed=seed, predicted_auc=pred, **{target_column: target.name})
                error = pred - test.auc
                predictions.append(preds)
                metrics.append(dict({target_column: target.name}, experiment=exp, arm=arm, seed=seed,
                                    n=len(test), rmse=rmse(error), mae=np.abs(error).mean()))
    results = pd.DataFrame(metrics)
    results.to_csv(out / 'metrics_by_drug_and_seed.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / 'fixed_test_predictions.csv', index=False)
    rows = []
    for target_name, records in results.groupby(target_column, sort=False):
        base_rmse = records.query("arm == 'base'").rmse.item()
        a = records.query("arm == 'A_uncertainty'").rmse.item()
        random = records.query("arm == 'B_random'")
        b = random.loc[random.seed.eq(RANDOM_SEEDS[0]), 'rmse'].item()
        rows.append(dict({target_column: target_name}, base_rmse=base_rmse, a_rmse=a, b_seed_42_rmse=b,
                         b_mean_rmse=random.rmse.mean(), b_sd_rmse=random.rmse.std(),
                         a_minus_base=a-base_rmse, a_minus_b_mean=a-random.rmse.mean(),
                         a_wins_vs_random=int((a < random.rmse).sum())))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / 'summary.csv', index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()



