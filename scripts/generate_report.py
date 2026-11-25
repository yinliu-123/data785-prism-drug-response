"""Regenerate the model comparison and adaptation tables from saved predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def generate_report(root, models, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=False)
    rows = []
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for name, experiment in models.items():
        run = root / 'results' / experiment.run / experiment.variant
        pred = pd.read_csv(run / 'predictions/validation_best.csv')
        hist = pd.read_csv(run / 'training_history.csv')
        completed = json.loads((run / 'completed.json').read_text(encoding='utf-8'))
        residual = pred.predicted_auc - pred.auc
        rmse = np.sqrt(np.mean(residual ** 2))
        pearson = pred.auc.corr(pred.predicted_auc)
        r2 = 1 - np.sum(residual ** 2) / np.sum((pred.auc - pred.auc.mean()) ** 2)
        np.testing.assert_allclose(
            [rmse, pearson, r2], [completed['validation'][k] for k in ('rmse', 'pearson', 'r2')],
            atol=1e-7,
        )
        cohort = 'breast pilot' if name == 'GeneformerV1_GAT_MHA' else 'full base'
        rows.append(dict(model=name, cohort=cohort, n=len(pred), epochs=len(hist),
                         best_epoch=completed['best_epoch'], rmse=rmse, pearson=pearson, r2=r2))
        if cohort == 'full base':
            axes[0].plot(hist.epoch, hist.train_mse, label=name)
            axes[1].plot(hist.epoch, hist.val_rmse, label=name)
    models_table = pd.DataFrame(rows).sort_values(['cohort', 'rmse'])
    models_table.to_csv(output / 'validation_comparison.csv', index=False)
    for axis, ylabel in zip(axes, ('Training MSE', 'Validation RMSE'), strict=True):
        axis.set(xlabel='Epoch', ylabel=ylabel)
        axis.grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    figure.savefig(output / 'learning_curves.png', dpi=180)
    plt.close(figure)

    adaptation = []
    for folder in sorted((root / 'results').glob('*cellwhisperer_adaptation*')):
        pred = pd.read_csv(folder / 'fixed_test_predictions.csv')
        protocol = json.loads((folder / 'protocol.json').read_text(encoding='utf-8'))
        target = 'drug' if 'drug' in pred.columns else 'cell_line'
        keys = [target, 'arm', 'seed']
        scores = pred.assign(square=(pred.predicted_auc - pred.auc) ** 2,
                             absolute=(pred.predicted_auc - pred.auc).abs())
        scores = scores.groupby(keys, as_index=False).agg(
            mse=('square', 'mean'), mae=('absolute', 'mean'), n=('square', 'size'))
        scores['rmse'] = np.sqrt(scores.pop('mse'))
        expected = pd.read_csv(folder / 'summary.csv').set_index(target)
        for name, group in scores.groupby(target, sort=False):
            base = group.query("arm == 'base'").iloc[0]
            active = group.query("arm == 'A_uncertainty'").iloc[0]
            random = group.query("arm == 'B_random'")
            primary = random.loc[random.seed.eq(protocol['primary_random_seed'])].iloc[0]
            values = [base.rmse, active.rmse, primary.rmse, random.rmse.mean()]
            np.testing.assert_allclose(values, expected.loc[name,
                ['base_rmse', 'a_rmse', 'b_seed_42_rmse', 'b_mean_rmse']].astype(float), atol=1e-7)
            adaptation.append(dict(
                experiment=folder.name, target=name, budget=protocol['labels_per_arm'],
                test_pairs=base.n, base_rmse=values[0], uncertainty_rmse=values[1],
                random_primary_rmse=values[2], random_mean_rmse=values[3],
                base_mae=base.mae, uncertainty_mae=active.mae,
                random_primary_mae=primary.mae, random_mean_mae=random.mae.mean(),
                uncertainty_wins=int((active.rmse < random.rmse).sum()), random_draws=len(random),
            ))
    pd.DataFrame(adaptation).to_csv(output / 'adaptation_comparison.csv', index=False)
    print(models_table.to_string(index=False))
    print(f'Saved report tables and learning curves to {output}')
