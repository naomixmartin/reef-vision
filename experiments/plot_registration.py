import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcdefaults()
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.titlesize": 14,
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False
})


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs/experiments/registration"
CONFIGS = ['original', 'segmented', 'isolated']
COLORS = ['#64748b', '#2878b5', '#29936b']


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args(argv)
    output = args.input / 'registration_plots'
    output.mkdir(parents=True, exist_ok=True)

    def plot(frame, metrics, name, xlabel='Temporal pair'):
        """Plot metrics on independent axes with zero-based bars."""
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.5), squeeze=False)

        for ax, (column, label, scale) in zip(axes[0], metrics):
            data = frame[column] * scale

            if isinstance(data, pd.Series):
                data = data.to_frame(label)

            data.plot.bar(ax=ax, color=COLORS, rot=0)
            ax.set_ylabel(label)
            ax.set_xlabel(xlabel)
            ax.set_ylim(bottom=0)
            ax.grid(axis='y', alpha=0.2)
            if len(data.columns) == 1:
                ax.get_legend().remove()

        fig.tight_layout()
        fig.savefig(output / f'{name}.png', dpi=300, bbox_inches='tight')

        if args.no_show:
            plt.close(fig)


    def load(name):
        path = args.input.parent / name if name.startswith("segmentation_registration/") else args.input / name
        if not path.exists():
            print(f'Skipping missing {path}')
            return None
        return pd.read_csv(path)


    def pairs(df, before='before', after='after'):
        return df[before].astype(str) + '–' + df[after].astype(str)


    df = load('segmentation_registration/registration_results.csv')
    if df is not None:
        df['pair'] = pairs(df)

        for config in ["isolated"]:
            subset = df[df.configuration == config].set_index('pair').sort_index()

            for metric, label in [('rmse', 'Symmetric RMSE'), ('overlap', 'Overlap (%)')]:
                stage = subset[[f'{s}_{metric}' for s in ['initial', 'ransac', 'icp']]].copy()
                stage.columns = pd.MultiIndex.from_product([[metric], ['Initial', 'RANSAC', 'ICP']])
                plot(stage, [(metric, label, 1)], f'{config}_{metric}_stages')

        wide = df.pivot(index='pair', columns='configuration').sort_index()
        wide = wide.reindex(CONFIGS, axis=1, level=1)
        plot(wide, [('icp_rmse', 'Final RMSE', 1), ('icp_overlap', 'Final overlap (%)', 1)], 'segmentation_alignment')
        plot(wide, [('ransac_inlier_ratio', 'RANSAC inliers (%)', 100)], 'segmentation_efficiency')
        plot(wide, [('preparation_time', 'Pair preparation (s)', 1), ('registration_time', 'Registration (s)', 1)], 'segmentation_runtime')

    df = load('segmentation_registration/cycle_consistency.csv')
    if df is not None:
        plot(df.set_index('configuration').reindex(CONFIGS), [('cycle_rotation_error', 'Rotation error (degrees)', 1), ('cycle_translation_error', 'Translation error', 1), ('cycle_point_rmse', 'Point RMSE', 1)], 'segmentation_cycle', 'Configuration')

    df = load('segmentation_registration/transformation_differences.csv')
    if df is not None:
        df['pair'] = pairs(df)
        plot(df.pivot(index='pair', columns='configuration'), [('rotation_difference', 'Rotation difference (degrees)', 1), ('translation_difference', 'Translation difference', 1), ('point_displacement_rmse', 'Point displacement RMSE', 1)], 'segmentation_transformations')

    df = load('registration_results.csv')
    if df is not None:
        df['pair'] = pairs(df, 'reference_year', 'moving_year')
        df = df.drop_duplicates('pair', keep='last').set_index('pair')

        for metric, scale in [('rmse', 1), ('overlap', 100)]:
            stage = df[[f'before_{metric}', f'after_{metric}']].copy()
            stage.columns = pd.MultiIndex.from_product([[metric], ['Initial', 'RANSAC']])
            plot(stage, [(metric, metric.upper() + (' (%)' if scale == 100 else ''), scale)], f'temporal_{metric}')

    df = load('registration_benchmark.csv')
    if df is not None:
        df['pair'] = pairs(df, 'reference_year', 'moving_year')
        wide = df.drop_duplicates(['pair', 'method'], keep='last').pivot(index='pair', columns='method')
        plot(wide, [('after_rmse', 'RMSE', 1), ('ransac_seconds', 'RANSAC runtime (s)', 1)], 'ransac_benchmark')

    df = load('registration_stability_summary.csv')
    if df is not None:
        df['pair'] = pairs(df, 'reference_year', 'moving_year')
        plot(df.drop_duplicates('pair', keep='last').set_index('pair'), [('success_rate', 'Success (%)', 100), ('after_rmse_std', 'RMSE standard deviation', 1)], 'seed_stability')

    df = load('registration_recovery.csv')
    if df is not None:
        wide = df.drop_duplicates(['year', 'difficulty'], keep='last').pivot(index='year', columns='difficulty')
        plot(wide, [('rotation_error_degrees', 'Rotation error (degrees)', 1), ('translation_error', 'Translation error', 1), ('point_rmse', 'Point recovery RMSE', 1)], 'transformation_recovery', 'Year')
    print(f'Plots saved to {output}')
    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
