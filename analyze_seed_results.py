"""
Statistical Analysis of Multi-Seed Experiments
Generates mean ± std, confidence intervals, and significance tests
"""

import json
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

def load_seed_results(results_dir='experiments/seeds', permanent_drive=None):
    """Load all seed experiment results from local and/or permanent drive"""
    results = []

    # Auto-detect permanent drive location
    if permanent_drive is None:
        possible_locations = [
            '/content/drive/MyDrive/permanent_image_classifier_backup/experiments/seeds',
            '/content/drive/My Drive/permanent_image_classifier_backup/experiments/seeds',
        ]
        for loc in possible_locations:
            if Path(loc).exists():
                permanent_drive = loc
                print(f"📁 Found permanent drive: {permanent_drive}")
                break

    # Collect all result files from both locations
    result_files = list(glob.glob(f'{results_dir}/*_results.json'))

    if permanent_drive and Path(permanent_drive).exists():
        permanent_files = list(glob.glob(f'{permanent_drive}/*_results.json'))
        print(f"   Found {len(permanent_files)} results in permanent drive")
        result_files.extend(permanent_files)

    # Remove duplicates (prefer permanent drive version)
    seen = {}
    for f in result_files:
        name = Path(f).name
        if name not in seen or 'permanent' in f:
            seen[name] = f
    result_files = list(seen.values())

    print(f"   Total unique result files: {len(result_files)}")

    for result_file in result_files:
        try:
            with open(result_file, 'r') as f:
                data = json.load(f)

                # Extract experiment info from filename
                filename = Path(result_file).stem  # e.g., mnist_resnet50_seed42_results
                parts = filename.replace('_results', '').split('_')

                # Parse: dataset_model_seed###
                dataset = parts[0]
                seed_idx = next(i for i, p in enumerate(parts) if p.startswith('seed'))
                model = '_'.join(parts[1:seed_idx])
                seed = int(parts[seed_idx].replace('seed', ''))

                results.append({
                    'dataset': dataset,
                    'model': model,
                    'seed': seed,
                    'accuracy': data.get('accuracy', 0),
                    'precision_macro': data.get('precision_macro', 0),
                    'recall_macro': data.get('recall_macro', 0),
                    'f1_macro': data.get('f1_macro', 0),
                })
        except Exception as e:
            print(f"Warning: Could not load {result_file}: {e}")

    return pd.DataFrame(results)


def compute_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean, std, and confidence intervals"""

    stats_list = []

    for dataset in df['dataset'].unique():
        for model in df['model'].unique():
            subset = df[(df['dataset'] == dataset) & (df['model'] == model)]

            if len(subset) == 0:
                continue

            metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']

            row = {
                'dataset': dataset,
                'model': model,
                'n_seeds': len(subset)
            }

            for metric in metrics:
                values = subset[metric].values
                mean = np.mean(values)
                std = np.std(values, ddof=1) if len(values) > 1 else 0

                # 95% confidence interval
                if len(values) > 1:
                    ci = stats.t.interval(0.95, len(values)-1,
                                          loc=mean,
                                          scale=stats.sem(values))
                    ci_width = ci[1] - mean
                else:
                    ci_width = 0

                row[f'{metric}_mean'] = mean
                row[f'{metric}_std'] = std
                row[f'{metric}_ci95'] = ci_width

            stats_list.append(row)

    return pd.DataFrame(stats_list)


def perform_significance_tests(df: pd.DataFrame) -> Dict:
    """Perform statistical significance tests between models"""

    results = {}

    for dataset in df['dataset'].unique():
        results[dataset] = {}

        dataset_df = df[df['dataset'] == dataset]
        models = dataset_df['model'].unique()

        # Pairwise t-tests
        for i, model1 in enumerate(models):
            for model2 in models[i+1:]:
                acc1 = dataset_df[dataset_df['model'] == model1]['accuracy'].values
                acc2 = dataset_df[dataset_df['model'] == model2]['accuracy'].values

                if len(acc1) > 1 and len(acc2) > 1:
                    t_stat, p_value = stats.ttest_ind(acc1, acc2)

                    key = f"{model1}_vs_{model2}"
                    results[dataset][key] = {
                        'mean_diff': float(np.mean(acc1) - np.mean(acc2)),
                        't_statistic': float(t_stat),
                        'p_value': float(p_value),
                        'significant': bool(p_value < 0.05)  # Convert numpy bool to Python bool
                    }

    return results


def plot_results_with_error_bars(stats_df: pd.DataFrame, save_dir='reports/figures'):
    """Create publication-quality plots with error bars"""

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    for dataset in stats_df['dataset'].unique():
        subset = stats_df[stats_df['dataset'] == dataset].copy()

        # Sort by accuracy for better visualization
        subset = subset.sort_values('accuracy_mean', ascending=False)

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{dataset.upper()} - Model Comparison with 95% CI', fontsize=16, fontweight='bold')

        metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        titles = ['Accuracy', 'Precision (Macro)', 'Recall (Macro)', 'F1-Score (Macro)']

        for ax, metric, title in zip(axes.flat, metrics, titles):
            x = range(len(subset))
            y = subset[f'{metric}_mean'].values
            yerr = subset[f'{metric}_ci95'].values

            ax.errorbar(x, y, yerr=yerr, fmt='o-', linewidth=2, markersize=8,
                       capsize=5, capthick=2)

            ax.set_xticks(x)
            ax.set_xticklabels(subset['model'].values, rotation=45, ha='right')
            ax.set_ylabel(title, fontsize=12, fontweight='bold')
            ax.set_title(f'{title} (Mean ± 95% CI)', fontsize=11)
            ax.grid(True, alpha=0.3)
            ax.set_ylim([min(y) - 0.05, max(y) + 0.05])

            # Add value labels
            for xi, yi, yerri in zip(x, y, yerr):
                ax.text(xi, yi + yerri + 0.01, f'{yi:.3f}±{yerri:.3f}',
                       ha='center', va='bottom', fontsize=8)

        plt.tight_layout()
        plt.savefig(f'{save_dir}/{dataset}_statistical_comparison.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_dir}/{dataset}_statistical_comparison.png")
        plt.close()


def generate_latex_table(stats_df: pd.DataFrame, output_file='reports/results_table.tex'):
    """Generate LaTeX table for paper"""

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write("\\caption{Model Performance Comparison (Mean ± Std)}\n")
        f.write("\\label{tab:results}\n")
        f.write("\\begin{tabular}{llcccc}\n")
        f.write("\\hline\n")
        f.write("Dataset & Model & Accuracy & Precision & Recall & F1-Score \\\\\n")
        f.write("\\hline\n")

        for dataset in sorted(stats_df['dataset'].unique()):
            subset = stats_df[stats_df['dataset'] == dataset].sort_values('accuracy_mean', ascending=False)

            for idx, row in subset.iterrows():
                if idx == subset.index[0]:
                    dataset_label = dataset.upper()
                else:
                    dataset_label = ""

                f.write(f"{dataset_label} & {row['model']} & ")
                f.write(f"${row['accuracy_mean']:.3f} \\pm {row['accuracy_std']:.3f}$ & ")
                f.write(f"${row['precision_macro_mean']:.3f} \\pm {row['precision_macro_std']:.3f}$ & ")
                f.write(f"${row['recall_macro_mean']:.3f} \\pm {row['recall_macro_std']:.3f}$ & ")
                f.write(f"${row['f1_macro_mean']:.3f} \\pm {row['f1_macro_std']:.3f}$ \\\\\n")

            f.write("\\hline\n")

        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")

    print(f"✓ Saved LaTeX table: {output_file}")


def main():
    print("="*80)
    print("  STATISTICAL ANALYSIS OF MULTI-SEED EXPERIMENTS")
    print("="*80)

    # Load results
    print("\nLoading seed experiment results...")
    df = load_seed_results()

    if len(df) == 0:
        print("❌ No seed results found!")
        print("\nChecked locations:")
        print("  - experiments/seeds/")
        print("  - /content/drive/MyDrive/permanent_image_classifier_backup/experiments/seeds/")
        print("\nPossible fixes:")
        print("  1. Run experiments first: python run_experiments_with_permanent_backup.py")
        print("  2. If on Colab, make sure Google Drive is mounted")
        print("  3. Check that experiments have completed and saved *_results.json files")
        print("\nNote: Training creates *_history.json but evaluation creates *_results.json")
        print("      Run evaluation mode if results files are missing.")
        return

    print(f"✓ Loaded {len(df)} experiment results")
    print(f"  Datasets: {df['dataset'].unique()}")
    print(f"  Models: {df['model'].unique()}")
    print(f"  Seeds per config: {df.groupby(['dataset', 'model']).size().min()}-{df.groupby(['dataset', 'model']).size().max()}")

    # Compute statistics
    print("\nComputing statistics...")
    stats_df = compute_statistics(df)
    print(f"✓ Computed statistics for {len(stats_df)} configurations")

    # Save summary CSV
    summary_file = 'experiments/statistical_summary.csv'
    stats_df.to_csv(summary_file, index=False, float_format='%.4f')
    print(f"✓ Saved summary: {summary_file}")

    # Perform significance tests
    print("\nPerforming significance tests...")
    sig_tests = perform_significance_tests(df)

    # Save significance tests
    sig_file = 'experiments/significance_tests.json'
    with open(sig_file, 'w') as f:
        json.dump(sig_tests, f, indent=2)
    print(f"✓ Saved significance tests: {sig_file}")

    # Display significance results
    print("\n" + "="*80)
    print("SIGNIFICANCE TESTS (p < 0.05)")
    print("="*80)
    for dataset, tests in sig_tests.items():
        print(f"\n{dataset.upper()}:")
        for comparison, result in tests.items():
            if result['significant']:
                print(f"  {comparison}:")
                print(f"    Mean difference: {result['mean_diff']:.4f}")
                print(f"    p-value: {result['p_value']:.4f} ***")

    # Generate plots
    print("\nGenerating plots with error bars...")
    plot_results_with_error_bars(stats_df)

    # Generate LaTeX table
    print("\nGenerating LaTeX table...")
    generate_latex_table(stats_df)

    # Print summary table
    print("\n" + "="*80)
    print("RESULTS SUMMARY (Mean ± Std)")
    print("="*80)
    for dataset in stats_df['dataset'].unique():
        print(f"\n{dataset.upper()}:")
        subset = stats_df[stats_df['dataset'] == dataset].sort_values('accuracy_mean', ascending=False)
        for _, row in subset.iterrows():
            print(f"  {row['model']:20s}: {row['accuracy_mean']:.3f} ± {row['accuracy_std']:.3f}")

    # Backup results to permanent drive
    print("\n💾 Backing up analysis results to permanent drive...")
    permanent_drive = None
    for loc in ['/content/drive/MyDrive/permanent_image_classifier_backup',
                '/content/drive/My Drive/permanent_image_classifier_backup']:
        if Path(loc).exists():
            permanent_drive = Path(loc)
            break

    if permanent_drive:
        import shutil

        # Backup statistical summary
        perm_experiments = permanent_drive / 'experiments'
        perm_experiments.mkdir(parents=True, exist_ok=True)
        shutil.copy2(summary_file, perm_experiments / 'statistical_summary.csv')
        shutil.copy2(sig_file, perm_experiments / 'significance_tests.json')
        print(f"   ✅ Backed up statistical files to {perm_experiments}")

        # Backup figures
        perm_figures = permanent_drive / 'reports' / 'figures'
        perm_figures.mkdir(parents=True, exist_ok=True)

        for fig_file in Path('reports/figures').glob('*_statistical_comparison.png'):
            shutil.copy2(fig_file, perm_figures / fig_file.name)
            print(f"   ✅ Backed up {fig_file.name}")

        # Backup LaTeX table
        perm_reports = permanent_drive / 'reports'
        latex_file = Path('reports/results_table.tex')
        if latex_file.exists():
            shutil.copy2(latex_file, perm_reports / 'results_table.tex')
            print(f"   ✅ Backed up results_table.tex")

        print(f"   📍 Permanent drive: {permanent_drive}")
    else:
        print("   ⚠️  Permanent drive not found, results saved locally only")

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nGenerated files:")
    print(f"  - {summary_file}")
    print(f"  - {sig_file}")
    print(f"  - reports/figures/*_statistical_comparison.png")
    print(f"  - reports/results_table.tex")
    if permanent_drive:
        print(f"\n📁 All files also backed up to: {permanent_drive}")
    print("\nUse these in your research paper!")


if __name__ == "__main__":
    main()
