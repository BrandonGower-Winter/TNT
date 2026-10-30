import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor

import sys

def plot_parameter_importance(df_results, output_fig='parameter_importance.pdf'):
    feature_names = ['time_penalty', 'mwu_alpha', 'min_samples_split', 'min_ig', 'max_thresholds']

    # Map dataframe columns to LaTeX notations
    latex_aliases = {
        'time_penalty': r"$\lambda$",
        'mwu_alpha': r"$\alpha_{mwu}$",
        'min_samples_split': r"$N_{min}$",
        'min_ig': r"$\tau$",
        'max_thresholds': r"$\text{thresholds}_{max}$"
    }

    X_params = df_results[feature_names]
    y_perf = df_results['accuracy']

    # Train Random Forest
    rf = RandomForestRegressor(random_state=42).fit(X_params, y_perf)
    importances = rf.feature_importances_
    std = np.std([tree.feature_importances_ for tree in rf.estimators_], axis=0)

    # Convert to Series with LaTeX indices
    mapped_names = [latex_aliases[f] for f in feature_names]
    forest_importances = pd.Series(importances, index=mapped_names)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.5)
    fig, ax = plt.subplots(figsize=(9, 3))

    forest_importances.plot.bar(
        yerr=std,
        ax=ax,
        color='#3498db',
        edgecolor='black',
        linewidth=1,
        capsize=4,
        error_kw={'alpha': 0.7, 'lw': 1.5}
    )

    ax.set_ylabel("Feature Importance", fontweight='bold')

    plt.xticks(rotation=0, fontsize=14)

    sns.despine(bottom=True, left=True)
    plt.tight_layout()
    plt.savefig(output_fig, format='pdf', dpi=300, bbox_inches='tight')
    print(f"Plot saved to {output_fig}")
    plt.show()


def plot_hyperparameter_sensitivity(df_results, output_fig='hyperparameter_sensitivity.pdf'):
    params = ['time_penalty', 'mwu_alpha', 'min_samples_split', 'min_ig', 'max_thresholds']

    latex_aliases = {
        'time_penalty': r"$\lambda$",
        'min_samples_split': r"$N_{min}$",
        'min_ig': r"$\tau$",
        'mwu_alpha': r"$\alpha_{mwu}$",
        'max_thresholds': r"$\text{thresholds}_{max}$"
    }
    n_params = len(params)

    sns.set_theme(style="ticks", context="paper", font_scale=2.2)

    fig, axes = plt.subplots(1, n_params, figsize=(20, 4), sharey=True)

    for i, param in enumerate(params):
        alias = latex_aliases[param]

        sns.regplot(
            data=df_results,
            x=param,
            y='accuracy',
            ax=axes[i],
            lowess=True,
            line_kws={'color': '#e74c3c', 'lw': 3},
            scatter_kws={'color': '#2c3e50', 'alpha': 0.25, 's': 40, 'edgecolors': 'none'}
        )

        axes[i].set_xlabel(alias, fontweight='bold', labelpad=10)

        # Only the leftmost plot needs the Y-axis label
        if i == 0:
            axes[i].set_ylabel("Prequential Accuracy", fontweight='bold')
        else:
            axes[i].set_ylabel("")

        axes[i].grid(True, linestyle='--', alpha=0.4)

    sns.despine()
    plt.tight_layout()
    plt.savefig(output_fig, format='pdf', dpi=300, bbox_inches='tight')
    print(f"Plot saved to {output_fig}")
    plt.show()


def main():
    file_path = sys.argv[1]
    df_results = pd.read_csv(file_path)

    plot_parameter_importance(df_results)
    plot_hyperparameter_sensitivity(df_results)

if __name__ == "__main__":
    main()