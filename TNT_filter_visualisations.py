import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import src.builders as builders

# ==========================================
# This code was used to generate Figure (9)
# ==========================================

def plot_temporal_filtering(df, y, feature_idx, drift_moment, model, output_fig='temporal_filter.pdf'):
    # Prepare Data
    X = np.asarray(df)
    y = np.asarray(y)
    time_steps = np.arange(len(y))
    feature_data = X[:, feature_idx]

    # Fit and Apply TNT
    model.fit(X, y)
    leaf_ids = model.apply(X, time_indices=np.arange(len(y)))

    # Identify retained vs filtered (using pd.isna)
    retained_mask = ~pd.isna(leaf_ids)
    filtered_mask = pd.isna(leaf_ids)

    sns.set_theme(style="ticks", context="paper", font_scale=1.6)
    fig, ax = plt.subplots(figsize=(10, 4))

    colors = {0: '#1f77b4', 1: '#d62728'}  # Blue and Red

    # Plot Filtered Instances (Ghosted 'x' markers in the background)
    for class_label in np.unique(y):
        mask = filtered_mask & (y == class_label)
        ax.scatter(
            time_steps[mask],
            feature_data[mask],
            c=colors[class_label],
            marker='x',
            s=25,
            alpha=0.3,
            linewidth=1.5,
            label='_nolegend_'
        )

    # Plot Retained Instances (Solid circles in the foreground)
    for class_label in np.unique(y):
        mask = retained_mask & (y == class_label)
        ax.scatter(
            time_steps[mask],
            feature_data[mask],
            c=colors[class_label],
            marker='o',
            s=45,
            alpha=0.85,
            edgecolors='white',
            linewidth=0.8,
            label='_nolegend_'
        )

    # Plot Drift Moment
    ax.axvline(x=drift_moment, color='#2c3e50', linestyle='--', linewidth=2.5, zorder=0)

    # Create Custom Legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[0], markersize=10, label='Class 0 (Retained)'),
        Line2D([0], [0], marker='x', color='w', markeredgecolor=colors[0], markersize=8, markeredgewidth=2,
               label='Class 0 (Filtered)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[1], markersize=10, label='Class 1 (Retained)'),
        Line2D([0], [0], marker='x', color='w', markeredgecolor=colors[1], markersize=8, markeredgewidth=2,
               label='Class 1 (Filtered)'),
        Line2D([0], [0], color='#2c3e50', linestyle='--', linewidth=2.5, label='Drift Moment')
    ]
    ax.legend(handles=legend_elements, loc='lower left', bbox_to_anchor=(0, 1.02), ncol=3, frameon=False)

    ax.set_xlabel("Time (Instances)", fontweight='bold')
    ax.set_ylabel("Feature X$_0$", fontweight='bold')

    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))

    sns.despine()
    plt.tight_layout()
    plt.savefig(output_fig, format='pdf', dpi=300, bbox_inches='tight')
    print(f"Plot saved to {output_fig}")
    plt.show()


def main():

    # Set random seed for reproducibility
    np.random.seed(1337)

    # Data Generation Parameters
    t_max = 100
    n_pts = 50
    t_drift = 2 * n_pts

    def gen_points(t_min, t_max, y_min, y_max, n):
        t = np.random.uniform(t_min, t_max, n)
        y = np.random.uniform(y_min, y_max, n)
        return t, y

    # Pre-drift Data (t < 50)
    _, x_pre_blue = gen_points(5, t_drift - 3, 50, 75, n_pts)
    y_pre_blue = np.zeros(n_pts)
    _, x_pre_red = gen_points(5, t_drift - 3, 0, 50, n_pts)
    y_pre_red = np.ones(n_pts)

    # Post-drift Data (t >= 50)
    _, x_post_learn = gen_points(t_drift + 3, t_max - 5, 75, 100, n_pts)
    y_post_learn = np.ones(n_pts)
    _, x_post_stable1 = gen_points(t_drift + 3, t_max - 5, 50, 75, n_pts)
    y_post_stable1 = np.zeros(n_pts)
    _, x_post_forget = gen_points(t_drift + 3, t_max - 5, 25, 50, n_pts)
    y_post_forget = np.zeros(n_pts)
    _, x_post_stable2 = gen_points(t_drift + 3, t_max - 5, 0, 25, n_pts)
    y_post_stable2 = np.ones(n_pts)

    X_stream_pre = np.concatenate([x_pre_blue, x_pre_red])
    Y_stream_pre = np.concatenate([y_pre_blue, y_pre_red])

    X_stream_post = np.concatenate([x_post_learn, x_post_stable1, x_post_forget, x_post_stable2])
    Y_stream_post = np.concatenate([y_post_learn, y_post_stable1, y_post_forget, y_post_stable2])

    def shuffle_xy(x, y):
        idx = np.random.permutation(len(x))
        return x[idx], y[idx]

    X_stream_pre, Y_stream_pre = shuffle_xy(X_stream_pre, Y_stream_pre)
    X_stream_post, Y_stream_post = shuffle_xy(X_stream_post, Y_stream_post)

    post_choices = np.random.choice(len(X_stream_post), 2 * n_pts)
    X_stream_post, Y_stream_post = X_stream_post[post_choices], Y_stream_post[post_choices]

    X_stream = np.concatenate([X_stream_pre, X_stream_post]).reshape(-1, 1)
    y_stream = np.concatenate([Y_stream_pre, Y_stream_post])

    cls, config = builders.get_FastStableDecisionTreeLogReg()
    model = cls(**config)

    plot_temporal_filtering(X_stream, y_stream, feature_idx=0, drift_moment=t_drift, model=model)

if __name__ == '__main__':
    main()