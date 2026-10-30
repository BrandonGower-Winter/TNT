import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.ticker import MaxNLocator

def plot_stream_slices(df, y, n_splits=4, output_fig='stream_slices.pdf'):
    """
    Slices a 2D datastream into sequential segments and plots them side-by-side.

    Parameters:
    - df: pandas DataFrame or 2D numpy array (Features). Must have exactly 2 columns.
    - y: 1D array of class labels.
    - n_splits: Number of temporal segments (columns in the figure).
    - output_fig: Filename for the saved PDF.
    """
    # Ensure inputs are numpy arrays for easier slicing
    X = np.asarray(df)
    y = np.asarray(y)

    margin_x = (X[:, 0].max() - X[:, 0].min()) * 0.05
    margin_y = (X[:, 1].max() - X[:, 1].min()) * 0.05
    x_lims = (X[:, 0].min() - margin_x, X[:, 0].max() + margin_x)
    y_lims = (X[:, 1].min() - margin_y, X[:, 1].max() + margin_y)

    chunk_size = len(X) // n_splits

    sns.set_theme(style="ticks", context="paper", font_scale=2.2)

    fig, axes = plt.subplots(1, n_splits, figsize=(18, 5), sharex=True, sharey=True)
    colors = {0: '#3498db', 1: '#e67e22'}

    for i in range(n_splits):
        ax = axes[i]
        start_idx = i * chunk_size
        end_idx = (i + 1) * chunk_size if i < n_splits - 1 else len(X)

        X_slice = X[start_idx:end_idx]
        y_slice = y[start_idx:end_idx]

        for class_label in np.unique(y):
            mask = (y_slice == class_label)
            ax.scatter(
                X_slice[mask, 0],
                X_slice[mask, 1],
                c=colors.get(class_label, '#95a5a6'),
                s=40,
                alpha=0.5,
                edgecolors='none',
                label=f"Class {class_label}" if i == 0 else ""
            )

        # Note: Change subtitles if not using RotatingMoons
        ax.set_title(f"Rotation: {i*90}$^\\circ$", pad=15, fontweight='bold')
        ax.set_xlabel("X$_1$", fontweight='bold', labelpad=10)

        if i == 0:
            ax.set_ylabel("X$_2$", fontweight='bold', labelpad=10)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, prune='both'))

        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))

        ax.set_xlim(x_lims)
        ax.set_ylim(y_lims)
        ax.grid(True, linestyle='--', alpha=0.3)

    fig.legend(loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=2,
               frameon=True, shadow=True, fontsize='medium', borderpad=1)

    sns.despine()
    plt.tight_layout()

    plt.savefig(output_fig, format='pdf', dpi=300, bbox_inches='tight')
    print(f"Figure saved to {output_fig}")
    plt.show()


def main():
    import dataloaders as dataloaders
    plt.rcParams.update({'font.size': 22})

    df, y = dataloaders.read_Moons(50, random_state=42)
    plot_stream_slices(df, y, n_splits=4)

if __name__ == "__main__":
    main()