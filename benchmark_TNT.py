import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def run_benchmarks(data_loaders, model, n_repeats=5, output_csv='fit_times.csv'):
    """
    Runs timing benchmarks on a scikit-learn model across multiple data streams.
    """
    results = []

    print(f"Running benchmarks ({n_repeats} repeats per stream)...")
    for loader in data_loaders:
        # Load the stream
        df, y = loader()

        n_instances = len(df)
        n_features = len(df.columns)
        stream_name = loader.__name__

        print(f"Benchmarking {stream_name} (Instances: {n_instances}, Features: {n_features})")

        for i in range(n_repeats):
            # Build Fresh Model
            cls, config = model()
            current_model = cls(**config, random_state=42)

            # Start timer
            start_time = time.perf_counter()
            current_model.fit(df, y)
            end_time = time.perf_counter()

            fit_time = end_time - start_time

            results.append({
                'Dataset': stream_name,
                'Instances': n_instances,
                'Features': n_features,
                'Run_Index': i + 1,
                'Fit_Time_Seconds': fit_time
            })

    # Save raw data to CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_csv, index=False)
    print(f"\nResults saved to {output_csv}")

    return results_df


def plot_benchmark_results(results_df, output_fig='scaling_performance.pdf'):
    # Calculate Mean and Std Dev across repeats
    agg_df = results_df.groupby(['Dataset', 'Instances', 'Features'])['Fit_Time_Seconds'].agg(
        ['mean', 'std']).reset_index()

    # Handle cases where std might be NaN (if n_repeats=1)
    agg_df['std'] = agg_df['std'].fillna(0)

    # Set academic style
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.5)
    fig, ax = plt.subplots(figsize=(9, 6))

    # Plot Error Bars
    ax.errorbar(
        agg_df['Instances'],
        agg_df['mean'],
        yerr=agg_df['std'],
        fmt='none',  # 'none' means don't plot a marker here
        ecolor='gray',
        lw=1,
        capsize=3,
        alpha=0.6,
        zorder=1  # Ensure bars are behind the scatter points
    )

    # Create a scatter plot
    scatter = ax.scatter(
        x=agg_df['Instances'],
        y=agg_df['mean'],
        c=agg_df['Features'],
        cmap='viridis',
        norm='log',
        s=80,  # Marker size
        alpha=0.85,  # Slight transparency to show overlaps
        edgecolors='k',
        linewidth=0.8,
        zorder=2
    )

    # Add Colorbar
    cbar = plt.colorbar(scatter, ax=ax, norm='log')
    cbar.set_label('Number of Features', rotation=270, labelpad=20, fontweight='bold')

    # Formatting
    ax.set_xlabel("Number of Instances", fontweight='bold')
    ax.set_ylabel("Mean Fit Time (Seconds)", fontweight='bold')

    # Optional: If your data spans multiple orders of magnitude, uncomment these lines:
    ax.set_xscale('log')
    #ax.set_yscale('log')

    sns.despine(bottom=True, left=True)
    plt.tight_layout()
    plt.savefig(output_fig, format='pdf', dpi=300, bbox_inches='tight')
    print(f"Plot saved to {output_fig}")
    plt.show()


def main():
    import src.builders as builders
    import src.dataloaders as dataloaders

    dataloaders.global_loc = './datastreams'

    my_loaders = dataloaders.get_all_classification_loaders()
    my_model = builders.get_FastStableDecisionTreeLogReg

    #  Run benchmark (uncomment appropriate line if you want to run / and or
    #  load data before plotting.
    df_results = run_benchmarks(my_loaders, my_model, n_repeats=10)
    #df_results = pd.read_csv('./fit_times.csv')

    # Generate plot
    plot_benchmark_results(df_results)


if __name__ == "__main__":
    main()