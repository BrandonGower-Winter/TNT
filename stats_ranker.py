import os
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu

# ==========================================
# This code is used to rank algorithms evaluated using the csv result files.
# ==========================================

def holm_bonferroni_correction(p_values, alpha):
    """
    Applies the Holm-Bonferroni step-down correction to a list of p-values.
    Returns a boolean array where True indicates statistical significance.
    """
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    significant = np.zeros(n, dtype=bool)

    for i, idx in enumerate(sorted_indices):
        # The threshold becomes stricter for smaller p-values
        threshold = alpha / (n - i)
        if p_values[idx] <= threshold:
            significant[idx] = True
        else:
            # Once one test fails to reject the null, all subsequent tests also fail
            break

    return significant


def evaluate_stream_ranks(filepath, pval=0.05, output_csv="method_ranks.csv"):
    """
    Reads stream CSVs, filters batches, performs MWU tests with Holm-Bonferroni
    correction, and outputs fractional ranks to a CSV.
    """
    # Identify all subdirectories (streams) in the main folder
    streams = [d for d in os.listdir(filepath) if os.path.isdir(os.path.join(filepath, d))]

    all_results = []

    for stream in sorted(streams):
        stream_dir = os.path.join(filepath, stream)
        method_files = [f for f in os.listdir(stream_dir) if f.endswith('.csv')]

        stream_data = {}

        #  Read and filter data for the current stream
        for file in method_files:
            method_name = os.path.splitext(file)[0]
            csv_path = os.path.join(stream_dir, file)

            df = pd.read_csv(csv_path)

            # Ensure required columns exist
            if 'batch_start' in df.columns and 'kappa' in df.columns:
                # Filter out batch_id == 0 because of warm start procedure.
                filtered_df = df[df['batch_start'] != 0]
                kappas = filtered_df['kappa'].values
                stream_data[method_name] = kappas
            else:
                print(f"Warning: 'batch_start' or 'kappa' missing in {csv_path}. Skipping.")

        if not stream_data:
            continue

        # Ranking Procedure
        methods = list(stream_data.keys())
        n_methods = len(methods)

        if n_methods == 0:
            continue

        # Calculate mean kappa to determine initial ordering
        means = {m: np.mean(stream_data[m]) for m in methods}
        sorted_methods = sorted(methods, key=lambda m: means[m], reverse=True)

        ranks = {}
        if n_methods == 1:
            ranks[sorted_methods[0]] = 1.0
        else:
            # Perform MWU tests between adjacent methods in the sorted list
            p_values = []
            for i in range(n_methods - 1):
                m1 = sorted_methods[i]
                m2 = sorted_methods[i + 1]
                data1 = stream_data[m1]
                data2 = stream_data[m2]

                # MWU test for independent samples
                stat, p = mannwhitneyu(data1, data2, alternative='two-sided')
                p_values.append(p)

            # Apply correction to the N-1 adjacent comparisons
            is_significant = holm_bonferroni_correction(p_values, alpha=pval)

            # Assign Fractional Ranks based on significance cliques
            current_group = [0]

            def assign_fractional_ranks(group):
                # Positions are 1-based. Fractional rank is the average of positions.
                avg_rank = sum([idx + 1 for idx in group]) / len(group)
                for idx in group:
                    ranks[sorted_methods[idx]] = avg_rank

            for i in range(n_methods - 1):
                if is_significant[i]:
                    # Significant difference breaks the tie; assign ranks and start new group
                    assign_fractional_ranks(current_group)
                    current_group = [i + 1]
                else:
                    # No significant difference; add to the current tie group
                    current_group.append(i + 1)

            # Process the final group
            assign_fractional_ranks(current_group)

        # Store results for the DataFrame
        stream_result = {'stream': stream}
        stream_result.update(ranks)
        all_results.append(stream_result)

    # Compile and output to CSV
    if all_results:
        results_df = pd.DataFrame(all_results)
        # Set the stream name as the index so it forms the rows in the CSV
        results_df.set_index('stream', inplace=True)

        print("Mean Ranks:")
        for col in results_df.columns:
            print(f"{col}: {np.mean(results_df[col])}")

        print()
        print("Median Ranks:")
        for col in results_df.columns:
            print(f"{col}: {np.median(results_df[col])}")

        # Write to CSV
        results_df.to_csv(output_csv)
        print(f"Ranking complete. Results saved to '{output_csv}'.")
        return results_df
    else:
        print("No valid data was processed. CSV not created.")
        return None


def main():
    import sys
    import os

    # Check if the directory path was provided as an argument
    if len(sys.argv) < 2:
        print("Usage: python script_name.py <path_to_main_folder> [pval]")
        sys.exit(1)

    # The first argument (index 1) is the directory path
    target_directory = sys.argv[1]

    # Optional: allow the user to specify p-value as a second argument
    significance_level = 0.05
    if len(sys.argv) > 2:
        try:
            significance_level = float(sys.argv[2])
        except ValueError:
            print("Warning: Invalid p-value provided. Defaulting to 0.05.")

    # Validate that the path exists and is a directory
    if not os.path.isdir(target_directory):
        print(f"Error: The path '{target_directory}' is not a valid directory.")
        sys.exit(1)

    # Execute the ranking procedure
    evaluate_stream_ranks(target_directory, pval=significance_level)

# --- Example Execution ---
if __name__ == "__main__":
    main()