import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scikit_posthocs as sp
from matplotlib.lines import Line2D


def plot_custom_cd_diagram(csv_filepath, streaming_methods, alpha=0.05, output_image="cd_diagram.pdf"):
    # Load and prepare data
    df = pd.read_csv(csv_filepath, index_col=0)

    # Remove baselines for visual clarity.
    df.pop("LC")
    df.pop("MC")

    # Alias names to match paper notation.
    labels = {
         "DT50": "DT$_{50}$",
         "DT100": "DT$_{100}$",
         "DT250": "DT$_{250}$",
         "DT500": "DT$_{500}$",
         "DTINF": "DT$_{\\infty}$",
         "TNT": "TNT (Ours)",
         "TNT500": "TNT$_{500}$ (Ours)",
    }

    df = df.rename(columns=labels)

    avg_ranks = df.mean()

    # Calculate significance matrix
    p_values = sp.posthoc_nemenyi_friedman(df.values)
    p_values.columns = df.columns
    p_values.index = df.columns
    sig_matrix = p_values > alpha

    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)

    # Draw the diagram
    sp.critical_difference_diagram(avg_ranks, sig_matrix, ax=ax)

    # normalize list of streaming methods for matching
    streaming_methods = [str(m).strip().lower() for m in streaming_methods]

    children = ax.get_children()
    texts = [c for c in children if isinstance(c, plt.Text) and c.get_text() != ""]
    lines = [c for c in children if isinstance(c, Line2D)]

    for l in lines: # Set all line colours to black
        l.set_color('black')

    for text in texts:
        # Normalize the label text from the plot
        label_text = text.get_text().strip().lower()
        text.set_color('black')  # Ensure all text is black
        #text.set_fontweight('bold')  # Does not look good

        for streaming_method in streaming_methods:
            if label_text.find(streaming_method) != -1:
                # Get the vertical position of the text label
                x_pos = text.get_position()[0]
                y_pos = text.get_position()[1]

                for line in lines:
                    x_data = line.get_xdata()
                    y_data = line.get_ydata()
                    # We are looking for the horizontal line segment
                    # that aligns with the text's Y position.
                    is_clique = y_data[-1] != 0

                    if is_clique:
                        continue

                    # This is a trick we're using because we know that all the
                    # stream methods have a average rank > 7.5
                    same_side = np.abs(x_pos - x_data[-1]) < 5.0 and x_data[-1] >= 7.5

                    if not same_side:
                        continue

                    same_y = y_pos == y_data[0]
                    if same_y:
                        print(label_text, (x_pos, y_pos), (x_data[-1], y_data[0]))
                        line.set_linestyle('--')
                        line.set_linewidth(1.2)

    plt.savefig(output_image, bbox_inches='tight')
    print(f"CD diagram saved to '{output_image}'.")
    plt.show()

def main():
    # Define which methods should appear as dashed lines
    STREAMING_ALGORITHMS = ["HT", "EFDT", "PLASTIC", 'HAT', "ADWIN", "DDM", "D3"]

    plot_custom_cd_diagram(
        csv_filepath="method_ranks.csv",
        streaming_methods=STREAMING_ALGORITHMS,
        alpha=0.05
    )


if __name__ == "__main__":
    main()