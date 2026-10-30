import pandas as pd
import argparse
import os
import glob


def merge_csv_files(input_dir, output_file):
    # Construct the search pattern for csv files
    search_path = os.path.join(input_dir, "*.csv")
    csv_files = glob.glob(search_path)

    if not csv_files:
        print(f"No CSV files found in {input_dir}")
        return

    print(f"Found {len(csv_files)} files. Merging...")

    # List comprehension to read all CSVs
    # Note: This assumes all CSVs share the same header/columns
    df_list = [pd.read_csv(file) for file in csv_files]

    # Concatenate all dataframes in the list
    merged_df = pd.concat(df_list, ignore_index=True)

    # Write to disk
    merged_df.to_csv(output_file, index=False)
    print(f"Successfully saved merged data to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Merge all CSV files in a directory into one.")

    # Define command line arguments
    parser.add_argument("input_dir", help="Path to the directory containing CSV files")
    parser.add_argument("output_file", help="Name/path of the resulting merged CSV file")

    args = parser.parse_args()

    # Validate directory exists
    if not os.path.isdir(args.input_dir):
        print(f"Error: The directory '{args.input_dir}' does not exist.")
        return

    merge_csv_files(args.input_dir, args.output_file)


if __name__ == "__main__":
    main()