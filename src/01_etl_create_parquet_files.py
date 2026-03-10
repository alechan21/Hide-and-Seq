# /// script
# dependencies = [
#   "polars==1.34.0",
# ]
# ///

import polars as pl
from pathlib import Path
import sys

# Requires uv to be installed!
# https://docs.astral.sh/uv/getting-started/installation/#standalone-installer
# or pip install uv

# Download the data.csv and labels.csv from https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq
# Place the files into a directory named data
# The script will output a combined parquet file containing the raw gene expression data and the class labels.
# This combined file will be placed in a folder named processed

# uv run 01_etl_create_parquet_files.py
# or
# python 01_etl_create_parquet_files.py


def main():
    base_data_dir = Path("data/raw")
    output_dir = Path("data/processed")

    raw_data_path = base_data_dir / "data.csv"
    raw_labels_path = base_data_dir / "labels.csv"

    if not base_data_dir.exists():
        sys.exit(1)

    missing_files = []
    if not raw_data_path.exists():
        missing_files.append(str(raw_data_path))
    if not raw_labels_path.exists():
        missing_files.append(str(raw_labels_path))

    if missing_files:
        print(f"Missing Files '{base_data_dir}':")
        for f in missing_files:
            print(f"{f}")
        sys.exit(1)

    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)

    try:
        raw_df = pl.read_csv(raw_data_path, infer_schema_length=100_000)
        df_data = raw_df.rename({"": "sample_num"})

        raw_labels_df = pl.read_csv(raw_labels_path, infer_schema_length=100_000)
        labels_df = raw_labels_df.rename({"": "sample_num", "Class": "class"})

        # df_data.write_parquet(output_dir / "tcga_pancan-hiseq_801x20531.parquet")
        # labels_df.write_parquet(output_dir / "tcga_pancan-hiseq_labels.parquet")

        df_data.join(labels_df, on="sample_num").write_parquet(
            output_dir / "tcga_pancan-hiseq_801x20531_with_labels.parquet"
        )

        print(f"Success! Generated {output_dir}/tcga_pancan-hiseq_labels.parquet")

    except Exception as e:
        print(f"unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
