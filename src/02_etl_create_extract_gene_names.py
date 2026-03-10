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

# This script extracts the gene names from https://www.synapse.org/Synapse:syn4311114
# Download the tsv and place it into a folder named data in the directory.
# The script will create a parquet and csv file in a directory called processed containing the gene_id to gene_name crosswalk

# uv run 02_etl_create_extract_gene_names.py
# or
# python 02_etl_create_extract_gene_names.py


def main():
    input_path = Path("data/raw/unc.edu_PANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv")
    output_dir = Path("data/processed")

    if not input_path.exists():
        print(f" The input file '{input_path}' was not found.")
        sys.exit(1)

    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)

    try:
        print("processing large tsv, this may take a moment")
        _df = pl.read_csv(input_path, infer_schema_length=100_000, separator="\t")

        df_with_gene_num = (
            _df.select(pl.col("gene_id"))
            .with_row_index("_num", offset=0)
            .select(pl.col("gene_id"), pl.col("_num"))
            .with_columns(gene_num=pl.format("gene_{}", pl.col("_num")))
        )

        # parquet_out = output_dir / "gene_id_to_gene_name_xwalk.parquet"
        csv_out = output_dir / "gene_id_to_gene_name_xwalk.csv"

        # df_with_gene_num.write_parquet(parquet_out)
        df_with_gene_num.write_csv(csv_out)

        print(f"Success! Generated {output_dir}/gene_id_to_gene_name_xwalk.csv")

    except Exception as e:
        print(f"unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
