# /// script
# dependencies = [
#   "polars==1.34.0",
#   "pandas==2.3.3",
#   "seaborn==0.13.2",
#   "matplotlib==3.10.7",
#   "scikit-learn==1.7.2",
#   "umap-learn==0.5.9.post2",
#   "pyarrow==21.0.0"
# ]
# ///

# Requires uv to be installed!
# https://docs.astral.sh/uv/getting-started/installation/#standalone-installer
# or pip install uv


# This is an optional eda script where we create distribution graphs and
# dimensionality reduction techniques (PCA, umap)
# Visualizations are created in a folder named visualizations in the current directory


# uv run 03_eda.py
# or
# python 03_eda.py

import polars as pl
import polars.selectors as cs
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
import umap
from pathlib import Path


def main():
    viz_dir = Path("visualizations")
    if not viz_dir.exists():
        viz_dir.mkdir(parents=True, exist_ok=True)

    _df = pl.read_parquet("data/processed/tcga_pancan-hiseq_801x20531_with_labels.parquet")

    # Data Set Overviews

    print("Data Set Overviews")
    print("------------------")

    print(f"Num Rows: {_df.shape[0]} \nNum Columns: {_df.shape[1]}")

    zero_features = (
        _df.select(cs.numeric().sum())
        .unpivot(variable_name="gene_name")
        .filter(pl.col("value") == 0)
        .get_column("gene_name")
        .to_list()
    )

    df_filtered = _df.select(pl.all().exclude(zero_features))

    X = df_filtered.drop(["sample_num", "class"])
    y = df_filtered.select("class")

    X_pandas = X.to_pandas()
    y_pandas = y.to_pandas()

    sns.set_style("whitegrid")
    sns.set_palette("colorblind")

    # Class Distribution
    print("Class Distribution")
    print("------------------")

    plt.figure(figsize=(10, 6))
    sns.countplot(
        x=y_pandas["class"],
        hue=y_pandas["class"],
        palette="colorblind",
        order=y_pandas["class"].value_counts().index,
        legend=False,
    )
    plt.title("Class Distribution")
    plt.xlabel("Tumor Type")
    plt.ylabel("Number of Samples")
    plt.xticks(rotation=45)
    sns.despine()
    plt.tight_layout()
    plt.savefig(viz_dir / "class_distribution.png")

    selector_full = VarianceThreshold(threshold=0.0)
    X_variance_filtered_full = selector_full.fit_transform(X_pandas)
    retained_cols_full = X_pandas.columns[selector_full.get_support()]
    X_final_full = pd.DataFrame(X_variance_filtered_full, columns=retained_cols_full)
    scaler_full = StandardScaler()
    X_scaled = scaler_full.fit_transform(X_final_full)

    print("Starting PCA....")

    pca = PCA(n_components=2, svd_solver="randomized")
    X_pca = pca.fit_transform(X_scaled)

    print("Finished PCA....")

    pca_df = pd.DataFrame(data=X_pca, columns=["PCA Component 1", "PCA Component 2"])
    pca_df["Tumor Type"] = y_pandas["class"].values

    print("Plotting PCA results....")

    plt.figure(figsize=(12, 8))
    sns.scatterplot(
        x="PCA Component 1",
        y="PCA Component 2",
        hue="Tumor Type",
        palette="magma_r",
        data=pca_df,
        s=70,
        alpha=0.8,
    )
    plt.title("PCA")
    plt.xlabel(f"PCA Component 1")
    plt.ylabel(f"PCA Component 2")
    plt.legend(title="Tumor Type")
    sns.despine()
    plt.tight_layout()
    plt.savefig(viz_dir / "pca_visualization.png")

    print("Starting umap....")

    umap_reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=11377)
    X_umap = umap_reducer.fit_transform(X_scaled)

    print("Finished umap....")

    umap_df = pd.DataFrame(
        data=X_umap, columns=["UMAP Component 1", "UMAP Component 2"]
    )
    umap_df["Tumor Type"] = y_pandas["class"].values
    print("Plotting umap results....")
    plt.figure(figsize=(12, 8))
    sns.scatterplot(
        x="UMAP Component 1",
        y="UMAP Component 2",
        hue="Tumor Type",
        palette="rocket",
        data=umap_df,
        s=70,
        alpha=0.8,
    )
    plt.title("UMAP ")
    plt.xlabel("UMAP Component 1")
    plt.ylabel("UMAP Component 2")
    plt.legend(title="Tumor Type")
    sns.despine()
    plt.tight_layout()
    plt.savefig(viz_dir / "umap_visualization.png")

    print("Success!")
    print("------------------")


if __name__ == "__main__":
    main()
