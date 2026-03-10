# /// script
# dependencies = [
#   "polars==1.34.0",
#   "pandas==2.3.3",
#   "seaborn==0.13.2",
#   "matplotlib==3.10.7",
#   "scikit-learn==1.7.2",
#   "pyarrow==21.0.0"
# ]
# ///

# Requires uv to be installed!
# https://docs.astral.sh/uv/getting-started/installation/#standalone-installer
# or pip install uv


# This script creates our random forest model for feature selection and our final decision tree model for our app
# Visualizations are placed in the visualizations folder
# model outputs are in the model_outputs folder

# uv run 04_create_and_save_models.py
# or
# python 04_create_and_save_models.py

import polars as pl
import polars.selectors as cs
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pickle


def main():
    viz_dir = Path("visualizations")
    if not viz_dir.exists():
        viz_dir.mkdir(parents=True, exist_ok=True)

    model_dir = Path("data/model-outputs")
    if not model_dir.exists():
        model_dir.mkdir(parents=True, exist_ok=True)

    df = pl.read_parquet("data/processed/tcga_pancan-hiseq_801x20531_with_labels.parquet")

    # Certain columns sum to zero

    zero_features = (
        df.select(cs.numeric().sum())
        .unpivot(variable_name="gene_name")
        .filter(pl.col("value") == 0)
        .get_column("gene_name")
        .to_list()
    )
    df_filtered = df.select(pl.all().exclude(zero_features))

    # prep to model

    X = df_filtered.drop(["sample_num", "class"])
    y = df_filtered.select("class")

    X_pandas = X.to_pandas()
    y_pandas = y.to_pandas()

    # Label encode the classes into ints
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_pandas.values.ravel())
    label_names = le.classes_

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_pandas, y_encoded, test_size=0.2, random_state=11377, stratify=y_encoded
    )

    # remove zero variance features
    varia_selector = VarianceThreshold(threshold=0.5)
    X_train_variance_filtered = varia_selector.fit_transform(X_train_df)
    X_test_variance_filtered = varia_selector.transform(X_test_df)

    removed_variance_count = X_train_df.shape[1] - X_train_variance_filtered.shape[1]
    print(f"Removed {removed_variance_count} features")

    # remaining columns
    retained_cols = X_train_df.columns[varia_selector.get_support()]
    X_train_final = pd.DataFrame(X_train_variance_filtered, columns=retained_cols)
    X_test_final = pd.DataFrame(X_test_variance_filtered, columns=retained_cols)

    # Scale the columns
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_final)
    X_test_scaled = scaler.transform(X_test_final)

    # Random Forest
    print("Training Random Forest classifier...")
    rf = RandomForestClassifier(n_estimators=100, random_state=11377, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)

    importances = rf.feature_importances_
    feature_importance_df = pd.DataFrame(
        {"Features": retained_cols, "Importance": importances}
    ).sort_values(by="Importance", ascending=False)

    plt.figure(figsize=(12, 8))
    sns.barplot(
        x="Importance",
        y="Features",
        data=feature_importance_df.head(10),
        hue="Features",
        palette="rocket_r",
        legend=False,
    )
    plt.title("Top 10 Most Important Features")
    sns.despine()
    plt.tight_layout()
    plt.savefig(viz_dir / "feature_importance_top_10.png")

    # Confusion Matrix
    y_pred = rf.predict(X_test_scaled)

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="viridis_r",
        xticklabels=label_names,
        yticklabels=label_names,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(viz_dir / "confusion_matrix_v2.png")

    # Final Decision Tree

    top_10_features = feature_importance_df.sort_values(
        by="Importance", ascending=False
    ).head(10)

    # Bring in the gene names

    # gene_names_xwalk = pd.read_csv("data/processed/gene_id_to_gene_name_xwalk.csv")

    # selected_features_with_descriptions = gene_names_xwalk.merge(
    #     top_10_features, how="inner", left_on="gene_num", right_on="Features"
    # )

    # selected_features_with_descriptions.to_csv(
    #     "data/processed/top_ten_features_with_gene_names.csv", index=False
    # )

    selected_features = top_10_features["Features"].to_list()
    # add back in the sample_num and class cols
    selected_features.extend(["sample_num", "class"])

    df_with_selected_features = df.select(selected_features)

    # Decision Tree

    dt_final = DecisionTreeClassifier(
        max_depth=10, min_samples_split=10, random_state=11377
    )

    dtc_X = df_with_selected_features[:, top_10_features["Features"].to_list()]
    dtc_Y = df_with_selected_features["class"].to_numpy().ravel()

    # print(dtc_X.shape)
    # print(dtc_Y.shape)

    dt_final.fit(dtc_X, dtc_Y)

    print(f"# nodes: {dt_final.tree_.node_count}")
    print(f"# leaves: {dt_final.get_n_leaves()}")
    print(f"max depth: {dt_final.get_depth()}")

    with open(model_dir / "dt_classifier.pkl", "wb") as file:
        pickle.dump(dt_final, file)
    print(f"Object saved to {'dt_classifier.pkl'}")

    unique_classes = df["class"].unique().to_list()

    #with open(model_dir / "unique_classes.pkl", "wb") as file:
    #    pickle.dump(unique_classes, file)
    #print(f"Object saved to {'unique_classes.pkl'}")

    with open(model_dir / "selected_feature_names.pkl", "wb") as file:
        pickle.dump(top_10_features["Features"].to_list(), file)
    print(f"Object saved to {'selected_feature_names.pkl'}")

    dtc_X.write_csv("data/processed/dt_input_data.csv")
    print(f"data written to to {'dt_input_data.csv'}")

    pd.DataFrame(dtc_Y).rename(columns={0: "label"}).to_csv(
        "data/processed/dt_input_labels.csv"
    )
    print(f"labels written to to {'dt_input_data.csv'}")

    df_with_selected_features.write_parquet("data/processed/dt_input_full.parquet")
    print(f"full DF written to to {'dt_input_full.parquet'}")

    print("Success!")

if __name__ == "__main__":
    main()
