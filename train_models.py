"""
Iris Flower Classification - Model Training, Evaluation & Visualization Script
==============================================================================
Loads the built-in Scikit-learn Iris dataset, performs preprocessing and
stratified train/test splitting, trains three classification models (KNN,
Decision Tree, Logistic Regression), evaluates them on identical test data,
generates all required visualizations, and persists trained models and metrics.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Directory paths
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Consistent visual theme (white background with blue/purple accents)
PALETTE = ["#4F46E5", "#7C3AED", "#2563EB"]
SPECIES_PALETTE = {
    "Iris Setosa": "#4F46E5",
    "Iris Versicolor": "#7C3AED",
    "Iris Virginica": "#0EA5E9",
}
CLEAN_SPECIES_NAMES = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]
FEATURE_COLUMNS = [
    "Sepal Length (cm)",
    "Sepal Width (cm)",
    "Petal Length (cm)",
    "Petal Width (cm)",
]


def setup_directories() -> None:
    """Create models/ and outputs/ directories if they do not exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def load_and_inspect_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load the Iris dataset, display summary info, and return DataFrame, X, y."""
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=FEATURE_COLUMNS)
    df["target"] = iris.target
    df["species"] = df["target"].map(dict(enumerate(CLEAN_SPECIES_NAMES)))

    print("=" * 70)
    print("DATASET INFORMATION")
    print("=" * 70)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Features ({len(FEATURE_COLUMNS)}): {FEATURE_COLUMNS}")
    print(f"Classes ({len(CLEAN_SPECIES_NAMES)}): {CLEAN_SPECIES_NAMES}")

    print("\n--- First Five Records ---")
    print(df.head().to_string(index=False))

    print("\n--- Missing Values Check ---")
    missing = df.isnull().sum()
    print(missing.to_string())
    print(f"Total missing values: {int(missing.sum())}")

    print("\n--- Class Distribution ---")
    class_dist = df["species"].value_counts().reindex(CLEAN_SPECIES_NAMES)
    print(class_dist.to_string())

    X = df[FEATURE_COLUMNS]
    y = df["target"]
    return df, X, y


def build_models() -> dict[str, dict[str, Any]]:
    """Define the three classification pipelines/models to compare."""
    return {
        "KNN": {
            "estimator": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", KNeighborsClassifier(n_neighbors=5)),
                ]
            ),
            "model_file": "knn_model.pkl",
            "cm_file": "confusion_matrix_knn.png",
            "description": "K-Nearest Neighbors (k=5) with StandardScaler Pipeline",
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=42),
            "model_file": "decision_tree_model.pkl",
            "cm_file": "confusion_matrix_decision_tree.png",
            "description": "Decision Tree Classifier (random_state=42)",
        },
        "Logistic Regression": {
            "estimator": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
                ]
            ),
            "model_file": "logistic_regression_model.pkl",
            "cm_file": "confusion_matrix_logistic_regression.png",
            "description": "Logistic Regression (max_iter=1000, random_state=42) with StandardScaler Pipeline",
        },
    }


def save_confusion_matrix_plot(
    cm: np.ndarray, model_name: str, output_path: Path
) -> None:
    """Generate and save a confusion matrix heatmap for a single model."""
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=150)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=CLEAN_SPECIES_NAMES,
        yticklabels=CLEAN_SPECIES_NAMES,
        cbar_kws={"label": "Sample Count"},
        linewidths=0.8,
        linecolor="#E2E8F0",
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(
        f"Confusion Matrix — {model_name}",
        fontsize=13,
        fontweight="bold",
        pad=14,
        color="#1E1B4B",
    )
    ax.set_xlabel("Predicted Species", fontsize=11, fontweight="semibold", labelpad=10)
    ax.set_ylabel("Actual Species", fontsize=11, fontweight="semibold", labelpad=10)
    plt.xticks(rotation=15, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_comparison_charts(results_df: pd.DataFrame) -> None:
    """Generate Accuracy bar chart, Precision/Recall/F1 chart, and combined chart."""
    sns.set_theme(style="whitegrid")

    # 1. Model Accuracy Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    bars = ax.bar(
        results_df["Model"],
        results_df["Accuracy"] * 100,
        color=PALETTE,
        width=0.52,
        edgecolor="#1E1B4B",
        linewidth=0.6,
    )
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#1E1B4B",
        )
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="semibold")
    ax.set_title(
        "Model Accuracy Comparison", fontsize=14, fontweight="bold", pad=14, color="#1E1B4B"
    )
    ax.grid(axis="x", visible=False)
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "model_accuracy_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Precision, Recall, and F1-Score Comparison Chart
    metrics_melted = results_df.melt(
        id_vars="Model",
        value_vars=["Precision", "Recall", "F1-Score"],
        var_name="Metric",
        value_name="Score",
    )
    metrics_melted["Score (%)"] = metrics_melted["Score"] * 100

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    sns.barplot(
        data=metrics_melted,
        x="Model",
        y="Score (%)",
        hue="Metric",
        palette=PALETTE,
        edgecolor="#1E1B4B",
        linewidth=0.5,
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Macro-Averaged Score (%)", fontsize=11, fontweight="semibold")
    ax.set_title(
        "Precision, Recall & F1-Score Comparison",
        fontsize=14,
        fontweight="bold",
        pad=14,
        color="#1E1B4B",
    )
    ax.legend(title="Metric", frameon=True, loc="lower right")
    ax.grid(axis="x", visible=False)
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "model_metrics_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Combined summary comparison chart (outputs/model_comparison.png)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    bars_left = axes[0].bar(
        results_df["Model"],
        results_df["Accuracy"] * 100,
        color=PALETTE,
        width=0.5,
        edgecolor="#1E1B4B",
        linewidth=0.6,
    )
    for bar in bars_left:
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Accuracy (%)", fontweight="semibold")
    axes[0].set_title("Test Accuracy Comparison", fontsize=12, fontweight="bold", color="#1E1B4B")
    axes[0].grid(axis="x", visible=False)

    sns.barplot(
        data=metrics_melted,
        x="Model",
        y="Score (%)",
        hue="Metric",
        palette=PALETTE,
        edgecolor="#1E1B4B",
        linewidth=0.5,
        ax=axes[1],
    )
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1f%%", padding=2, fontsize=8.5, fontweight="bold")
    axes[1].set_ylim(0, 114)
    axes[1].set_ylabel("Score (%)", fontweight="semibold")
    axes[1].set_title(
        "Precision, Recall & F1-Score (Macro)",
        fontsize=12,
        fontweight="bold",
        color="#1E1B4B",
    )
    axes[1].legend(title="Metric", loc="lower right", frameon=True)
    axes[1].grid(axis="x", visible=False)

    fig.suptitle(
        "Iris Classification — Model Performance Comparison",
        fontsize=15,
        fontweight="bold",
        color="#1E1B4B",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def save_dataset_visualizations(df: pd.DataFrame) -> None:
    """Generate Iris feature distribution graphs and pair plot."""
    sns.set_theme(style="whitegrid")

    # 6. Iris Feature Distribution Graphs (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=150)
    for ax, feature in zip(axes.flat, FEATURE_COLUMNS):
        sns.histplot(
            data=df,
            x=feature,
            hue="species",
            palette=SPECIES_PALETTE,
            kde=True,
            element="step",
            alpha=0.35,
            ax=ax,
        )
        ax.set_title(f"Distribution of {feature}", fontsize=11.5, fontweight="bold", color="#1E1B4B")
        ax.set_xlabel(feature, fontsize=10)
        ax.set_ylabel("Count", fontsize=10)

    fig.suptitle(
        "Iris Dataset — Feature Distributions by Species",
        fontsize=15,
        fontweight="bold",
        color="#1E1B4B",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "feature_analysis.png", bbox_inches="tight")
    plt.close(fig)

    # 7. Pair Plot of Iris Dataset
    pair_grid = sns.pairplot(
        df[FEATURE_COLUMNS + ["species"]],
        hue="species",
        palette=SPECIES_PALETTE,
        diag_kind="kde",
        plot_kws={"alpha": 0.75, "s": 45, "edgecolor": "white", "linewidth": 0.5},
        height=2.5,
    )
    pair_grid.fig.suptitle(
        "Iris Dataset — Feature Pair Plot",
        fontsize=15,
        fontweight="bold",
        color="#1E1B4B",
        y=1.02,
    )
    pair_grid.savefig(OUTPUTS_DIR / "pair_plot.png", dpi=150, bbox_inches="tight")
    plt.close(pair_grid.fig)


def save_decision_tree_plot(dt_model: DecisionTreeClassifier) -> None:
    """Generate and save the Decision Tree structure visualization."""
    fig, ax = plt.subplots(figsize=(16, 10), dpi=150)
    plot_tree(
        dt_model,
        feature_names=FEATURE_COLUMNS,
        class_names=CLEAN_SPECIES_NAMES,
        filled=True,
        rounded=True,
        fontsize=10,
        impurity=True,
        proportion=False,
        ax=ax,
    )
    ax.set_title(
        "Decision Tree Classifier Visualization",
        fontsize=16,
        fontweight="bold",
        color="#1E1B4B",
        pad=16,
    )
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "decision_tree.png", bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate() -> None:
    """Run the full training, evaluation, model persistence, and plotting pipeline."""
    setup_directories()
    df, X, y = load_and_inspect_dataset()

    # Stratified 80/20 split shared identically by all three models
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("\n" + "=" * 70)
    print(
        f"TRAIN/TEST SPLIT: {len(X_train)} training samples (80%), "
        f"{len(X_test)} testing samples (20%)"
    )
    print("=" * 70)

    models_spec = build_models()
    evaluation_records: list[dict[str, Any]] = []
    detailed_metrics: dict[str, Any] = {}

    for model_name, spec in models_spec.items():
        estimator = spec["estimator"]

        # Measure training time accurately
        start_time = time.perf_counter()
        estimator.fit(X_train, y_train)
        training_time_sec = time.perf_counter() - start_time

        # Evaluate on the held-out test set
        y_pred = estimator.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        cm = confusion_matrix(y_test, y_pred)

        # Save trained pipeline/model using Joblib
        model_path = MODELS_DIR / spec["model_file"]
        joblib.dump(estimator, model_path)

        # Save Confusion Matrix chart
        save_confusion_matrix_plot(cm, model_name, OUTPUTS_DIR / spec["cm_file"])

        # Save Decision Tree diagram when training Decision Tree
        if model_name == "Decision Tree":
            save_decision_tree_plot(estimator)

        evaluation_records.append(
            {
                "Model": model_name,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1-Score": f1,
                "Training Time (s)": training_time_sec,
                "Training Time (ms)": training_time_sec * 1000.0,
            }
        )
        detailed_metrics[model_name] = {
            "description": spec["description"],
            "model_file": spec["model_file"],
            "accuracy": acc,
            "precision_macro": prec,
            "recall_macro": rec,
            "f1_macro": f1,
            "training_time_seconds": training_time_sec,
            "training_time_ms": training_time_sec * 1000.0,
            "confusion_matrix": cm.tolist(),
            "classification_report": classification_report(
                y_test, y_pred, target_names=CLEAN_SPECIES_NAMES, output_dict=True
            ),
        }

    results_df = pd.DataFrame(evaluation_records)

    print("\n" + "=" * 70)
    print("MODEL EVALUATION COMPARISON TABLE")
    print("=" * 70)
    display_df = results_df.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1-Score"]:
        display_df[col] = display_df[col].map(lambda v: f"{v * 100:.2f}%")
    display_df["Training Time (ms)"] = display_df["Training Time (ms)"].map(
        lambda v: f"{v:.4f} ms"
    )
    print(
        display_df[
            ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "Training Time (ms)"]
        ].to_string(index=False)
    )

    # Generate comparison & dataset visualizations
    save_comparison_charts(results_df)
    save_dataset_visualizations(df)

    # Persist real evaluation metrics for the Streamlit dashboard
    summary_payload = {
        "dataset": {
            "total_samples": int(len(df)),
            "num_features": int(len(FEATURE_COLUMNS)),
            "num_classes": int(len(CLEAN_SPECIES_NAMES)),
            "feature_names": FEATURE_COLUMNS,
            "class_names": CLEAN_SPECIES_NAMES,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "missing_values": int(df.isnull().sum().sum()),
            "class_distribution": {
                k: int(v)
                for k, v in df["species"]
                .value_counts()
                .reindex(CLEAN_SPECIES_NAMES)
                .items()
            },
        },
        "models": detailed_metrics,
    }
    with open(OUTPUTS_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\nSaved trained models to:", MODELS_DIR)
    print("Saved visualizations and metrics to:", OUTPUTS_DIR)
    print("Training pipeline completed successfully.")


if __name__ == "__main__":
    train_and_evaluate()
