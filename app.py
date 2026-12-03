"""
Iris Flower Classification — Streamlit Web Application
=====================================================
Interactive dashboard for exploring the Iris dataset, comparing three
trained Machine Learning classifiers (KNN, Decision Tree, Logistic Regression),
and predicting Iris species from flower measurements using saved Joblib models.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris

# ---------------------------------------------------------------------------
# Page Configuration & Paths
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

FEATURE_COLUMNS = [
    "Sepal Length (cm)",
    "Sepal Width (cm)",
    "Petal Length (cm)",
    "Petal Width (cm)",
]
CLEAN_SPECIES_NAMES = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]

MODEL_FILES = {
    "KNN": MODELS_DIR / "knn_model.pkl",
    "Decision Tree": MODELS_DIR / "decision_tree_model.pkl",
    "Logistic Regression": MODELS_DIR / "logistic_regression_model.pkl",
}

SPECIES_DETAILS = {
    "Iris Setosa": {
        "accent": "#4F46E5",
        "bg": "#EEF2FF",
        "desc": "Easily distinguished by its short, narrow petals and relatively wide sepals.",
    },
    "Iris Versicolor": {
        "accent": "#7C3AED",
        "bg": "#F5F3FF",
        "desc": "Medium-sized petals and sepals; sits between Setosa and Virginica in feature space.",
    },
    "Iris Virginica": {
        "accent": "#2563EB",
        "bg": "#EFF6FF",
        "desc": "Largest of the three species, featuring long and wide petals.",
    },
}


# ---------------------------------------------------------------------------
# Custom Styling (White background with subtle blue & purple accents)
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Apply clean typography, card styling, and white/blue/purple theme."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: #0F172A;
        }

        .stApp {
            background-color: #FFFFFF;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #F8FAFC 0%, #F5F3FF 100%);
            border-right: 1px solid #E2E8F0;
        }

        .hero-banner {
            background: linear-gradient(135deg, #EEF2FF 0%, #F5F3FF 55%, #EFF6FF 100%);
            border: 1px solid #DDD6FE;
            border-radius: 16px;
            padding: 1.75rem 2rem;
            margin-bottom: 1.5rem;
        }

        .hero-title {
            font-size: 1.95rem;
            font-weight: 700;
            color: #1E1B4B;
            margin: 0 0 0.45rem 0;
            line-height: 1.25;
        }

        .hero-subtitle {
            font-size: 1.02rem;
            color: #475569;
            margin: 0;
            line-height: 1.55;
        }

        .metric-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #4F46E5;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 2px 8px rgba(79, 70, 229, 0.06);
        }

        .metric-card.purple {
            border-top-color: #7C3AED;
        }

        .metric-card.blue {
            border-top-color: #2563EB;
        }

        .metric-label {
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }

        .metric-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #1E1B4B;
            line-height: 1.2;
        }

        .species-card {
            border-radius: 12px;
            padding: 1.2rem 1.3rem;
            border: 1px solid #E2E8F0;
            height: 100%;
        }

        .best-model-banner {
            background: linear-gradient(90deg, #EEF2FF 0%, #F5F3FF 100%);
            border-left: 5px solid #7C3AED;
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin: 1rem 0 1.25rem 0;
        }

        .prediction-result {
            background: linear-gradient(135deg, #EEF2FF 0%, #F5F3FF 100%);
            border: 1px solid #C4B5FD;
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            margin-top: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_iris_dataframe() -> pd.DataFrame:
    """Load the Scikit-learn Iris dataset into a clean Pandas DataFrame."""
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=FEATURE_COLUMNS)
    df["target"] = iris.target
    df["Species"] = df["target"].map(dict(enumerate(CLEAN_SPECIES_NAMES)))
    return df


@st.cache_resource
def load_trained_models() -> dict[str, Any]:
    """Load pre-trained Joblib models from the models/ directory."""
    loaded: dict[str, Any] = {}
    for name, path in MODEL_FILES.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Trained model file not found: {path}. "
                "Please run `python train_models.py` first."
            )
        loaded[name] = joblib.load(path)
    return loaded


@st.cache_data
def load_evaluation_results() -> dict[str, Any]:
    """Load evaluation metrics generated by train_models.py."""
    metrics_path = OUTPUTS_DIR / "evaluation_results.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Evaluation results not found: {metrics_path}. "
            "Please run `python train_models.py` first."
        )
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_metric_card(label: str, value: str, variant: str = "") -> str:
    """Return HTML for a styled metric card."""
    cls = f"metric-card {variant}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Page Sections
# ---------------------------------------------------------------------------
def show_home_dashboard(df: pd.DataFrame) -> None:
    """Render Section A: Home Dashboard."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">Iris Flower Classification</div>
            <p class="hero-subtitle">
                <strong>A Comparative Study of Machine Learning Classifiers</strong> —
                Explore the classic Iris botanical dataset, compare K-Nearest Neighbors,
                Decision Tree, and Logistic Regression on identical stratified splits,
                and predict flower species in real time using saved ML pipelines.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(render_metric_card("Total Samples", f"{len(df)}"), unsafe_allow_html=True)
    with col2:
        st.markdown(
            render_metric_card("Number of Features", f"{len(FEATURE_COLUMNS)}", "purple"),
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            render_metric_card("Number of Classes", f"{df['Species'].nunique()}", "blue"),
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            render_metric_card("Missing Values", f"{int(df.isnull().sum().sum())}"),
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Iris Species Categories")
    sp_cols = st.columns(3)
    counts = df["Species"].value_counts()

    for col, species in zip(sp_cols, CLEAN_SPECIES_NAMES):
        info = SPECIES_DETAILS[species]
        with col:
            st.markdown(
                f"""
                <div class="species-card" style="background-color: {info['bg']}; border-top: 4px solid {info['accent']};">
                    <h4 style="margin:0 0 0.35rem 0; color:{info['accent']};">{species}</h4>
                    <p style="font-size:0.88rem; color:#334155; margin-bottom:0.6rem;">{info['desc']}</p>
                    <span style="font-size:0.82rem; font-weight:600; color:#1E1B4B;">
                        Samples: {int(counts.get(species, 0))} (33.3%)
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.info(
        "Use the sidebar navigation to explore the dataset, inspect model evaluation "
        "metrics and confusion matrices, or test live predictions."
    )


def show_dataset_explorer(df: pd.DataFrame) -> None:
    """Render Section B: Dataset Explorer."""
    st.header("Dataset Explorer")
    st.write(
        "Inspect the built-in Scikit-learn Iris dataset (`sklearn.datasets.load_iris()`), "
        "summary statistics, missing value checks, class balance, and feature relationships."
    )

    tab1, tab2, tab3 = st.tabs(
        ["Records & Summary", "Class Distribution", "Feature Visualizations"]
    )

    with tab1:
        st.subheader("First Five Records")
        st.dataframe(df[FEATURE_COLUMNS + ["Species"]].head(5), use_container_width=True)

        st.subheader("Full Dataset Table")
        species_filter = st.multiselect(
            "Filter by Species",
            options=CLEAN_SPECIES_NAMES,
            default=CLEAN_SPECIES_NAMES,
        )
        filtered_df = df[df["Species"].isin(species_filter)]
        st.dataframe(
            filtered_df[FEATURE_COLUMNS + ["Species"]],
            use_container_width=True,
            height=300,
        )

        col_left, col_right = st.columns([2, 1])
        with col_left:
            st.subheader("Statistical Summary")
            st.dataframe(df[FEATURE_COLUMNS].describe().round(3), use_container_width=True)
        with col_right:
            st.subheader("Missing Values Check")
            missing_df = pd.DataFrame(
                {
                    "Column": FEATURE_COLUMNS + ["Species"],
                    "Missing Count": [
                        int(df[c].isnull().sum()) for c in FEATURE_COLUMNS + ["Species"]
                    ],
                }
            )
            st.dataframe(missing_df, use_container_width=True, hide_index=True)
            st.success("Dataset is clean: 0 missing values.")

    with tab2:
        st.subheader("Class Distribution")
        dist_df = (
            df["Species"]
            .value_counts()
            .reindex(CLEAN_SPECIES_NAMES)
            .reset_index()
        )
        dist_df.columns = ["Species", "Count"]

        chart = (
            alt.Chart(dist_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=60)
            .encode(
                x=alt.X("Species:N", sort=CLEAN_SPECIES_NAMES, title="Iris Species"),
                y=alt.Y("Count:Q", title="Number of Samples"),
                color=alt.Color(
                    "Species:N",
                    scale=alt.Scale(
                        domain=CLEAN_SPECIES_NAMES,
                        range=["#4F46E5", "#7C3AED", "#2563EB"],
                    ),
                    legend=None,
                ),
                tooltip=["Species", "Count"],
            )
            .properties(height=360)
        )
        st.altair_chart(chart, use_container_width=True)
        st.dataframe(dist_df, use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Interactive Feature Scatter Plot")
        c1, c2 = st.columns(2)
        with c1:
            x_feat = st.selectbox("X-Axis Feature", FEATURE_COLUMNS, index=2)
        with c2:
            y_feat = st.selectbox("Y-Axis Feature", FEATURE_COLUMNS, index=3)

        scatter = (
            alt.Chart(df)
            .mark_circle(size=85, opacity=0.82)
            .encode(
                x=alt.X(x_feat, scale=alt.Scale(zero=False)),
                y=alt.Y(y_feat, scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "Species:N",
                    scale=alt.Scale(
                        domain=CLEAN_SPECIES_NAMES,
                        range=["#4F46E5", "#7C3AED", "#2563EB"],
                    ),
                ),
                tooltip=FEATURE_COLUMNS + ["Species"],
            )
            .interactive()
            .properties(height=420)
        )
        st.altair_chart(scatter, use_container_width=True)

        st.subheader("Generated Feature Distribution & Pair Plots")
        img_col1, img_col2 = st.columns(2)
        feature_img = OUTPUTS_DIR / "feature_analysis.png"
        pair_img = OUTPUTS_DIR / "pair_plot.png"
        with img_col1:
            if feature_img.exists():
                st.image(str(feature_img), caption="Feature Distributions by Species", use_container_width=True)
        with img_col2:
            if pair_img.exists():
                st.image(str(pair_img), caption="Iris Dataset Pair Plot", use_container_width=True)


def show_model_comparison(eval_data: dict[str, Any]) -> None:
    """Render Section C: Model Comparison."""
    st.header("Model Comparison")
    st.write(
        "All three models were trained on the exact same stratified 80/20 split "
        f"({eval_data['dataset']['train_samples']} train / "
        f"{eval_data['dataset']['test_samples']} test samples, `random_state=42`)."
    )

    models_dict = eval_data["models"]
    rows = []
    for name, m in models_dict.items():
        rows.append(
            {
                "Model": name,
                "Accuracy": m["accuracy"],
                "Precision (Macro)": m["precision_macro"],
                "Recall (Macro)": m["recall_macro"],
                "F1-Score (Macro)": m["f1_macro"],
                "Training Time (ms)": m["training_time_ms"],
            }
        )
    comp_df = pd.DataFrame(rows)

    # Identify best-performing model(s) dynamically from actual test results
    max_acc = comp_df["Accuracy"].max()
    top_models = comp_df[comp_df["Accuracy"] == max_acc]
    if len(top_models) > 1:
        # Tie-breaker: fastest training time among tied top accuracy models
        best_row = top_models.sort_values("Training Time (ms)").iloc[0]
        tied_names = ", ".join(top_models["Model"].tolist())
        st.markdown(
            f"""
            <div class="best-model-banner">
                <strong>Top Performing Models:</strong> {tied_names} tied at
                <strong>{max_acc * 100:.2f}%</strong> test accuracy &
                <strong>{best_row['F1-Score (Macro)'] * 100:.2f}%</strong> macro F1-score.
                Fastest among tied leaders: <strong>{best_row['Model']}</strong>
                ({best_row['Training Time (ms)']:.4f} ms).
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        best_row = top_models.iloc[0]
        st.markdown(
            f"""
            <div class="best-model-banner">
                <strong>Best Performing Model:</strong> {best_row['Model']} achieved
                <strong>{best_row['Accuracy'] * 100:.2f}%</strong> test accuracy,
                <strong>{best_row['F1-Score (Macro)'] * 100:.2f}%</strong> macro F1-score,
                in <strong>{best_row['Training Time (ms)']:.4f} ms</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Formatted comparison table
    display_df = comp_df.copy()
    for col in ["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"]:
        display_df[col] = display_df[col].map(lambda v: f"{v * 100:.2f}%")
    display_df["Training Time (ms)"] = display_df["Training Time (ms)"].map(
        lambda v: f"{v:.4f} ms"
    )
    st.subheader("Evaluation Metrics Table")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Interactive Comparison Charts
    st.subheader("Interactive Performance Charts")
    c1, c2 = st.columns(2)
    with c1:
        acc_df = comp_df[["Model", "Accuracy"]].copy()
        acc_df["Accuracy (%)"] = (acc_df["Accuracy"] * 100).round(2)
        acc_chart = (
            alt.Chart(acc_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=55)
            .encode(
                x=alt.X("Model:N", title="Classifier"),
                y=alt.Y("Accuracy (%):Q", scale=alt.Scale(domain=[0, 105])),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(range=["#4F46E5", "#7C3AED", "#2563EB"]),
                    legend=None,
                ),
                tooltip=["Model", "Accuracy (%)"],
            )
            .properties(title="Accuracy Comparison (%)", height=340)
        )
        st.altair_chart(acc_chart, use_container_width=True)

    with c2:
        melted = comp_df.melt(
            id_vars="Model",
            value_vars=["Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"],
            var_name="Metric",
            value_name="Score",
        )
        melted["Score (%)"] = (melted["Score"] * 100).round(2)
        metrics_chart = (
            alt.Chart(melted)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Model:N", title="Classifier"),
                y=alt.Y("Score (%):Q", scale=alt.Scale(domain=[0, 105])),
                xOffset="Metric:N",
                color=alt.Color(
                    "Metric:N",
                    scale=alt.Scale(range=["#4F46E5", "#7C3AED", "#0EA5E9"]),
                ),
                tooltip=["Model", "Metric", "Score (%)"],
            )
            .properties(title="Precision, Recall & F1-Score (%)", height=340)
        )
        st.altair_chart(metrics_chart, use_container_width=True)

    # Confusion Matrices
    st.subheader("Confusion Matrices")
    cm_cols = st.columns(3)
    cm_files = [
        ("KNN", OUTPUTS_DIR / "confusion_matrix_knn.png"),
        ("Decision Tree", OUTPUTS_DIR / "confusion_matrix_decision_tree.png"),
        ("Logistic Regression", OUTPUTS_DIR / "confusion_matrix_logistic_regression.png"),
    ]
    for col, (label, path) in zip(cm_cols, cm_files):
        with col:
            if path.exists():
                st.image(str(path), caption=f"{label} Confusion Matrix", use_container_width=True)

    # Decision Tree Visualization
    dt_img = OUTPUTS_DIR / "decision_tree.png"
    if dt_img.exists():
        st.subheader("Decision Tree Structure Visualization")
        st.image(str(dt_img), caption="Trained Decision Tree Classifier", use_container_width=True)


def show_flower_prediction(models: dict[str, Any]) -> None:
    """Render Section D: Flower Prediction."""
    st.header("Flower Prediction")
    st.write(
        "Enter the four botanical measurements below, choose a trained classifier, "
        "and click **Predict Species**."
    )

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            sepal_length = st.number_input(
                "Sepal Length (cm)", min_value=0.0, max_value=15.0, value=5.1, step=0.1
            )
            petal_length = st.number_input(
                "Petal Length (cm)", min_value=0.0, max_value=15.0, value=1.4, step=0.1
            )
        with col2:
            sepal_width = st.number_input(
                "Sepal Width (cm)", min_value=0.0, max_value=15.0, value=3.5, step=0.1
            )
            petal_width = st.number_input(
                "Petal Width (cm)", min_value=0.0, max_value=15.0, value=0.2, step=0.1
            )

        selected_model_name = st.selectbox(
            "Select Classification Model",
            options=["KNN", "Decision Tree", "Logistic Regression"],
        )
        submitted = st.form_submit_button("Predict Species", type="primary", use_container_width=True)

    if submitted:
        measurements = [sepal_length, sepal_width, petal_length, petal_width]
        if any(val <= 0 or np.isnan(val) for val in measurements):
            st.error(
                "Invalid measurements: all four flower measurements must be strictly "
                "greater than 0 cm."
            )
            return

        input_df = pd.DataFrame([measurements], columns=FEATURE_COLUMNS)
        model = models[selected_model_name]

        pred_idx = int(model.predict(input_df)[0])
        predicted_species = CLEAN_SPECIES_NAMES[pred_idx]

        confidence_text = "Not supported by model"
        probs = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(input_df)[0]
            confidence_pct = float(probs[pred_idx] * 100.0)
            confidence_text = f"{confidence_pct:.2f}%"

        accent = SPECIES_DETAILS[predicted_species]["accent"]
        st.markdown(
            f"""
            <div class="prediction-result">
                <div style="font-size:0.85rem; font-weight:600; color:#64748B; text-transform:uppercase;">
                    Predicted Iris Species ({selected_model_name})
                </div>
                <div style="font-size:1.85rem; font-weight:700; color:{accent}; margin:0.25rem 0;">
                    {predicted_species}
                </div>
                <div style="font-size:1rem; color:#1E1B4B;">
                    <strong>Confidence Score:</strong> {confidence_text}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.subheader("Input Measurements")
            summary_df = pd.DataFrame(
                {
                    "Feature": FEATURE_COLUMNS,
                    "Value (cm)": measurements,
                }
            )
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

        with res_col2:
            if probs is not None:
                st.subheader("Class Probability Breakdown")
                prob_df = pd.DataFrame(
                    {
                        "Species": CLEAN_SPECIES_NAMES,
                        "Probability (%)": [round(float(p * 100), 2) for p in probs],
                    }
                )
                prob_chart = (
                    alt.Chart(prob_df)
                    .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                    .encode(
                        x=alt.X("Probability (%):Q", scale=alt.Scale(domain=[0, 100])),
                        y=alt.Y("Species:N", sort=CLEAN_SPECIES_NAMES),
                        color=alt.Color(
                            "Species:N",
                            scale=alt.Scale(
                                domain=CLEAN_SPECIES_NAMES,
                                range=["#4F46E5", "#7C3AED", "#2563EB"],
                            ),
                            legend=None,
                        ),
                        tooltip=["Species", "Probability (%)"],
                    )
                    .properties(height=180)
                )
                st.altair_chart(prob_chart, use_container_width=True)


def show_about_project() -> None:
    """Render Section E: About Project."""
    st.header("About Project")

    st.subheader("Project Objective")
    st.write(
        "Build an end-to-end, reproducible Machine Learning application that classifies "
        "Iris flowers into **Iris Setosa**, **Iris Versicolor**, and **Iris Virginica** "
        "from four botanical measurements while comparing three classic supervised learning algorithms."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Algorithms Used")
        st.markdown(
            """
            - **K-Nearest Neighbors (KNN):** `k=5` wrapped in a `Pipeline` with `StandardScaler`.
            - **Decision Tree:** `DecisionTreeClassifier(random_state=42)` with interpretable split rules.
            - **Logistic Regression:** `LogisticRegression(max_iter=1000, random_state=42)` wrapped in a `Pipeline` with `StandardScaler`.
            """
        )

        st.subheader("Dataset Information")
        st.markdown(
            """
            - **Source:** Built-in `sklearn.datasets.load_iris()`
            - **Samples:** 150 (50 per species, balanced)
            - **Features:** Sepal Length, Sepal Width, Petal Length, Petal Width (in cm)
            - **Split:** 80% Training (120) / 20% Testing (30), stratified with `random_state=42`
            """
        )

    with col2:
        st.subheader("Technologies Used")
        st.markdown(
            """
            - **Language:** Python
            - **ML & Data:** Scikit-learn, Pandas, NumPy, Joblib
            - **Visualization:** Matplotlib, Seaborn, Altair
            - **Web Dashboard:** Streamlit
            """
        )

        st.subheader("Project Limitations")
        st.markdown(
            """
            - Small dataset size (150 total samples, 30 test samples) can lead to tied or high test scores.
            - Assumes measurements are provided in centimeters and belong to one of the three Iris species.
            """
        )

    st.subheader("Future Scope")
    st.markdown(
        """
        - Add k-fold cross-validation and hyperparameter tuning (GridSearchCV).
        - Support batch CSV upload for predicting multiple flowers at once.
        - Add model explainability (SHAP or feature importance breakdowns per prediction).
        """
    )


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()

    try:
        df = load_iris_dataframe()
        models = load_trained_models()
        eval_data = load_evaluation_results()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    with st.sidebar:
        st.markdown("## 🌸 Iris ML Studio")
        st.caption("Comparative Classifier Dashboard")
        st.divider()
        page = st.radio(
            "Navigation",
            options=[
                "Home Dashboard",
                "Dataset Explorer",
                "Model Comparison",
                "Flower Prediction",
                "About Project",
            ],
        )
        st.divider()
        st.caption("Models loaded from `models/*.pkl` via Joblib.")

    if page == "Home Dashboard":
        show_home_dashboard(df)
    elif page == "Dataset Explorer":
        show_dataset_explorer(df)
    elif page == "Model Comparison":
        show_model_comparison(eval_data)
    elif page == "Flower Prediction":
        show_flower_prediction(models)
    elif page == "About Project":
        show_about_project()


if __name__ == "__main__":
    main()
