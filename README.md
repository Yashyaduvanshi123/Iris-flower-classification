# Iris Flower Classification – A Comparative Study of Machine Learning Classifiers

An end-to-end, beginner-friendly Machine Learning project that classifies Iris flowers into **Iris Setosa**, **Iris Versicolor**, and **Iris Virginica** using four botanical measurements, compares three supervised classification algorithms on an identical stratified split, generates publication-ready visualizations, and serves real-time predictions via an interactive **Streamlit** web dashboard.

---

## 1. Project Objectives

- Build a clean, reproducible Machine Learning pipeline using the built-in Scikit-learn Iris dataset.
- Compare three classic classifiers (**K-Nearest Neighbors**, **Decision Tree**, and **Logistic Regression**) on the exact same 80/20 stratified train/test split.
- Evaluate models with **Accuracy**, **Macro Precision**, **Macro Recall**, **Macro F1-Score**, **Training Time**, and **Confusion Matrices**.
- Persist trained models with **Joblib** so the Streamlit application performs instant predictions without retraining.
- Provide an intuitive, responsive web interface for dataset exploration, model comparison, and live flower species prediction.

---

## 2. Dataset Details

- **Source:** `sklearn.datasets.load_iris()`
- **Total Samples:** 150 (50 samples per species)
- **Missing Values:** 0
- **Features (4 numerical measurements in cm):**
  1. Sepal Length (cm)
  2. Sepal Width (cm)
  3. Petal Length (cm)
  4. Petal Width (cm)
- **Target Classes (3):**
  1. `Iris Setosa`
  2. `Iris Versicolor`
  3. `Iris Virginica`
- **Train/Test Split:** 80% Training (120 samples) / 20% Testing (30 samples) using `train_test_split(..., test_size=0.2, random_state=42, stratify=y)`.

---

## 3. Machine Learning Algorithms

1. **K-Nearest Neighbors (KNN):**
   - `KNeighborsClassifier(n_neighbors=5)` wrapped in a Scikit-learn `Pipeline` with `StandardScaler()`.
2. **Decision Tree:**
   - `DecisionTreeClassifier(random_state=42)` with full tree structure visualization.
3. **Logistic Regression:**
   - `LogisticRegression(max_iter=1000, random_state=42)` wrapped in a Scikit-learn `Pipeline` with `StandardScaler()`.

---

## 4. Evaluation Metrics

All models are evaluated on the held-out 20% test set using:
- **Accuracy**
- **Precision (Macro Average)**
- **Recall (Macro Average)**
- **F1-Score (Macro Average)**
- **Training Time (ms)**
- **Confusion Matrix**

---

## 5. Technologies Used

- **Python**
- **Scikit-learn**
- **Pandas & NumPy**
- **Matplotlib & Seaborn**
- **Streamlit & Altair**
- **Joblib**

---

## 6. Project Structure

```text
iris-flower-classification/
│
├── app.py                                      # Streamlit web application
├── train_models.py                             # Training, evaluation, and plotting script
├── requirements.txt                            # Python dependencies
├── README.md                                   # Project documentation
│
├── models/
│   ├── knn_model.pkl                           # Saved KNN pipeline
│   ├── decision_tree_model.pkl                 # Saved Decision Tree model
│   └── logistic_regression_model.pkl           # Saved Logistic Regression pipeline
│
├── outputs/
│   ├── evaluation_results.json                 # Real evaluation metrics & dataset stats
│   ├── model_comparison.png                    # Combined accuracy & metrics chart
│   ├── model_accuracy_comparison.png           # Accuracy bar chart
│   ├── model_metrics_comparison.png            # Precision, Recall & F1-Score chart
│   ├── confusion_matrix_knn.png                # KNN confusion matrix
│   ├── confusion_matrix_decision_tree.png      # Decision Tree confusion matrix
│   ├── confusion_matrix_logistic_regression.png# Logistic Regression confusion matrix
│   ├── feature_analysis.png                    # Feature distribution histograms
│   ├── pair_plot.png                           # Dataset pair plot
│   └── decision_tree.png                       # Decision Tree visualization
│
└── notebooks/
    └── iris_classification.ipynb               # Interactive exploratory notebook
```

---

## 7. Installation Instructions

1. Navigate to the project directory:

```bash
cd iris-flower-classification
```

2. (Optional) Create and activate a virtual environment:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## 8. How to Run the Project

1. **Train all models and generate evaluation metrics & charts:**

```bash
python train_models.py
```

2. **Launch the Streamlit web application:**

```bash
streamlit run app.py
```

3. Open the local URL shown in the terminal (typically `http://localhost:8501`) in your browser.

---

## 9. Screenshots & Generated Visualizations

After running `python train_models.py`, all charts are saved in `outputs/` and rendered directly inside the Streamlit dashboard:

- **Model Comparison:** `outputs/model_comparison.png`
- **Confusion Matrices:** `outputs/confusion_matrix_knn.png`, `outputs/confusion_matrix_decision_tree.png`, `outputs/confusion_matrix_logistic_regression.png`
- **Feature Analysis & Pair Plot:** `outputs/feature_analysis.png`, `outputs/pair_plot.png`
- **Decision Tree Visualization:** `outputs/decision_tree.png`

---

## 10. Future Scope

- Add k-fold cross-validation and `GridSearchCV` hyperparameter tuning.
- Support batch predictions via CSV file upload in the Streamlit app.
- Integrate feature importance and per-prediction explainability (e.g., SHAP).
- Containerize the application with Docker for cloud deployment.
