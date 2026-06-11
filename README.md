# Heart Disease Risk Prediction

## Project Goal
Build an end-to-end ML pipeline that predicts a patient's risk of heart disease
based on clinical measurements, compare multiple models, interpret what drives
predictions, and deploy a simple interactive app.

## Why this project
- Real, well-understood dataset → focus on technique, not data cleaning chaos
- Binary classification with class imbalance considerations (relevant in healthcare)
- Model interpretability (SHAP) is highly valued for medical ML
- Deployable demo for portfolio/interviews

## Dataset
UCI Heart Disease Dataset (Cleveland subset, 303 rows, 14 features)
Download from: https://archive.ics.uci.edu/dataset/45/heart+disease
Or via Kaggle: search "Heart Disease UCI"

Place the CSV as: `data/heart.csv`

Columns include: age, sex, chest pain type (cp), resting blood pressure (trestbps),
cholesterol (chol), fasting blood sugar (fbs), resting ECG (restecg),
max heart rate (thalach), exercise-induced angina (exang), ST depression (oldpeak),
slope, number of major vessels (ca), thalassemia (thal), and target (0 = no disease, 1 = disease)

## Project Roadmap (suggested order)

### Phase 1: EDA (this week)
- Load data, check shape, types, missing values
- Distribution plots for numeric features
- Class balance check (target variable)
- Correlation heatmap
- Notes: write down 3-4 observations (e.g., "older patients show higher risk", any surprising correlations)

### Phase 2: Preprocessing & Feature Engineering
- Handle missing values (this dataset has a few '?' encoded as missing)
- Encode categorical variables if needed
- Scale numeric features (StandardScaler)
- Optional: create derived features (e.g., age groups, BP categories)

### Phase 3: Modeling
- Train/test split (stratified, since classes may be imbalanced)
- Models to try: Logistic Regression, Random Forest, XGBoost, SVM
- Metrics: accuracy, precision, recall, F1, ROC-AUC
- Cross-validation for robustness
- Hyperparameter tuning (GridSearchCV) on best 1-2 models

### Phase 4: Interpretability
- Feature importance (tree-based models)
- SHAP values to explain individual predictions
- Write 2-3 insights: which features matter most and does that match medical intuition?

### Phase 5: Deployment
- Streamlit app: user inputs values via sliders/dropdowns, get prediction + confidence
- Deploy on Streamlit Community Cloud (free)

### Phase 6: Documentation
- Update this README with results table
- Add "Limitations" section (small dataset, single hospital population, etc.)
- Add screenshots of the app

## Files
- `notebooks/01_eda.py` — starter EDA script (run as Jupyter cells in VSCode/Jupyter)
- `requirements.txt` — Python packages needed

## Results
(Fill this in as you go)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|-----|---------|
|       |          |           |        |     |         |

## Limitations
(Fill this in at the end)
