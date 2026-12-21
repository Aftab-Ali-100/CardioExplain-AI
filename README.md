# CardioExplain AI
## Explainable Heart Disease Prediction Using Machine Learning

An educational machine learning project using Random Forest, SHAP, LIME and Streamlit.

## Features
- Random Forest classification
- Interactive Streamlit dashboard
- Disease and No Disease predictions
- Human-readable explanations
- SHAP and LIME explanations

## Technologies
- Python, Pandas, NumPy
- Scikit-learn
- Streamlit
- SHAP and LIME
- Matplotlib and Joblib

## Dataset
Cardiovascular Disease Dataset:
https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset

Original records: 70,000
Records retained after cleaning: 68,986

## Model Performance
- Accuracy: 73.08%
- Precision: 75.49%
- Recall: 67.55%
- F1-score: 71.30%
- ROC-AUC: 79.95%

## Explainable AI
SHAP explains feature contributions to individual model outputs.
LIME provides local explanations of individual predictions.
Human-readable explanations make model behaviour easier to understand.

## Installation
1. Clone the GitHub repository.
2. Create a Python virtual environment.
3. Run: pip install -r requirements.txt
4. Prepare the dataset, trained model and LIME reference data.
5. Run: streamlit run app/app.py

## Limitations
- Educational and research purposes only.
- Not necessarily representative of the worldwide population.
- Model probabilities are not clinically validated risk estimates.
- SHAP and LIME explain model behaviour, not medical causes.
- Not intended for medical diagnosis or treatment.

## Application Screenshots

### Dashboard
![CardioExplain AI Dashboard](screenshots/dashboard.png)

### Prediction Results
![Prediction Results](screenshots/prediction.png)

### Explainable AI Results
![SHAP and LIME Explanations](screenshots/explanation.png)
