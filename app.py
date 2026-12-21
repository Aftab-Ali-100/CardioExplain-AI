
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from lime.lime_tabular import LimeTabularExplainer


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Heart Disease XAI",
    page_icon="❤️",
    layout="wide"
)

st.markdown('\n<style>\n\n/* Main application background */\n.stApp {\n    background-color: #F5F7FB;\n    color: #1F2937;\n}\n\n/* Main content area */\n.block-container {\n    padding-top: 2rem;\n    padding-bottom: 3rem;\n    max-width: 1200px;\n}\n\n/* Main headings */\nh1, h2, h3 {\n    color: #17365D !important;\n    font-weight: 700 !important;\n}\n\n/* Sidebar */\nsection[data-testid="stSidebar"] {\n    background-color: #FFFFFF;\n    border-right: 1px solid #E5E7EB;\n}\n\n/* Buttons */\n.stButton button,\n.stFormSubmitButton button {\n    background-color: #176B87;\n    color: white;\n    border-radius: 8px;\n    border: none;\n    padding: 0.6rem 1.2rem;\n    font-weight: 600;\n}\n\n/* Metric cards */\ndiv[data-testid="stMetric"] {\n    background-color: #FFFFFF;\n    border: 1px solid #E5E7EB;\n    padding: 18px;\n    border-radius: 12px;\n}\n\n/* Input fields */\ndiv[data-baseweb="input"],\ndiv[data-baseweb="select"] {\n    border-radius: 8px;\n}\n\n</style>\n', unsafe_allow_html=True)


# --------------------------------------------------
# 2. Load model and explanation resources
# --------------------------------------------------

PROJECT_PATH = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_PATH / "models" / "heart_disease_model.pkl"
LIME_DATA_PATH = PROJECT_PATH / "data" / "lime_training_data.csv"


@st.cache_resource
def load_resources():

    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    feature_names = artifact["feature_names"]

    training_data = pd.read_csv(LIME_DATA_PATH)
    training_data = training_data[feature_names]

    shap_explainer = shap.TreeExplainer(model)

    lime_explainer = LimeTabularExplainer(
        training_data=training_data.values,
        feature_names=feature_names,
        class_names=["No Disease", "Disease"],
        mode="classification",
        random_state=42
    )

    return model, feature_names, shap_explainer, lime_explainer


try:
    model, feature_names, shap_explainer, lime_explainer = load_resources()

except Exception as error:
    st.error(f"Could not load model or explanation resources: {error}")
    st.stop()



# --------------------------------------------------
# Professional Sidebar
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        """
        <h2 style="color:#176B87;">❤️ CardioExplain AI</h2>
        <p style="color:#64748B;">Healthcare XAI Dashboard</p>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Prediction", "About Project"]
    )

    st.divider()

    st.markdown("### Model Information")
    st.caption("Algorithm: Random Forest")
    st.caption("Explainability: SHAP + LIME")
    st.caption("Dataset: Cardiovascular Disease")

    st.divider()

    st.info(
        "Educational project only. "
        "Not a medical diagnostic tool."
    )



# --------------------------------------------------
# About Project Page
# --------------------------------------------------

if page == "About Project":

    st.title("About CardioExplain AI")

    st.write(
        "CardioExplain AI is an educational machine learning "
        "project that predicts cardiovascular disease dataset "
        "labels and explains model predictions."
    )

    st.divider()

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", "68,986")
    col2.metric("Input Features", "11")
    col3.metric("Algorithm", "Random Forest")

    st.subheader("Explainable AI Methods")

    st.markdown("""
    **1. SHAP**

    Explains how individual features contribute to a model prediction.

    **2. LIME**

    Explains an individual prediction by examining nearby variations
    in the input data.
    """)

    st.subheader("Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", "73.08%")
    col2.metric("Precision", "75.49%")
    col3.metric("Recall", "67.55%")
    col4.metric("ROC-AUC", "79.95%")

    st.warning(
        "This project is for educational and research purposes only. "
        "It is not clinically validated and must not be used "
        "for diagnosis or treatment."
    )

    st.stop()


# --------------------------------------------------
# 3. Application heading
# --------------------------------------------------

st.title("❤️ Explainable Heart Disease Prediction")

st.write(
    "An educational machine learning application "
    "using Random Forest, SHAP and LIME."
)

st.warning(
    "Educational demonstration only. This model is not "
    "a medical diagnostic tool and must not be used "
    "for healthcare decisions."
)

st.divider()


# --------------------------------------------------

# --------------------------------------------------
# 4. Professional Patient Input Form
# --------------------------------------------------

st.header("Patient Assessment")
st.write(
    "Enter the information below to generate a model prediction "
    "and understand the factors influencing it."
)

with st.form("prediction_form"):

    personal_col, health_col, lifestyle_col = st.columns(3)

    # Personal details
    with personal_col:

        st.subheader("👤 Personal Details")

        age_years = st.number_input(
            "Age (years)",
            min_value=18,
            max_value=100,
            value=45,
            step=1,
            format="%d"
        )

        gender_label = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        gender = 2 if gender_label == "Male" else 1

        height = st.number_input(
            "Height (cm)",
            min_value=80,
            max_value=250,
            value=165
        )

        weight = st.number_input(
            "Weight (kg)",
            min_value=20.0,
            max_value=300.0,
            value=70.0
        )

    # Health measurements
    with health_col:

        st.subheader("❤️ Health Measurements")

        ap_hi = st.number_input(
            "Systolic blood pressure",
            min_value=1,
            max_value=500,
            value=120
        )

        ap_lo = st.number_input(
            "Diastolic blood pressure",
            min_value=1,
            max_value=500,
            value=80
        )

        cholesterol = st.selectbox(
            "Cholesterol category",
            [1, 2, 3],
            format_func=lambda x: {
                1: "1 - Normal",
                2: "2 - Above normal",
                3: "3 - Well above normal"
            }[x]
        )

        gluc = st.selectbox(
            "Glucose category",
            [1, 2, 3],
            format_func=lambda x: {
                1: "1 - Normal",
                2: "2 - Above normal",
                3: "3 - Well above normal"
            }[x]
        )

    # Lifestyle
    with lifestyle_col:

        st.subheader("🏃 Lifestyle")

        smoke = st.selectbox(
            "Smoking",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        alco = st.selectbox(
            "Alcohol intake",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        active = st.selectbox(
            "Physical activity",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict and Explain",
        type="primary",
        use_container_width=True
    )


# 5. Prediction
# --------------------------------------------------

if submitted:

    if ap_hi <= ap_lo:

        st.warning(
            "The systolic reading is less than or equal to "
            "the diastolic reading. Please check the entered values."
        )

    else:

        input_data = pd.DataFrame([{
            "gender": gender,
            "height": height,
            "weight": weight,
            "ap_hi": ap_hi,
            "ap_lo": ap_lo,
            "cholesterol": cholesterol,
            "gluc": gluc,
            "smoke": smoke,
            "alco": alco,
            "active": active,
            "age_years": age_years
        }])

        input_data = input_data[feature_names]

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        disease_index = list(model.classes_).index(1)
        no_disease_index = list(model.classes_).index(0)

        disease_probability = probabilities[disease_index]
        no_disease_probability = probabilities[no_disease_index]

        st.divider()

        st.header("Prediction Results")

        st.write(
            "Here is the result generated by the Random Forest model."
        )

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            if prediction == 1:
                st.markdown(
                    """
                    <div style="
                        background-color:#FFF1F0;
                        border:1px solid #FECACA;
                        border-radius:12px;
                        padding:22px;
                    ">
                        <p style="color:#991B1B;margin:0;">
                            PREDICTED CLASS
                        </p>
                        <h2 style="color:#B91C1C;margin:8px 0;">
                            Disease
                        </h2>
                        <p style="color:#7F1D1D;margin:0;">
                            Dataset label: 1
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    """
                    <div style="
                        background-color:#ECFDF5;
                        border:1px solid #A7F3D0;
                        border-radius:12px;
                        padding:22px;
                    ">
                        <p style="color:#065F46;margin:0;">
                            PREDICTED CLASS
                        </p>
                        <h2 style="color:#047857;margin:8px 0;">
                            No Disease
                        </h2>
                        <p style="color:#064E3B;margin:0;">
                            Dataset label: 0
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        with result_col2:

            st.markdown(
                f"""
                <div style="
                    background-color:#EFF6FF;
                    border:1px solid #BFDBFE;
                    border-radius:12px;
                    padding:22px;
                ">
                    <p style="color:#1E40AF;margin:0;">
                        MODEL PROBABILITY
                    </p>
                    <h2 style="color:#1D4ED8;margin:8px 0;">
                        {disease_probability * 100:.2f}%
                    </h2>
                    <p style="color:#1E3A8A;margin:0;">
                        Disease class probability
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.caption(
            f"No Disease class probability: "
            f"{no_disease_probability * 100:.2f}%"
        )

        st.info(
            "These are model outputs for dataset labels, "
            "not clinically validated health-risk estimates."
        )


        
# --------------------------------------------------
# 6. Simple Human-Readable Explanation
# --------------------------------------------------

st.divider()

st.header("💡 Understanding the Prediction")

st.write(
    "Here are the main factors that influenced the model's prediction, "
    "explained in simple language."
)

try:

    # Calculate SHAP values for the Disease class
    shap_values = shap_explainer.shap_values(input_data)

    if isinstance(shap_values, list):

        class_shap_values = shap_values[disease_index][0]

    elif np.asarray(shap_values).ndim == 3:

        class_shap_values = np.asarray(
            shap_values
        )[0, :, disease_index]

    else:

        class_shap_values = np.asarray(shap_values)[0]

    class_shap_values = np.asarray(
        class_shap_values
    ).flatten()

    # User-friendly feature names
    friendly_names = {
        "ap_hi": "Systolic blood pressure",
        "ap_lo": "Diastolic blood pressure",
        "age_years": "Age",
        "cholesterol": "Cholesterol level",
        "gluc": "Glucose level",
        "active": "Physical activity",
        "alco": "Alcohol intake",
        "smoke": "Smoking",
        "weight": "Weight",
        "height": "Height",
        "gender": "Gender"
    }

    # Get the five most influential features
    feature_importance = sorted(
        zip(feature_names, class_shap_values),
        key=lambda item: abs(item[1]),
        reverse=True
    )[:5]

    if prediction == 1:

        prediction_text = "Disease"

    else:

        prediction_text = "No Disease"

    st.markdown(
        f"""
        <div style="
            background-color:#FFFFFF;
            border:1px solid #E5E7EB;
            border-radius:12px;
            padding:20px;
        ">
            <h3 style="color:#17365D;margin-top:0;">
                Why did the model make this prediction?
            </h3>
            <p style="color:#475569;font-size:16px;">
                The model predicted <b>{prediction_text}</b>.
                The following five features had the largest
                influence on its Disease-class output.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Main Influencing Factors")

    for feature, contribution in feature_importance:

        readable_name = friendly_names.get(
            feature,
            feature.replace("_", " ").title()
        )

        feature_value = input_data.iloc[0][feature]

        if contribution > 0:

            direction = "Towards Disease"
            direction_color = "#B91C1C"
            background_color = "#FEF2F2"

        elif contribution < 0:

            direction = "Towards No Disease"
            direction_color = "#047857"
            background_color = "#ECFDF5"

        else:

            direction = "No directional contribution"
            direction_color = "#64748B"
            background_color = "#F1F5F9"

        st.markdown(
            f"""
            <div style="
                background-color:{background_color};
                border:1px solid #E5E7EB;
                border-radius:10px;
                padding:15px;
                margin-bottom:10px;
            ">
                <div style="
                    display:flex;
                    justify-content:space-between;
                    flex-wrap:wrap;
                    gap:8px;
                ">
                    <b style="color:#17365D;">
                        {readable_name}
                    </b>
                    <b style="color:{direction_color};">
                        {direction}
                    </b>
                </div>
                <p style="color:#64748B;margin:6px 0 0 0;">
                    Entered value: {feature_value}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.info(
        "These explanations describe how the model used the entered "
        "information. They do not identify medical causes or establish "
        "whether a person actually has heart disease."
    )

except Exception as error:

    st.error(f"Could not generate the simple explanation: {error}")


# --------------------------------------------------
# 7. Advanced Technical Explanations
# --------------------------------------------------

with st.expander("🔬 View Advanced SHAP and LIME Explanations"):

    st.write(
        "This section contains the original technical charts "
        "for users who want to examine the mathematical explanations."
    )

    # SHAP technical chart
    st.subheader("SHAP Waterfall Plot")

    try:

        expected_value = np.asarray(
            shap_explainer.expected_value
        )

        if expected_value.ndim > 0:
            base_value = expected_value[disease_index]
        else:
            base_value = expected_value.item()

        explanation = shap.Explanation(
            values=class_shap_values,
            base_values=base_value,
            data=input_data.iloc[0].values,
            feature_names=feature_names
        )

        fig = plt.figure(figsize=(10, 6))

        shap.plots.waterfall(
            explanation,
            show=False
        )

        st.pyplot(fig)
        plt.close(fig)

    except Exception as error:

        st.error(f"SHAP chart error: {error}")

    # LIME technical chart
    st.divider()
    st.subheader("LIME Feature Contribution Chart")

    try:

        lime_explanation = lime_explainer.explain_instance(
            data_row=input_data.iloc[0].values,
            predict_fn=model.predict_proba,
            num_features=len(feature_names),
            labels=(disease_index,)
        )

        lime_results = lime_explanation.as_list(
            label=disease_index
        )

        lime_features = [
            item[0] for item in lime_results
        ]

        lime_weights = [
            item[1] for item in lime_results
        ]

        fig, ax = plt.subplots(figsize=(10, 6))

        positions = np.arange(len(lime_weights))

        ax.barh(positions, lime_weights)
        ax.set_yticks(positions)
        ax.set_yticklabels(lime_features)
        ax.axvline(0, linewidth=1)

        ax.set_xlabel("Contribution to Disease class")
        ax.set_title("LIME Local Feature Contributions")
        ax.invert_yaxis()

        st.pyplot(fig)
        plt.close(fig)

    except Exception as error:

        st.error(f"LIME explanation error: {error}")


# 8. Footer
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="
        background-color:#FFFFFF;
        border:1px solid #E5E7EB;
        border-radius:12px;
        padding:22px;
        text-align:center;
        margin-top:20px;
    ">
        <h3 style="color:#17365D;margin-bottom:8px;">
            ❤️ CardioExplain AI
        </h3>
        <p style="color:#64748B;margin:5px;">
            Explainable Heart Disease Prediction
        </p>
        <p style="color:#64748B;margin:5px;">
            Random Forest &nbsp; | &nbsp; SHAP &nbsp; | &nbsp; LIME
        </p>
        <hr style="border:0;border-top:1px solid #E5E7EB;">
        <p style="color:#94A3B8;font-size:13px;margin-bottom:0;">
            Educational and research purposes only.
            Not intended for medical diagnosis or treatment.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
