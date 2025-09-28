import shap
import pandas as pd

def get_shap_explanation(model, preprocessed_data: pd.DataFrame, applicant_data: pd.DataFrame) -> dict:
    """Generates SHAP explanations for a given applicant's credit score.

    Args:
        model: The trained ML model.
        preprocessed_data (pd.DataFrame): The entire preprocessed dataset used for training.
        applicant_data (pd.DataFrame): The preprocessed data for the specific applicant.

    Returns:
        dict: A dictionary containing feature importance explanations.
    """
    try:
        # For tree-based models, use TreeExplainer
        if "XGB" in str(type(model)) or "LGBM" in str(type(model)):
            explainer = shap.TreeExplainer(model)
        else:
            # For linear models, use LinearExplainer or KernelExplainer
            explainer = shap.LinearExplainer(model, preprocessed_data)

        shap_values = explainer.shap_values(applicant_data)

        # If model outputs probabilities for two classes, shap_values will be a list of two arrays.
        # We are interested in the explanation for the positive class (default = 1).
        if isinstance(shap_values, list):
            shap_values = shap_values[1] # Assuming class 1 is the positive class (default)

        # Convert SHAP values to a dictionary for easier interpretation
        explanation = {}
        for i, feature in enumerate(applicant_data.columns):
            explanation[feature] = shap_values[0][i]

        # Sort features by absolute SHAP value to show most impactful first
        sorted_explanation = dict(sorted(explanation.items(), key=lambda item: abs(item[1]), reverse=True))

        return sorted_explanation
    except Exception as e:
        print(f"Error generating SHAP explanation: {e}")
        return {"error": str(e), "message": "Could not generate SHAP explanation."}

if __name__ == "__main__":
    from data_ingestion import get_sample_data
    from feature_engineering import preprocess_data, engineer_features, encode_and_scale
    from ml_models import train_model, load_model

    # Load data
    raw_df = get_sample_data()

    # Preprocess data
    preprocessed_df = preprocess_data(raw_df.copy())

    # Engineer features
    featured_df = engineer_features(preprocessed_df.copy())

    # Separate target variable
    X = featured_df.drop("default", axis=1)
    y = featured_df["default"]

    # Encode and scale features
    processed_X = encode_and_scale(X)

    # Train model (or load if already trained)
    try:
        model = load_model()
    except FileNotFoundError:
        model, _ = train_model(processed_X, y)

    # Get explanation for a sample applicant
    sample_applicant_data = processed_X.iloc[[0]]
    explanation = get_shap_explanation(model, processed_X, sample_applicant_data)
    print("\nSHAP Explanation for sample applicant:")
    print(explanation)

