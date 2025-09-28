
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import roc_auc_score, accuracy_score
# import joblib
# import os

# # Placeholder for model storage path
# MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "credit_score_model.joblib")
# PREPROCESSOR_PATH = os.path.join(os.path.dirname(__file__), "models", "preprocessor.joblib")

# def train_model(X: pd.DataFrame, y: pd.Series, preprocessor, model_type: str = "logistic_regression"):
#     """Trains a credit scoring model and saves it."""
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#     if model_type == "logistic_regression":
#         model = LogisticRegression(solver='liblinear', random_state=42)
#     # elif model_type == "xgboost":
#     #     import xgboost as xgb
#     #     model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
#     # elif model_type == "lightgbm":
#     #     import lightgbm as lgb
#     #     model = lgb.LGBMClassifier(random_state=42)
#     else:
#         raise ValueError(f"Unsupported model type: {model_type}")

#     model.fit(X_train, y_train)

#     # Evaluate model
#     y_pred_proba = model.predict_proba(X_test)[:, 1]
#     y_pred = model.predict(X_test)
#     auc_score = roc_auc_score(y_test, y_pred_proba)
#     acc_score = accuracy_score(y_test, y_pred)

#     print(f"Model trained: {model_type}")
#     print(f"AUC Score: {auc_score:.4f}")
#     print(f"Accuracy Score: {acc_score:.4f}")

#     # Save model
#     os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
#     joblib.dump(model, MODEL_PATH)
#     joblib.dump(preprocessor, PREPROCESSOR_PATH)
#     print(f"Model saved to {MODEL_PATH}")

#     return model, {"auc": auc_score, "accuracy": acc_score}

# def load_model():
#     """Loads the trained model and preprocessor."""
#     if not os.path.exists(MODEL_PATH) or not os.path.exists(PREPROCESSOR_PATH):
#         raise FileNotFoundError("Model or preprocessor file not found. Please train a model first.")
    
#     model = joblib.load(MODEL_PATH)
#     preprocessor = joblib.load(PREPROCESSOR_PATH)
#     return model, preprocessor

# def predict_score(model, data: pd.DataFrame) -> pd.Series:
#     """Makes predictions using the loaded model."""
#     return model.predict_proba(data)[:, 1]

# if __name__ == "__main__":
#     from data_ingestion import get_sample_data
#     from feature_engineering import preprocess_data, engineer_features, encode_and_scale

#     # Load data
#     raw_df = get_sample_data()

#     # Preprocess data
#     preprocessed_df = preprocess_data(raw_df.copy())

#     # Engineer features
#     featured_df = engineer_features(preprocessed_df.copy())

#     # Separate target variable
#     X = featured_df.drop("default", axis=1)
#     y = featured_df["default"]

#     # Encode and scale features
#     processed_X = encode_and_scale(X)

#     # Train model
#     trained_model, metrics = train_model(processed_X, y)

#     # Make a prediction on a sample
#     sample_applicant = processed_X.iloc[[0]]
#     prediction = predict_score(trained_model, sample_applicant)
#     print(f"\nPrediction for sample applicant: {prediction[0]:.4f}")

# In backend/app/ml_models.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
import joblib
import os

# Updated model path
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "credit_score_pipeline.joblib")

def train_model(X: pd.DataFrame, y: pd.Series, preprocessor, model_type: str = "logistic_regression"):
    """Trains a credit scoring model and saves it with the preprocessor."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    if model_type == "logistic_regression":
        model = LogisticRegression(solver='liblinear', random_state=42)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    model.fit(X_train, y_train)

    # Evaluate model
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    auc_score = roc_auc_score(y_test, y_pred_proba)
    acc_score = accuracy_score(y_test, y_pred)

    print(f"Model trained: {model_type}")
    print(f"AUC Score: {auc_score:.4f}")
    print(f"Accuracy Score: {acc_score:.4f}")

    # Save model and preprocessor together
    pipeline = {"model": model, "preprocessor": preprocessor}
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Pipeline saved to {MODEL_PATH}")

    return model, {"auc": auc_score, "accuracy": acc_score}

def load_model():
    """Loads the trained model and preprocessor."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please train a model first.")
    
    pipeline = joblib.load(MODEL_PATH)
    return pipeline["model"], pipeline["preprocessor"]

def predict_score(model, data: pd.DataFrame) -> pd.Series:
    """Makes predictions using the loaded model."""
    return model.predict_proba(data)[:, 1]