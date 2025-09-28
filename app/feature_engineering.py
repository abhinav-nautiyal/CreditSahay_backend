import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans and preprocesses the raw data."""
    # Handle missing values (simple imputation)
    for col in df.select_dtypes(include=["number"]).columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    for col in df.select_dtypes(include=["object"]).columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)

    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineers new features from the existing data."""
    # Example feature: debt-to-income ratio
    # Note: This is a simplified example. More complex features can be added.
    df["debt_to_income_ratio"] = (df["utility_payments"] + df["telecom_usage"]) / (df["income"] + 1) # Add 1 to avoid division by zero

    return df

def encode_and_scale(df: pd.DataFrame, preprocessor=None):
    """Encodes categorical features and scales numerical features."""
    categorical_cols = df.select_dtypes(include=["object"]).columns
    numerical_cols = df.select_dtypes(include=["number"]).columns

    if preprocessor is None:
        # Create a new preprocessor if one isn't provided (for training)
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numerical_cols),
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
            ],
            remainder='passthrough'
        )
        processed_df = preprocessor.fit_transform(df)
    else:
        # Use the existing preprocessor if provided (for prediction)
        processed_df = preprocessor.transform(df)

    # Get feature names after transformation
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        # Fallback for older scikit-learn versions or simple arrays
        feature_names = [f"feature_{i}" for i in range(processed_df.shape[1])]


    return pd.DataFrame(processed_df, columns=feature_names), preprocessor

if __name__ == "__main__":
    from data_ingestion import get_sample_data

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

    print("Feature Engineering Complete:")
    print(processed_X.head())

