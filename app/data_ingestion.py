import pandas as pd
import numpy as np
import os

def load_data(file_path: str) -> pd.DataFrame:
    """Loads data from a CSV file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found at {file_path}")
    return pd.read_csv(file_path)

def get_sample_data(n_rows=5000) -> pd.DataFrame:
    """Generates a larger, more realistic synthetic dataset for training and validation."""
    np.random.seed(42)
    
    data = {
        'age': np.random.randint(21, 70, size=n_rows),
        'gender': np.random.choice(['Male', 'Female', 'Other'], size=n_rows, p=[0.49, 0.49, 0.02]),
        'income': np.random.lognormal(mean=11, sigma=0.8, size=n_rows).astype(int),
        'education': np.random.choice(['High School', 'Bachelors', 'Masters', 'PhD', np.nan], size=n_rows, p=[0.3, 0.4, 0.2, 0.05, 0.05]),
        'occupation': np.random.choice(['Salaried', 'Business', 'Student', 'Unemployed', np.nan], size=n_rows, p=[0.5, 0.3, 0.1, 0.05, 0.05]),
        'marital_status': np.random.choice(['Single', 'Married', 'Divorced'], size=n_rows, p=[0.3, 0.6, 0.1]),
        'landholding': np.random.choice(['Owned', 'Rented', np.nan], size=n_rows, p=[0.6, 0.35, 0.05]),
        'loan_history': np.random.choice(['Good', 'Bad', 'No History'], size=n_rows, p=[0.5, 0.2, 0.3]),
        'credit_utilization': np.random.uniform(0, 1, size=n_rows),
        'utility_payments': np.random.lognormal(mean=8, sigma=0.5, size=n_rows),
        'telecom_usage': np.random.lognormal(mean=7, sigma=0.4, size=n_rows),
    }
    
    df = pd.DataFrame(data)
    
    # Create a synthetic target variable 'default'
    # Likelihood of default is influenced by a combination of factors
    score = (
        - df['income'] / 50000
        + (df['credit_utilization'] * 2)
        - (df['age'] / 10)
        + np.random.normal(0, 1, size=n_rows) # Noise
    )
    
    # Higher score means higher probability of default
    prob_default = 1 / (1 + np.exp(-score))
    df['default'] = (prob_default > 0.6).astype(int) # Thresholding to create a binary outcome

    return df

if __name__ == "__main__":
    # Generate and save the new synthetic data
    new_df = get_sample_data(n_rows=5000)
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(current_dir, "data", "sample_data.csv")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    new_df.to_csv(save_path, index=False)
    
    print(f"Synthetic data with {len(new_df)} rows saved to {save_path}")
    print("Data Head:")
    print(new_df.head())

