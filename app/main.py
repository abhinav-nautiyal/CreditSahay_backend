# # In backend/app/main.py

print("--- SERVER IS LOADING LATEST CODE ---")
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
import json
import pandas as pd
from sqlalchemy.orm import Session

from .data_ingestion import get_sample_data
from .feature_engineering import preprocess_data, engineer_features, encode_and_scale
from .ml_models import load_model, train_model, predict_score
from .explainability import get_shap_explanation
from .database import SessionLocal, engine, init_db, DecisionLog
from .models import ApplicantData, CreditScoreResult, DecisionOverride

# Initialize database
init_db()

app = FastAPI(title="CreditSahay API")

def convert_numpy_types(obj):
    if isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    if hasattr(obj, 'item'):
        return obj.item()
    return obj

origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

try:
    ml_model, preprocessor = load_model()
    print("Pre-trained pipeline (model + preprocessor) loaded successfully.")
except FileNotFoundError:
    print("No pre-trained pipeline found. Training a new one...")
    raw_df = get_sample_data()
    preprocessed_df = preprocess_data(raw_df.copy())
    featured_df = engineer_features(preprocessed_df.copy())
    X = featured_df.drop("default", axis=1)
    y = featured_df["default"]
    
    # Fit and get the preprocessor and the processed data
    processed_X, preprocessor = encode_and_scale(X)
    
    ml_model, _ = train_model(processed_X, y, preprocessor)
    print("New pipeline trained and loaded.")

# Prepare a background dataset for SHAP, using the loaded preprocessor
raw_df_for_shap = get_sample_data()
preprocessed_df_for_shap = preprocess_data(raw_df_for_shap.copy())
featured_df_for_shap = engineer_features(preprocessed_df_for_shap.copy())
X_for_shap = featured_df_for_shap.drop("default", axis=1)
background_data, _ = encode_and_scale(X_for_shap, preprocessor)


@app.get("/", tags=["Root"])
async def read_root():
    return {"message": "Welcome to CreditSahay API!"}

@app.post("/score", response_model=CreditScoreResult, status_code=status.HTTP_200_OK, tags=["Scoring"])
async def get_credit_score(applicant_data: ApplicantData, db: Session = Depends(get_db)):
    try:
        applicant_df = pd.DataFrame([applicant_data.dict()])

        processed_applicant_df = preprocess_data(applicant_df.copy())
        featured_applicant_df = engineer_features(processed_applicant_df.copy())

        # Use the loaded preprocessor to transform the new data
        processed_applicant_for_prediction, _ = encode_and_scale(featured_applicant_df, preprocessor=preprocessor)

        default_probability = predict_score(ml_model, processed_applicant_for_prediction)[0]
        credit_score = (1 - default_probability) * 1000

        decision = "Approved" if default_probability < 0.5 else "Rejected"

        explanation_raw = get_shap_explanation(ml_model, background_data, processed_applicant_for_prediction)
        explanation = convert_numpy_types(explanation_raw)

        log_entry = DecisionLog(
            applicant_id=str(hash(frozenset(applicant_data.dict().items()))),
            model_version="v1.0",
            input_features=json.dumps(applicant_data.dict()),
            credit_score=credit_score,
            default_probability=default_probability,
            explanation=json.dumps(explanation),
            decision=decision,
        )
        db.add(log_entry)
        db.commit()
        db.refresh(log_entry)

        return CreditScoreResult(
            applicant_id=log_entry.applicant_id,
            credit_score=credit_score,
            default_probability=default_probability,
            explanation=explanation,
            decision=decision,
        )
    except Exception as e:
        print(f"Error during scoring: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ... (keep your other two endpoints, override_decision and get_decision_logs, as they are) ...
@app.post("/override_decision", status_code=status.HTTP_200_OK, tags=["Audit"])
async def override_decision(override_data: DecisionOverride, db: Session = Depends(get_db)):
    log_entry = db.query(DecisionLog).filter(DecisionLog.applicant_id == override_data.applicant_id).first()
    if not log_entry:
        raise HTTPException(status_code=404, detail="Decision log not found.")

    log_entry.human_override = override_data.new_decision
    log_entry.override_reason = override_data.override_reason
    db.commit()
    db.refresh(log_entry)

    return {"message": "Decision overridden successfully.", "log_id": log_entry.id}

@app.get("/decision_logs", tags=["Audit"])
async def get_decision_logs(db: Session = Depends(get_db)):
    logs = db.query(DecisionLog).all()
    return logs