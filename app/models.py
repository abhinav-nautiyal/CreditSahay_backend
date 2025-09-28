from pydantic import BaseModel
from typing import Optional

class ApplicantData(BaseModel):
    age: int
    gender: str
    income: float
    education: str
    occupation: str
    marital_status: str
    landholding: str
    loan_history: str
    credit_utilization: float
    utility_payments: float
    telecom_usage: float
    # default: Optional[int] = None # This will be the target variable, not an input for scoring

class CreditScoreResult(BaseModel):
    applicant_id: str
    credit_score: float
    default_probability: float
    explanation: dict
    decision: str

class DecisionOverride(BaseModel):
    applicant_id: str
    override_reason: str
    new_decision: str

