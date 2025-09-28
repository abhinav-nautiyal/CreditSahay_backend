from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./test.db")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class DecisionLog(Base):
    __tablename__ = "decision_logs"

    id = Column(Integer, primary_key=True, index=True)
    applicant_id = Column(String, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    model_version = Column(String)
    input_features = Column(Text) # Store as JSON string
    credit_score = Column(Float)
    default_probability = Column(Float)
    explanation = Column(Text) # Store as JSON string
    decision = Column(String)
    human_override = Column(String, nullable=True)
    override_reason = Column(Text, nullable=True)

def init_db():
    Base.metadata.create_all(bind=engine)


if __name__ == "__main__":
    init_db()
    print("Database initialized with DecisionLog table.")

