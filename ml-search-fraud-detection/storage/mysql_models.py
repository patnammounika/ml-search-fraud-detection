"""SQLAlchemy models for relational reporting/audit data, backed by MySQL.

This is the "system of record" path used for dashboards and audits, kept
separate from the high-volume ScyllaDB raw-event firehose.
"""
import os

from sqlalchemy import Column, DateTime, Float, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv(
    "MYSQL_URL", "mysql+pymysql://fraud_user:fraud_pass@localhost:3306/fraud_detection"
)

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class TransactionAudit(Base):
    __tablename__ = "transaction_audit"

    transaction_id = Column(String(64), primary_key=True)
    user_id = Column(String(64), index=True, nullable=False)
    merchant = Column(String(255))
    amount = Column(Float, nullable=False)
    fraud_score = Column(Float, nullable=False)
    status = Column(String(32), nullable=False)  # "clean" | "flagged"
    created_at = Column(DateTime, nullable=False)


def init_db():
    Base.metadata.create_all(bind=engine)


def record_audit(transaction: dict, fraud_score: float, status: str):
    from datetime import datetime

    session = SessionLocal()
    try:
        audit = TransactionAudit(
            transaction_id=transaction["transaction_id"],
            user_id=transaction["user_id"],
            merchant=transaction.get("merchant", ""),
            amount=float(transaction["amount"]),
            fraud_score=fraud_score,
            status=status,
            created_at=datetime.utcnow(),
        )
        session.merge(audit)
        session.commit()
    finally:
        session.close()
