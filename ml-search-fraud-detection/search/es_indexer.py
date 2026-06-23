"""Index transactions into ElasticSearch for fast full-text and filtered
search over transaction history (merchant name, status, free-text notes).
"""
import os

from elasticsearch import Elasticsearch

ES_HOST = os.getenv("ES_HOST", "http://localhost:9200")
INDEX_NAME = "transactions"

_client = Elasticsearch(ES_HOST)

INDEX_MAPPING = {
    "mappings": {
        "properties": {
            "transaction_id": {"type": "keyword"},
            "user_id": {"type": "keyword"},
            "merchant": {"type": "text"},
            "amount": {"type": "float"},
            "status": {"type": "keyword"},
            "fraud_score": {"type": "float"},
            "notes": {"type": "text"},
            "timestamp": {"type": "date"},
        }
    }
}


def ensure_index():
    if not _client.indices.exists(index=INDEX_NAME):
        _client.indices.create(index=INDEX_NAME, body=INDEX_MAPPING)


def index_transaction(transaction: dict, fraud_score: float, status: str):
    ensure_index()
    doc = {
        "transaction_id": transaction["transaction_id"],
        "user_id": transaction["user_id"],
        "merchant": transaction.get("merchant", ""),
        "amount": transaction["amount"],
        "status": status,
        "fraud_score": fraud_score,
        "notes": transaction.get("notes", ""),
        "timestamp": transaction["timestamp"],
    }
    _client.index(index=INDEX_NAME, id=transaction["transaction_id"], document=doc)
