"""Ingest blueprint: receives a new transaction, scores it with the ML
ensemble, persists it to ScyllaDB (raw event) and MySQL (audit row), and
indexes it into ElasticSearch for search.
"""
from flask import Blueprint, jsonify, request

from ml.inference import score_transaction
from search.es_indexer import index_transaction
from storage.mysql_models import record_audit
from storage.scylla_client import store_raw_event

ingest_bp = Blueprint("ingest", __name__)


@ingest_bp.route("/transactions", methods=["POST"])
def create_transaction():
    transaction = request.get_json(force=True)
    required = {"transaction_id", "user_id", "amount", "timestamp"}
    missing = required - transaction.keys()
    if missing:
        return jsonify({"error": f"Missing fields: {sorted(missing)}"}), 400

    result = score_transaction(transaction)
    status = "flagged" if result["is_flagged"] else "clean"

    store_raw_event(transaction, result["ensemble_score"])
    record_audit(transaction, result["ensemble_score"], status)
    index_transaction(transaction, result["ensemble_score"], status)

    return jsonify({
        "transaction_id": transaction["transaction_id"],
        "status": status,
        "fraud_score": result["ensemble_score"],
        "model_breakdown": result["breakdown"],
    }), 201
