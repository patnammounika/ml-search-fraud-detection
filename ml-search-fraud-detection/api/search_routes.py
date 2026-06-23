"""Search blueprint: full-text + filtered search over indexed transactions."""
from flask import Blueprint, jsonify, request

from search.es_query import search_transactions

search_bp = Blueprint("search", __name__)


@search_bp.route("/search", methods=["GET"])
def search():
    query_text = request.args.get("q")
    min_amount = request.args.get("min_amount", type=float)
    status = request.args.get("status")

    results = search_transactions(query_text=query_text, min_amount=min_amount, status=status)
    return jsonify({"count": len(results), "results": results})
