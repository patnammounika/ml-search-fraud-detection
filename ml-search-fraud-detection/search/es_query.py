"""Full-text and filtered search queries against the transactions index."""
from search.es_indexer import INDEX_NAME, _client


def search_transactions(query_text: str | None = None, min_amount: float | None = None,
                         status: str | None = None, size: int = 25) -> list[dict]:
    must = []
    filters = []

    if query_text:
        must.append({"multi_match": {"query": query_text, "fields": ["merchant", "notes"]}})
    if min_amount is not None:
        filters.append({"range": {"amount": {"gte": min_amount}}})
    if status:
        filters.append({"term": {"status": status}})

    body = {
        "query": {
            "bool": {
                "must": must or [{"match_all": {}}],
                "filter": filters,
            }
        },
        "sort": [{"timestamp": {"order": "desc"}}],
        "size": size,
    }

    response = _client.search(index=INDEX_NAME, body=body)
    return [hit["_source"] for hit in response["hits"]["hits"]]
