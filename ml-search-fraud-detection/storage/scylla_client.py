"""ScyllaDB (Cassandra-compatible) client for high-throughput, low-latency
storage of raw transaction events — the write-heavy "firehose" path that
shouldn't touch MySQL directly.
"""
import os
import uuid
from datetime import datetime

from cassandra.cluster import Cluster

SCYLLA_HOSTS = os.getenv("SCYLLA_HOSTS", "localhost").split(",")
KEYSPACE = "fraud_detection"

_cluster = Cluster(SCYLLA_HOSTS)
_session = None


def get_session():
    global _session
    if _session is None:
        _session = _cluster.connect()
        _session.execute(f"""
            CREATE KEYSPACE IF NOT EXISTS {KEYSPACE}
            WITH replication = {{'class': 'SimpleStrategy', 'replication_factor': 1}}
        """)
        _session.set_keyspace(KEYSPACE)
        _session.execute("""
            CREATE TABLE IF NOT EXISTS raw_events (
                event_id UUID PRIMARY KEY,
                transaction_id text,
                user_id text,
                amount double,
                merchant text,
                fraud_score double,
                created_at timestamp
            )
        """)
    return _session


def store_raw_event(transaction: dict, fraud_score: float) -> str:
    session = get_session()
    event_id = uuid.uuid4()
    session.execute(
        """
        INSERT INTO raw_events (event_id, transaction_id, user_id, amount, merchant, fraud_score, created_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (
            event_id,
            transaction["transaction_id"],
            transaction["user_id"],
            float(transaction["amount"]),
            transaction.get("merchant", ""),
            fraud_score,
            datetime.utcnow(),
        ),
    )
    return str(event_id)
