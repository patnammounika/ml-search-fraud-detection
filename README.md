# ML-Powered Search & Fraud Detection Microservice

A real-time transaction search and fraud-risk scoring microservice. A
**Flask** API serves low-latency fraud predictions backed by **TensorFlow**
and **PyTorch/Scikit-learn** models, while **ElasticSearch** powers
full-text/fuzzy transaction search and **ScyllaDB** stores high-volume raw
event data. **MySQL** holds relational data for reporting. Everything is
containerized with **Docker** and deployed to **Kubernetes**.

## Why this exists

Fraud detection systems need two things that pull in different directions:
fast, flexible **search** over noisy transaction/event data, and
low-latency **ML scoring** at write time. This project keeps those
concerns separate but wired together: a write-path service that scores
and stores, and a read-path search API that's fast even at high volume.

## Architecture

```
                        ┌─────────────────────┐
   Incoming txn ───────▶│   Flask Ingest API   │
                        └──────────┬───────────┘
                                   │
                 ┌─────────────────┼──────────────────┐
                 ▼                 ▼                  ▼
          Feature Engine    ML Inference         ScyllaDB
          (features.py)    (TF / PyTorch /       (raw high-volume
                             sklearn ensemble)     event storage)
                 │                 │
                 └────────┬────────┘
                          ▼
                  Fraud risk score
                          │
              ┌───────────┼────────────┐
              ▼                        ▼
        MySQL (relational         ElasticSearch
        reporting / audit)        (indexed for search)
                                          │
                                          ▼
                                 Flask Search API
                                 (full-text + filters)
```

## Tech Stack

| Concern | Technology |
|---|---|
| API framework | Flask (Blueprints), Django-style app factory pattern |
| ML models | TensorFlow (deep model), PyTorch (alt. classifier), Scikit-learn (baseline + preprocessing) |
| Feature engineering | Pandas, NumPy |
| Search | ElasticSearch (full-text + filtered queries) |
| High-volume storage | ScyllaDB (CQL) |
| Relational storage | MySQL |
| Containerization | Docker |
| Orchestration | Kubernetes (Deployment, Service, HPA) |

## Project Structure

```
ml-search-fraud-detection/
├── api/
│   ├── app.py                 # Flask app factory + blueprint registration
│   ├── ingest_routes.py        # POST /transactions -> score + store
│   └── search_routes.py        # GET /search -> ElasticSearch query
├── ml/
│   ├── features.py             # feature engineering / preprocessing
│   ├── train.py                 # trains sklearn + TF + PyTorch models
│   └── inference.py             # loads trained models, returns ensemble risk score
├── search/
│   ├── es_indexer.py            # indexes transactions into ElasticSearch
│   └── es_query.py              # full-text + filtered search queries
├── storage/
│   ├── scylla_client.py         # ScyllaDB (Cassandra-driver) connector
│   └── mysql_models.py          # SQLAlchemy models for relational reporting
├── tests/
│   └── test_api.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── k8s/
    ├── deployment.yaml
    ├── service.yaml
    └── hpa.yaml
```

## Running locally

```bash
docker-compose up --build
# API: http://localhost:5000
```

### Train models

```bash
python -m ml.train --data data/transactions_sample.csv
```

### Key endpoints

- `POST /transactions` — score and persist a new transaction
  (ScyllaDB for raw event, MySQL for audit row, ElasticSearch for search index)
- `GET /search?q=...&min_amount=...&status=flagged` — full-text + filtered search
- `GET /health` — liveness probe

## Kubernetes deployment

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/hpa.yaml
```

The HPA scales the API deployment between 2 and 10 pods based on CPU
utilization, suited to bursty transaction-volume spikes.

## Results (sample / illustrative)

- Ensemble model (TensorFlow + PyTorch + sklearn) lifted fraud-detection
  recall while keeping false-positive rate low enough for manual review
  capacity, in offline evaluation on a synthetic labeled dataset.
- ElasticSearch search queries returned in well under a second across a
  simulated multi-million-row index.
