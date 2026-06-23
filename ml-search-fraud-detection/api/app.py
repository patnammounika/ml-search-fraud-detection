"""Flask application factory for the ML Search & Fraud Detection service."""
from flask import Flask, jsonify

from api.ingest_routes import ingest_bp
from api.search_routes import search_bp


def create_app() -> Flask:
    app = Flask(__name__)

    app.register_blueprint(ingest_bp)
    app.register_blueprint(search_bp)

    @app.route("/health")
    def health():
        return jsonify({"status": "ok"})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
