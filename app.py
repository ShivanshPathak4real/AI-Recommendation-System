"""
app.py
------
Flask application entry-point for the AI Recommendation System.

Routes:
    GET  /            → Renders the landing page (index.html)
    POST /recommend   → Returns JSON recommendation results
    GET  /health      → Health-check endpoint for deployment platforms
"""

import logging
from flask import Flask, render_template, request, jsonify

from recommender import get_recommender
from utils import (
    success_response,
    error_response,
    validate_query,
    validate_top_n,
    enrich_recommendations,
)

# ---------------------------------------------------------------------------
# Application Factory
# ---------------------------------------------------------------------------

app: Flask = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False   # Preserve dict key order in JSON output

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Eagerly build the recommender on startup (avoids cold-start latency
# on the very first request).
# ---------------------------------------------------------------------------

logger.info("Initialising recommendation engine …")
try:
    _recommender = get_recommender()
    logger.info("Recommendation engine ready.")
except Exception as exc:
    logger.error("Failed to initialise recommender: %s", exc)
    _recommender = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    """
    Render the main landing page.

    Returns:
        Rendered HTML template for the application homepage.
    """
    return render_template("index.html")


@app.route("/recommend", methods=["POST"])
def recommend():
    """
    Accept user interest input and return course recommendations.

    Expects a JSON body:
        {
            "interests": "Python Machine Learning AI",
            "top_n": 5          // optional, default 5
        }

    Returns:
        JSON response with:
            {
                "status":  "success",
                "message": "...",
                "data": {
                    "query":           "...",
                    "recommendations": [...],
                    "total":           5
                }
            }
    """
    # ---- Parse request body ----
    body = request.get_json(silent=True)
    if body is None:
        err, code = error_response("Invalid JSON body. Please send Content-Type: application/json.")
        return jsonify(err), code

    raw_query: str = body.get("interests", "")
    top_n_raw: int = body.get("top_n", 5)

    # ---- Validate inputs ----
    is_valid, validation_msg = validate_query(raw_query)
    if not is_valid:
        err, code = error_response(validation_msg)
        return jsonify(err), code

    top_n, _ = validate_top_n(top_n_raw)

    # ---- Ensure engine is available ----
    recommender = get_recommender()
    if recommender is None:
        err, code = error_response(
            "Recommendation engine is unavailable.",
            status_code=503,
            details="The model could not be loaded. Please try again later.",
        )
        return jsonify(err), code

    # ---- Generate recommendations ----
    try:
        raw_results = recommender.recommend(query=raw_query.strip(), top_n=top_n)
    except ValueError as exc:
        err, code = error_response(str(exc), status_code=422)
        return jsonify(err), code
    except Exception as exc:
        logger.error("Unexpected error during recommendation: %s", exc, exc_info=True)
        err, code = error_response(
            "An unexpected error occurred. Please try again.",
            status_code=500,
            details=str(exc),
        )
        return jsonify(err), code

    if not raw_results:
        err, code = error_response(
            "No matching courses found for your interests. "
            "Try using different or broader keywords.",
            status_code=404,
        )
        return jsonify(err), code

    # ---- Enrich results for the UI ----
    enriched = enrich_recommendations(raw_results)

    payload = {
        "query":           raw_query.strip(),
        "recommendations": enriched,
        "total":           len(enriched),
    }

    succ, code = success_response(payload, "Recommendations generated successfully.")
    return jsonify(succ), code


@app.route("/health", methods=["GET"])
def health():
    """
    Health-check endpoint for deployment platforms (Render, Railway, etc.).

    Returns:
        JSON with service status and model readiness flag.
    """
    engine_ready = _recommender is not None and _recommender.vectorizer is not None
    status = "healthy" if engine_ready else "degraded"
    return jsonify({
        "status":       status,
        "service":      "AI Recommendation System",
        "model_ready":  engine_ready,
    }), 200 if engine_ready else 503


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
