"""
utils.py
--------
Shared utility helpers for the AI Recommendation System.

Provides:
    - Response formatting (success / error JSON envelopes)
    - Input validation
    - Rating star generation
    - General-purpose helper functions
"""

from typing import Any, Dict, List, Optional, Tuple
import math


# ---------------------------------------------------------------------------
# JSON Response Helpers
# ---------------------------------------------------------------------------

def success_response(
    data: Any,
    message: str = "Success",
    status_code: int = 200,
) -> Tuple[Dict[str, Any], int]:
    """
    Build a standardised success JSON response envelope.

    Args:
        data        (Any):  Payload to include under 'data'.
        message     (str):  Human-readable status message.
        status_code (int):  HTTP status code (default 200).

    Returns:
        Tuple of (response_dict, status_code).
    """
    return {
        "status": "success",
        "message": message,
        "data": data,
    }, status_code


def error_response(
    message: str,
    status_code: int = 400,
    details: Optional[str] = None,
) -> Tuple[Dict[str, Any], int]:
    """
    Build a standardised error JSON response envelope.

    Args:
        message     (str):  User-facing error description.
        status_code (int):  HTTP status code (default 400).
        details     (str):  Optional technical detail string.

    Returns:
        Tuple of (response_dict, status_code).
    """
    response: Dict[str, Any] = {
        "status": "error",
        "message": message,
    }
    if details:
        response["details"] = details
    return response, status_code


# ---------------------------------------------------------------------------
# Input Validation
# ---------------------------------------------------------------------------

def validate_query(query: Optional[str]) -> Tuple[bool, str]:
    """
    Validate a user-supplied interest query string.

    Rules:
        - Must not be None or blank.
        - Must have at least 2 characters after stripping.
        - Must not exceed 500 characters.

    Args:
        query (str | None): Raw query value from the request.

    Returns:
        Tuple of (is_valid: bool, error_message: str).
        error_message is empty string when is_valid is True.
    """
    if query is None:
        return False, "Query parameter 'interests' is required."

    query = query.strip()

    if len(query) == 0:
        return False, "Please enter at least one interest or topic."

    if len(query) < 2:
        return False, "Query is too short. Please enter a meaningful topic."

    if len(query) > 500:
        return False, "Query is too long. Please limit to 500 characters."

    return True, ""


def validate_top_n(value: Any) -> Tuple[int, str]:
    """
    Parse and validate the top_n recommendation count parameter.

    Args:
        value: Raw value (typically from request args, may be string).

    Returns:
        Tuple of (validated_top_n: int, error_message: str).
        error_message is empty when value is valid.
    """
    try:
        n = int(value)
    except (TypeError, ValueError):
        return 5, ""   # silently default to 5

    if n < 1:
        return 1, ""
    if n > 20:
        return 20, ""

    return n, ""


# ---------------------------------------------------------------------------
# Display Helpers
# ---------------------------------------------------------------------------

def rating_to_stars(rating: float) -> str:
    """
    Convert a numeric rating (0–5) to a Unicode star string.

    Args:
        rating (float): Course rating value.

    Returns:
        str: Star string like "★★★★½" or "★★★☆☆".
    """
    rating = max(0.0, min(5.0, float(rating)))
    full_stars: int = math.floor(rating)
    has_half: bool = (rating - full_stars) >= 0.5
    empty_stars: int = 5 - full_stars - (1 if has_half else 0)

    return "★" * full_stars + ("½" if has_half else "") + "☆" * empty_stars


def format_similarity_bar(score: float) -> Dict[str, Any]:
    """
    Generate data for an animated similarity progress bar.

    Args:
        score (float): Similarity percentage (0–100).

    Returns:
        Dict with 'width', 'color_class', and 'label' keys.
    """
    score = max(0.0, min(100.0, float(score)))

    if score >= 70:
        color_class = "bar-excellent"
    elif score >= 45:
        color_class = "bar-strong"
    elif score >= 25:
        color_class = "bar-good"
    else:
        color_class = "bar-partial"

    return {
        "width": round(score, 1),
        "color_class": color_class,
        "label": f"{score:.1f}%",
    }


def truncate_text(text: str, max_length: int = 120) -> str:
    """
    Truncate a text string to a maximum length, appending ellipsis if needed.

    Args:
        text       (str): Input text.
        max_length (int): Maximum character count (default 120).

    Returns:
        str: Truncated text with '…' suffix if truncation occurred.
    """
    text = text.strip()
    if len(text) <= max_length:
        return text
    # Truncate at the last space before max_length
    truncated = text[:max_length].rsplit(" ", 1)[0]
    return truncated.rstrip(".,;:") + " …"


def get_category_icon(category: str) -> str:
    """
    Map a course category to a representative emoji icon.

    Args:
        category (str): Course category string.

    Returns:
        str: Emoji icon representing the category.
    """
    icons: Dict[str, str] = {
        "programming":          "💻",
        "artificial intelligence": "🤖",
        "machine learning":     "🧠",
        "deep learning":        "🔬",
        "data science":         "📊",
        "cyber security":       "🔒",
        "web development":      "🌐",
        "cloud computing":      "☁️",
        "devops":               "⚙️",
        "ui ux":                "🎨",
        "blockchain":           "⛓️",
        "android development":  "📱",
        "software engineering": "🏗️",
        "database":             "🗄️",
        "operating systems":    "🖥️",
        "networking":           "📡",
    }
    return icons.get(category.lower().strip(), "📚")


def enrich_recommendations(
    recommendations: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Enrich each recommendation dict with display-ready derived fields.

    Adds:
        - 'stars'         : Unicode star string
        - 'bar'           : Similarity progress bar data
        - 'short_desc'    : Truncated description
        - 'category_icon' : Emoji for the category

    Args:
        recommendations (list): List of recommendation dicts from recommender.

    Returns:
        List of enriched recommendation dicts.
    """
    enriched: List[Dict[str, Any]] = []
    for rec in recommendations:
        rec = rec.copy()
        rec["stars"] = rating_to_stars(rec.get("rating", 0))
        rec["bar"] = format_similarity_bar(rec.get("similarity_score", 0))
        rec["short_desc"] = truncate_text(rec.get("description", ""), 130)
        rec["category_icon"] = get_category_icon(rec.get("category", ""))
        enriched.append(rec)
    return enriched
