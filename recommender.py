"""
recommender.py
--------------
Core recommendation engine for the AI Recommendation System.

Implements Content-Based Filtering using:
    - TF-IDF Vectorization  (sklearn.feature_extraction.text.TfidfVectorizer)
    - Cosine Similarity     (sklearn.metrics.pairwise.cosine_similarity)

Model artefacts (vectorizer + TF-IDF matrix) are serialised to disk so the
heavy vectorisation step runs only once — subsequent requests load from cache.
"""

import os
import pickle
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix

from preprocess import build_course_document, preprocess_user_query

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_PATH: Path = Path("data/courses.csv")
MODELS_DIR: Path = Path("models")
VECTORIZER_PATH: Path = MODELS_DIR / "vectorizer.pkl"
TFIDF_MATRIX_PATH: Path = MODELS_DIR / "tfidf_matrix.pkl"

DEFAULT_TOP_N: int = 5

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset Loader
# ---------------------------------------------------------------------------

def load_courses(path: Path = DATA_PATH) -> pd.DataFrame:
    """
    Load and validate the courses CSV dataset.

    Args:
        path (Path): File-system path to courses.csv.

    Returns:
        pd.DataFrame: Validated course DataFrame.

    Raises:
        FileNotFoundError: If the CSV file cannot be found.
        ValueError: If required columns are missing.
    """
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at '{path}'.")

    df: pd.DataFrame = pd.read_csv(path)

    required_columns = ["id", "title", "description", "category",
                        "difficulty", "duration", "instructor", "rating", "skills"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    # Sanitise string fields — fill NaN with empty string
    string_cols = ["title", "description", "category",
                   "difficulty", "instructor", "skills"]
    df[string_cols] = df[string_cols].fillna("")

    # Sanitise numeric fields
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0.0)

    logger.info("Loaded %d courses from '%s'.", len(df), path)
    return df


# ---------------------------------------------------------------------------
# Model Persistence
# ---------------------------------------------------------------------------

def _ensure_models_dir() -> None:
    """Create the models/ directory if it does not already exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def save_model(vectorizer: TfidfVectorizer, tfidf_matrix: csr_matrix) -> None:
    """
    Persist the fitted vectorizer and TF-IDF matrix to disk.

    Args:
        vectorizer (TfidfVectorizer): Fitted TF-IDF vectorizer.
        tfidf_matrix (csr_matrix): Sparse TF-IDF document matrix.
    """
    _ensure_models_dir()
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(TFIDF_MATRIX_PATH, "wb") as f:
        pickle.dump(tfidf_matrix, f)
    logger.info("Model artefacts saved to '%s'.", MODELS_DIR)


def load_model() -> Optional[Tuple[TfidfVectorizer, csr_matrix]]:
    """
    Load pre-trained vectorizer and TF-IDF matrix from disk.

    Returns:
        Tuple of (vectorizer, tfidf_matrix) if artefacts exist, else None.
    """
    if VECTORIZER_PATH.exists() and TFIDF_MATRIX_PATH.exists():
        with open(VECTORIZER_PATH, "rb") as f:
            vectorizer: TfidfVectorizer = pickle.load(f)
        with open(TFIDF_MATRIX_PATH, "rb") as f:
            tfidf_matrix: csr_matrix = pickle.load(f)
        logger.info("Model artefacts loaded from cache.")
        return vectorizer, tfidf_matrix
    return None


# ---------------------------------------------------------------------------
# Recommender Class
# ---------------------------------------------------------------------------

class CourseRecommender:
    """
    Content-Based Course Recommendation Engine.

    Attributes:
        df (pd.DataFrame): Course dataset.
        vectorizer (TfidfVectorizer): Fitted TF-IDF vectorizer.
        tfidf_matrix (csr_matrix): Sparse document-term matrix.
    """

    def __init__(self) -> None:
        self.df: pd.DataFrame = pd.DataFrame()
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[csr_matrix] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self) -> None:
        """
        Load the dataset and build (or restore) the TF-IDF model.

        Attempts to load cached artefacts first; rebuilds if absent.
        """
        self.df = load_courses()

        cached = load_model()
        if cached is not None:
            self.vectorizer, self.tfidf_matrix = cached
        else:
            logger.info("No cached model found — training from scratch.")
            self._fit()

    def recommend(
        self,
        query: str,
        top_n: int = DEFAULT_TOP_N,
    ) -> List[Dict[str, Any]]:
        """
        Return the top-N courses most similar to the user's query.

        Args:
            query (str): Free-text user interests (e.g. "Python Machine Learning").
            top_n  (int): Number of recommendations to return (default 5).

        Returns:
            List of dicts, each containing course metadata plus a
            'similarity_score' key (float 0-100).

        Raises:
            RuntimeError: If the model has not been built yet.
            ValueError:   If the query is blank after preprocessing.
        """
        if self.vectorizer is None or self.tfidf_matrix is None:
            raise RuntimeError("Recommender not built. Call build() first.")

        processed_query: str = preprocess_user_query(query)
        if not processed_query.strip():
            raise ValueError(
                "Query is empty after preprocessing. "
                "Please enter more descriptive interests."
            )

        # Vectorise query and compute cosine similarity against corpus
        query_vector = self.vectorizer.transform([processed_query])
        similarity_scores: np.ndarray = cosine_similarity(
            query_vector, self.tfidf_matrix
        ).flatten()

        # Rank by descending similarity
        ranked_indices: np.ndarray = np.argsort(similarity_scores)[::-1]

        results: List[Dict[str, Any]] = []
        seen_titles: set = set()

        for idx in ranked_indices:
            if len(results) >= top_n:
                break

            score: float = float(similarity_scores[idx])
            if score <= 0.0:
                break  # No meaningful similarity beyond this point

            row = self.df.iloc[idx]
            title: str = str(row["title"])

            # Deduplicate by title (edge case for near-duplicate rows)
            if title in seen_titles:
                continue
            seen_titles.add(title)

            results.append(self._format_result(row, score, len(results) + 1))

        logger.info(
            "Query '%s' → %d recommendations (top score %.2f).",
            query[:50],
            len(results),
            results[0]["similarity_score"] if results else 0,
        )
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fit(self) -> None:
        """
        Build TF-IDF document corpus and fit the vectorizer.

        Uses n-gram range (1,2) to capture bigrams like
        "machine learning" or "deep learning".
        """
        logger.info("Building corpus documents …")
        corpus: List[str] = [
            build_course_document(row) for _, row in self.df.iterrows()
        ]

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),       # unigrams + bigrams
            min_df=1,                 # keep terms that appear at least once
            max_df=0.95,              # ignore terms in >95% of docs (too generic)
            sublinear_tf=True,        # apply log(1+tf) for smoother weighting
            strip_accents="unicode",
            analyzer="word",
        )

        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        logger.info(
            "TF-IDF matrix shape: %s  (docs × vocab).",
            self.tfidf_matrix.shape,
        )
        save_model(self.vectorizer, self.tfidf_matrix)

    @staticmethod
    def _format_result(
        row: pd.Series,
        score: float,
        rank: int,
    ) -> Dict[str, Any]:
        """
        Serialize a course row into a JSON-serialisable result dict.

        Args:
            row   (pd.Series): Course data row.
            score (float):     Raw cosine similarity score (0–1).
            rank  (int):       Recommendation rank (1-indexed).

        Returns:
            Dict with all course fields plus display-ready metadata.
        """
        # Map score to a 0-100 percentage for the UI
        similarity_pct: float = round(score * 100, 1)

        # Derive match label from score
        if score >= 0.60:
            match_label = "Excellent Match"
        elif score >= 0.35:
            match_label = "Strong Match"
        elif score >= 0.18:
            match_label = "Good Match"
        else:
            match_label = "Partial Match"

        # Parse comma/space separated skills into a clean list
        raw_skills: str = str(row.get("skills", ""))
        skills_list: List[str] = [
            s.strip() for s in raw_skills.replace(",", " ").split() if s.strip()
        ][:8]  # cap at 8 tags for display

        # Difficulty → CSS badge colour class
        difficulty_map: Dict[str, str] = {
            "beginner":     "badge-beginner",
            "intermediate": "badge-intermediate",
            "advanced":     "badge-advanced",
        }
        difficulty: str = str(row.get("difficulty", "")).strip()
        badge_class: str = difficulty_map.get(difficulty.lower(), "badge-beginner")

        return {
            "rank":             rank,
            "id":               int(row.get("id", 0)),
            "title":            str(row.get("title", "")),
            "description":      str(row.get("description", "")),
            "category":         str(row.get("category", "")),
            "difficulty":       difficulty,
            "badge_class":      badge_class,
            "duration":         str(row.get("duration", "")),
            "instructor":       str(row.get("instructor", "")),
            "rating":           float(row.get("rating", 0.0)),
            "skills":           skills_list,
            "similarity_score": similarity_pct,
            "match_label":      match_label,
        }


# ---------------------------------------------------------------------------
# Module-level singleton — shared across Flask requests
# ---------------------------------------------------------------------------

_recommender_instance: Optional[CourseRecommender] = None


def get_recommender() -> CourseRecommender:
    """
    Return the application-level singleton CourseRecommender.

    Builds the model on first call; subsequent calls return the cached
    instance, avoiding redundant disk I/O and vectorisation.

    Returns:
        CourseRecommender: Ready-to-use recommendation engine.
    """
    global _recommender_instance
    if _recommender_instance is None:
        _recommender_instance = CourseRecommender()
        _recommender_instance.build()
    return _recommender_instance
