"""
preprocess.py
-------------
Text preprocessing utilities for the AI Recommendation System.

Handles text cleaning, normalization, and stopword removal
before feeding data into the TF-IDF vectorizer.
"""

import re
import string
from typing import List


# Lightweight stopword list — avoids NLTK download dependency
STOPWORDS: set = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "need", "dare",
    "it", "its", "this", "that", "these", "those", "i", "you", "he", "she",
    "we", "they", "me", "him", "her", "us", "them", "my", "your", "his",
    "their", "our", "what", "which", "who", "whom", "when", "where", "why",
    "how", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "not", "only", "same", "so", "than", "too", "very",
    "just", "about", "into", "through", "during", "before", "after", "above",
    "below", "between", "out", "off", "over", "under", "again", "further",
    "then", "once", "also", "as", "if", "while", "although", "because",
    "since", "until", "unless", "whether", "though",
}


def clean_text(text: str) -> str:
    """
    Clean and normalize a raw text string.

    Steps applied:
        1. Lowercase conversion
        2. Remove punctuation
        3. Remove extra whitespace
        4. Strip leading/trailing whitespace

    Args:
        text (str): Raw input text.

    Returns:
        str: Cleaned and normalized text.
    """
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove punctuation characters (keep spaces and alphanumeric)
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def remove_stopwords(text: str) -> str:
    """
    Remove common English stopwords from cleaned text.

    Args:
        text (str): Pre-cleaned text string.

    Returns:
        str: Text with stopwords removed.
    """
    tokens: List[str] = text.split()
    filtered: List[str] = [token for token in tokens if token not in STOPWORDS]
    return " ".join(filtered)


def preprocess(text: str) -> str:
    """
    Full preprocessing pipeline: clean text then remove stopwords.

    Args:
        text (str): Raw text input (user query or course field).

    Returns:
        str: Fully preprocessed text ready for TF-IDF vectorization.
    """
    cleaned: str = clean_text(text)
    filtered: str = remove_stopwords(cleaned)
    return filtered


def build_course_document(row) -> str:
    """
    Combine multiple course fields into a single weighted text document.

    Title and skills are repeated to boost their weight in TF-IDF,
    since they are the most semantically relevant fields.

    Args:
        row: A pandas Series representing a single course row.

    Returns:
        str: A combined text document for the course.
    """
    title: str = str(row.get("title", ""))
    description: str = str(row.get("description", ""))
    category: str = str(row.get("category", ""))
    skills: str = str(row.get("skills", ""))
    difficulty: str = str(row.get("difficulty", ""))

    # Repeat title and skills to increase their TF-IDF weight
    document: str = (
        f"{title} {title} "           # title weighted ×2
        f"{skills} {skills} "         # skills weighted ×2
        f"{category} "
        f"{description} "
        f"{difficulty}"
    )

    return preprocess(document)


def preprocess_user_query(query: str) -> str:
    """
    Preprocess a user-supplied interest query.

    Args:
        query (str): Raw user input (comma-separated or free-text interests).

    Returns:
        str: Preprocessed query string ready for similarity computation.
    """
    # Replace commas with spaces so comma-separated terms are tokenised
    query = query.replace(",", " ")
    return preprocess(query)
