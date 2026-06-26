# CourseAI — AI-Powered Course Recommendation System

> **DecodeLabs AI Internship · Project 3 — AI Recommendation Logic**  
> Built by [Shivansh Pathak](https://github.com/shivanshpathak) · B.Tech CS & Business Systems, MITS-DU Gwalior

---

## Overview

CourseAI is a production-ready **Content-Based Course Recommendation System** that uses **TF-IDF Vectorization** and **Cosine Similarity** to match user learning interests against a curated dataset of 200+ courses — entirely offline, with no external APIs.

Enter interests like `"Python Machine Learning Data Science"` and receive intelligently ranked recommendations with similarity scores, skill tags, difficulty badges, and animated match bars.

---

## Screenshots

> _Add screenshots to the `screenshots/` folder and update the paths below._

| Landing Page | Recommendation Results |
|:---:|:---:|
| ![Hero](screenshots/hero.png) | ![Results](screenshots/results.png) |

---

## Features

| Feature | Details |
|---|---|
| **AI Engine** | TF-IDF + Cosine Similarity (100% offline) |
| **Dataset** | 200 curated courses across 16 categories |
| **Similarity Score** | 0–100% match percentage per course |
| **Animated Progress Bars** | IntersectionObserver-driven bar animation |
| **Suggestion Chips** | One-click interest presets |
| **Top-N Control** | Slider to request 1–10 results |
| **Dark Glassmorphism UI** | Space Grotesk + Inter typography, gradient accents |
| **Difficulty Badges** | Beginner / Intermediate / Advanced colour-coded |
| **Skill Tags** | Per-course skill chips |
| **Model Caching** | Vectorizer + matrix persisted to `models/` (pickle) |
| **Keyboard Shortcut** | `Ctrl / ⌘ + Enter` to submit |
| **Responsive Design** | Mobile-first, works on all screen sizes |
| **Health Endpoint** | `GET /health` for deployment monitoring |

---

## Tech Stack

**Backend**
- Python 3.11
- Flask 3.0
- scikit-learn (TfidfVectorizer, cosine_similarity)
- Pandas, NumPy, SciPy

**Frontend**
- Vanilla HTML5 / CSS3 / JavaScript (ES2022)
- Space Grotesk + Inter (Google Fonts)
- Phosphor Icons

**Deployment**
- Render / Heroku via Gunicorn
- No database, no paid API, no GPU required

---

## Architecture

```
User Query
    │
    ▼
preprocess.py          ← clean text, remove stopwords
    │
    ▼
recommender.py         ← TF-IDF vectorize query
    │                     cosine_similarity(query, corpus)
    ▼
Top-N ranking          ← argsort descending scores
    │
    ▼
utils.py               ← enrich results (stars, bar, icon)
    │
    ▼
app.py  /recommend     ← JSON response → frontend
    │
    ▼
script.js              ← build cards, animate bars
```

---

## Project Structure

```
AI-Recommendation-System/
│
├── app.py                 Flask app & routes
├── recommender.py         Core TF-IDF recommendation engine
├── preprocess.py          Text cleaning & stopword removal
├── utils.py               Response helpers & display enrichment
│
├── requirements.txt
├── Procfile               Gunicorn entry-point (Render/Heroku)
├── runtime.txt            Python 3.11.9
├── .gitignore
├── README.md
│
├── data/
│   └── courses.csv        200 curated courses dataset
│
├── models/                Auto-generated on first run
│   ├── vectorizer.pkl
│   └── tfidf_matrix.pkl
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   └── images/
│
└── screenshots/
```

---

## Installation & Running Locally

**Prerequisites:** Python 3.9+

```bash
# 1. Clone the repository
git clone https://github.com/shivanshpathak/AI-Recommendation-System.git
cd AI-Recommendation-System

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
python app.py
```

Visit **http://localhost:5000** in your browser.

> The TF-IDF model is built automatically on first run and cached to `models/`.  
> Subsequent starts load from cache (fast).

---

## Usage

1. Open the app in your browser.
2. Type interests in the text box — e.g. `Python, Machine Learning, Deep Learning`.
3. Optionally click a suggestion chip to auto-fill.
4. Drag the slider to choose how many results (1–10).
5. Click **Get Recommendations** (or press `Ctrl + Enter`).
6. Browse animated recommendation cards with similarity scores.

---

## API Reference

### `POST /recommend`

**Request**
```json
{
  "interests": "Python Machine Learning",
  "top_n": 5
}
```

**Response**
```json
{
  "status": "success",
  "message": "Recommendations generated successfully.",
  "data": {
    "query": "Python Machine Learning",
    "total": 5,
    "recommendations": [
      {
        "rank": 1,
        "title": "Machine Learning with Python",
        "category": "Machine Learning",
        "difficulty": "Intermediate",
        "duration": "24 Hours",
        "instructor": "Jessica Park",
        "rating": 4.8,
        "skills": ["Machine Learning", "Python", "Scikit-learn"],
        "similarity_score": 87.4,
        "match_label": "Excellent Match",
        ...
      }
    ]
  }
}
```

### `GET /health`

Returns model readiness status for uptime monitoring.

---

## Deployment on Render

1. Push the repository to GitHub.
2. Create a **New Web Service** on [render.com](https://render.com).
3. Connect your GitHub repo.
4. Set:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --workers 2 --bind 0.0.0.0:$PORT --timeout 120`
5. Click **Deploy**.

> The `models/` directory is auto-generated on first startup — no manual step needed.

---

## How the AI Works

1. **Text Preprocessing** — User query is lowercased, punctuation removed, and stopwords filtered (`preprocess.py`).
2. **Corpus Building** — Each course's title, skills, description, and category are combined into a weighted document (`build_course_document`). Title and skills are repeated to boost their TF-IDF weight.
3. **TF-IDF Vectorization** — `TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)` encodes the corpus into a sparse term matrix.
4. **Query Vectorization** — The user query is transformed with the same fitted vectorizer.
5. **Cosine Similarity** — Dot-product similarity is computed between query vector and all course vectors.
6. **Ranking** — Scores are sorted descending and the top-N non-zero results are returned.
7. **Enrichment** — Results are decorated with star ratings, progress bar colours, category icons, and truncated descriptions before being sent to the frontend.

---

## Future Improvements

- [ ] Collaborative filtering using user interaction history
- [ ] Real-time search-as-you-type with debounced suggestions
- [ ] Course bookmarking with localStorage
- [ ] Category filter chips on results
- [ ] Pagination for large result sets
- [ ] Admin dashboard to upload custom course datasets
- [ ] User authentication and personalised history
- [ ] Export recommendations as PDF

---

## License

[MIT License](LICENSE) — free to use, fork, and modify.

---

## Author

**Shivansh Pathak**  
B.Tech Computer Science & Business Systems — MITS-DU Gwalior  
AI Intern @ DecodeLabs · Web Dev Intern @ Cognifyz Technologies

[![GitHub](https://img.shields.io/badge/GitHub-shivanshpathak-181717?style=flat&logo=github)](https://github.com/shivanshpathak)
