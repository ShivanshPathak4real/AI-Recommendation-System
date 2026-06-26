/**
 * script.js — CourseAI Frontend Logic
 * Author: Shivansh Pathak · DecodeLabs AI Internship Project 3
 *
 * Responsibilities:
 *  - Handle form submission & API communication
 *  - Render recommendation cards from template
 *  - Animate similarity progress bars on mount
 *  - Drive suggestion chips, top-N slider UX
 *  - Manage loading / empty / error UI states
 */

"use strict";

/* ──────────────────────────────────────────────
   DOM REFERENCES
────────────────────────────────────────────── */
const form           = document.getElementById("recommendForm");
const textarea       = document.getElementById("interests");
const charCounter    = document.getElementById("charCounter");
const topNSlider     = document.getElementById("topN");
const topNDisplay    = document.getElementById("topNDisplay");
const recommendBtn   = document.getElementById("recommendBtn");
const btnText        = recommendBtn.querySelector(".btn-text");
const btnLoader      = recommendBtn.querySelector(".btn-loader");

const resultsArea    = document.getElementById("resultsArea");
const resultsHeader  = document.getElementById("resultsHeader");
const resultsGrid    = document.getElementById("resultsGrid");

const emptyState     = document.getElementById("emptyState");
const emptyRetryBtn  = document.getElementById("emptyRetryBtn");

const errorState     = document.getElementById("errorState");
const errorTitle     = document.getElementById("errorTitle");
const errorDesc      = document.getElementById("errorDesc");
const errorRetryBtn  = document.getElementById("errorRetryBtn");

const cardTemplate   = document.getElementById("cardTemplate");
const chips          = document.querySelectorAll(".chip");

/* ──────────────────────────────────────────────
   TEXTAREA — CHARACTER COUNTER
────────────────────────────────────────────── */
textarea.addEventListener("input", () => {
  const len = textarea.value.length;
  charCounter.textContent = `${len} / 500`;
  charCounter.style.color = len >= 450
    ? "var(--red)"
    : len >= 350
      ? "var(--yellow)"
      : "var(--text-muted)";
});

/* ──────────────────────────────────────────────
   SLIDER — TOP-N DISPLAY
────────────────────────────────────────────── */
function updateSliderFill() {
  const min = Number(topNSlider.min);
  const max = Number(topNSlider.max);
  const val = Number(topNSlider.value);
  const pct = ((val - min) / (max - min)) * 100;
  topNSlider.style.setProperty("--slider-pct", `${pct}%`);
  topNDisplay.textContent = val;
}

topNSlider.addEventListener("input", updateSliderFill);
updateSliderFill(); // init

/* ──────────────────────────────────────────────
   CHIPS — FILL TEXTAREA
────────────────────────────────────────────── */
chips.forEach((chip) => {
  chip.addEventListener("click", () => {
    const value = chip.dataset.value;
    textarea.value = value;
    textarea.dispatchEvent(new Event("input")); // update counter
    textarea.focus();

    // Brief flash effect on chip
    chip.classList.add("chip-active");
    setTimeout(() => chip.classList.remove("chip-active"), 300);
  });
});

/* ──────────────────────────────────────────────
   RETRY BUTTONS — RESET STATE
────────────────────────────────────────────── */
function resetToForm() {
  hideAll();
  textarea.focus();
}

emptyRetryBtn.addEventListener("click", resetToForm);
errorRetryBtn.addEventListener("click", resetToForm);

/* ──────────────────────────────────────────────
   STATE HELPERS
────────────────────────────────────────────── */
function hideAll() {
  resultsArea.hidden  = true;
  emptyState.hidden   = true;
  errorState.hidden   = true;
}

function showResults()   { resultsArea.hidden = false; emptyState.hidden = true; errorState.hidden = true; }
function showEmpty()     { resultsArea.hidden = true; emptyState.hidden = false; errorState.hidden = true; }
function showError(title, desc) {
  resultsArea.hidden = true; emptyState.hidden = true; errorState.hidden = false;
  errorTitle.textContent = title || "Something went wrong";
  errorDesc.textContent  = desc  || "Please try again.";
}

function setLoading(loading) {
  if (loading) {
    btnText.hidden   = true;
    btnLoader.hidden = false;
    recommendBtn.disabled = true;
    textarea.disabled = true;
  } else {
    btnText.hidden   = false;
    btnLoader.hidden = true;
    recommendBtn.disabled = false;
    textarea.disabled = false;
  }
}

/* ──────────────────────────────────────────────
   CARD BUILDER
────────────────────────────────────────────── */
/**
 * Clone the card template and fill it with recommendation data.
 * @param {Object} rec  - Recommendation object from the API.
 * @param {number} index - Zero-based insertion index (for stagger delay).
 * @returns {HTMLElement} Populated card element.
 */
function buildCard(rec, index) {
  const fragment = cardTemplate.content.cloneNode(true);
  const card     = fragment.querySelector(".result-card");

  // Stagger entry animation
  card.style.setProperty("--card-delay", `${index * 90}ms`);

  // Rank badge
  card.querySelector(".rank-number").textContent = rec.rank;

  // Badges
  card.querySelector(".cat-badge").textContent  = rec.category;
  const diffBadge = card.querySelector(".diff-badge");
  diffBadge.textContent  = rec.difficulty;
  diffBadge.classList.add(rec.badge_class || "badge-beginner");

  // Icon + Title
  card.querySelector(".card-cat-icon").textContent = rec.category_icon || "📚";
  card.querySelector(".card-title").textContent    = rec.title;

  // Description
  card.querySelector(".card-desc").textContent = rec.short_desc || rec.description;

  // Meta
  card.querySelector(".meta-duration").textContent    = rec.duration;
  card.querySelector(".meta-instructor").textContent  = rec.instructor;
  card.querySelector(".meta-rating-val").textContent  = `${rec.rating}  ${rec.stars || ""}`;

  // Skills
  const skillsRow = card.querySelector(".skills-row");
  (rec.skills || []).forEach((skill) => {
    const tag = document.createElement("span");
    tag.className   = "skill-tag";
    tag.textContent = skill;
    skillsRow.appendChild(tag);
  });

  // Similarity bar labels
  card.querySelector(".match-label").textContent   = rec.match_label;
  card.querySelector(".similarity-pct").textContent = `${rec.similarity_score}%`;

  // Bar fill (animated by IntersectionObserver after insert)
  const barFill = card.querySelector(".similarity-bar-fill");
  const barData = rec.bar || {};
  barFill.classList.add(barData.color_class || "bar-partial");
  barFill.dataset.targetWidth = barData.width || rec.similarity_score || 0;

  return fragment;
}

/* ──────────────────────────────────────────────
   PROGRESS BAR ANIMATION (IntersectionObserver)
────────────────────────────────────────────── */
/**
 * Animate .similarity-bar-fill elements to their target width
 * once they scroll into the viewport.
 */
function animateBars(container) {
  const bars = container.querySelectorAll(".similarity-bar-fill");
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          const bar = entry.target;
          const targetWidth = parseFloat(bar.dataset.targetWidth) || 0;
          // Small rAF delay so the CSS transition fires after layout paint
          requestAnimationFrame(() => {
            setTimeout(() => {
              bar.style.width = `${targetWidth}%`;
            }, 80);
          });
          observer.unobserve(bar);
        }
      });
    },
    { threshold: 0.1 }
  );

  bars.forEach((bar) => observer.observe(bar));
}

/* ──────────────────────────────────────────────
   RESULTS HEADER
────────────────────────────────────────────── */
function renderResultsHeader(query, total) {
  resultsHeader.innerHTML = `
    <p class="results-query-label">
      Results for <span>"${escapeHtml(query)}"</span>
    </p>
    <span class="results-count-badge">${total} course${total !== 1 ? "s" : ""} found</span>
  `;
}

/* ──────────────────────────────────────────────
   XSS HELPER
────────────────────────────────────────────── */
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

/* ──────────────────────────────────────────────
   MAIN FORM SUBMIT
────────────────────────────────────────────── */
form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const interests = textarea.value.trim();
  const topN      = parseInt(topNSlider.value, 10);

  // Client-side validation
  if (!interests) {
    textarea.focus();
    textarea.style.borderColor = "var(--red)";
    setTimeout(() => { textarea.style.borderColor = ""; }, 1500);
    return;
  }

  // Reset state & show loader
  hideAll();
  setLoading(true);
  resultsGrid.innerHTML = "";

  try {
    const response = await fetch("/recommend", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ interests, top_n: topN }),
    });

    const json = await response.json();

    if (!response.ok || json.status !== "success") {
      // Server returned a handled error
      if (response.status === 404) {
        showEmpty();
      } else {
        showError(
          "Recommendation failed",
          json.message || "An unexpected error occurred. Please try again."
        );
      }
      return;
    }

    const { recommendations, total, query } = json.data;

    if (!recommendations || recommendations.length === 0) {
      showEmpty();
      return;
    }

    // Render cards
    renderResultsHeader(query, total);
    const docFrag = document.createDocumentFragment();
    recommendations.forEach((rec, i) => {
      docFrag.appendChild(buildCard(rec, i));
    });
    resultsGrid.appendChild(docFrag);

    showResults();
    animateBars(resultsGrid);

    // Smooth scroll to results
    setTimeout(() => {
      resultsArea.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 150);

  } catch (networkError) {
    console.error("Network error:", networkError);
    showError(
      "Connection failed",
      "Unable to reach the server. Please check your connection and try again."
    );
  } finally {
    setLoading(false);
  }
});

/* ──────────────────────────────────────────────
   CHIP ACTIVE STYLE (injected dynamically)
────────────────────────────────────────────── */
const chipStyle = document.createElement("style");
chipStyle.textContent = `
  .chip-active {
    background: rgba(99,102,241,0.35) !important;
    border-color: rgba(99,102,241,0.70) !important;
    transform: scale(0.96) !important;
  }
`;
document.head.appendChild(chipStyle);

/* ──────────────────────────────────────────────
   KEYBOARD SHORTCUT — Ctrl/Cmd + Enter submits
────────────────────────────────────────────── */
textarea.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
  }
});
