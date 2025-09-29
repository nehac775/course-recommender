"""
College Course Recommender (my version)

Why I built this
----------------
I wished something like this existed when picking classes. The idea:
take what a student already finished + what they're interested in,
then recommend next courses. I used TF-IDF for content similarity and
added some rules (difficulty preference, prerequisites penalty).

Notes I hit while building:
---------------------------
- yanked my hair out over CSV typos (missing 'Difficulty' broke charts).
- TF-IDF on titles alone was too weak → I concat title + description + tags.
- When I fetched many bigrams, the model got slow; ngram_range=(1,2) felt right.
- TODO: add collaborative filtering (what similar students took).
- TODO: store choices in SQLite so I can review history later.
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Set

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import altair as alt

# ---------------- Page setup ----------------
st.set_page_config(page_title="Course Recommender", page_icon="🎓", layout="wide")
st.title("🎓 College Course Recommender")
st.caption("Enter what you've taken + your interests. I'll suggest next courses, explain why, and let you export the list.")

DATA_PATH = Path(__file__).parent / "courses.csv"
DIFF_MAP = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}  # tiny helper for scoring

# ---------------- Data loading ----------------
@st.cache_data
def load_courses(path: Path) -> pd.DataFrame:
    """Load CSV of courses. If missing, fall back to a tiny built-in dataset."""
    if path.exists():
        df = pd.read_csv(path)
    else:
        # Fallback so the app still runs if I forget the CSV locally
        df = pd.DataFrame([
            {"CourseID":"CS101","Title":"Intro to Python","Description":"Python syntax, data types, loops, functions","Difficulty":"Beginner","Tags":"Programming,Data Science","Prereqs":""},
            {"CourseID":"CS201","Title":"Data Structures","Description":"arrays, linked lists, stacks, queues, trees, graphs, complexity","Difficulty":"Intermediate","Tags":"Programming,CS","Prereqs":"CS101"},
            {"CourseID":"CS205","Title":"Web Development","Description":"HTML, CSS, JavaScript, Flask basics, REST APIs","Difficulty":"Intermediate","Tags":"Web Dev,Programming","Prereqs":"CS101"},
            {"CourseID":"CS301","Title":"Machine Learning","Description":"regression, classification, clustering, model evaluation","Difficulty":"Advanced","Tags":"AI,Data Science","Prereqs":"CS201, MATH210"},
            {"CourseID":"MATH210","Title":"Statistics","Description":"probability, distributions, regression, hypothesis testing","Difficulty":"Intermediate","Tags":"Math,Data Science","Prereqs":""},
            {"CourseID":"CS315","Title":"Databases","Description":"SQL, normalization, indexing, transactions, designing schemas","Difficulty":"Intermediate","Tags":"Databases,Backend","Prereqs":"CS201"},
            {"CourseID":"CS322","Title":"Operating Systems","Description":"processes, threads, scheduling, memory, concurrency","Difficulty":"Advanced","Tags":"Systems,CS","Prereqs":"CS201"},
            {"CourseID":"CS330","Title":"Deep Learning","Description":"neural nets, CNNs, RNNs, PyTorch, training tricks","Difficulty":"Advanced","Tags":"AI,Data Science","Prereqs":"CS301"},
        ])
    # safety: strip spaces + fill missing fields
    for col in ["CourseID","Title","Description","Difficulty","Tags","Prereqs"]:
        if col not in df.columns:
            df[col] = ""
    df = df.fillna("")
    return df

def parse_list_field(s: str) -> List[str]:
    """Split a comma-separated field into a clean list."""
    return [x.strip() for x in str(s).split(",") if x.strip()]

def prereqs_met(prereq_str: str, finished: Set[str]) -> bool:
    """True if all prereqs are in the completed set (OR there are none)."""
    reqs = set(parse_list_field(prereq_str))
    return reqs.issubset(finished)

def difficulty_numeric(s: str) -> int:
    return DIFF_MAP.get(str(s).strip(), 2)

df = load_courses(DATA_PATH)

# quick text field the model uses (I tried only descriptions at first → too weak)
df["text"] = (df["Title"] + " " + df["Description"] + " " + df["Tags"]).str.lower()
df["DiffNum"] = df["Difficulty"].map(difficulty_numeric)

# ---------------- Sidebar (student inputs) ----------------
completed = st.sidebar.multiselect("Courses you’ve finished", df["CourseID"].tolist())
interests = st.sidebar.text_input("What are you interested in next?", 
                                  placeholder="e.g. machine learning, web dev, data science")
preferred_level = st.sidebar.select_slider("Preferred difficulty", ["Beginner", "Intermediate", "Advanced"])
allow_advanced = st.sidebar.checkbox("Allow suggesting Advanced even if prereqs missing", value=False)
top_n = st.sidebar.slider("How many recommendations?", min_value=3, max_value=10, value=5)

# NEW: Select major
major = st.sidebar.selectbox(
    "Select your major",
    ["Computer Science", "Data Science", "Engineering", "Math", "Other"]
)

# ---------------- Recommend ----------------
def recommend(df: pd.DataFrame, taken_ids: List[str], interests_text: str,
              preferred_diff: str, allow_adv: bool, k: int) -> pd.DataFrame:
    """Core recommendation logic using TF-IDF + rules."""
    user_doc = (interests_text or "").lower().strip()
    boosted = " ".join([user_doc] * 3) if user_doc else ""
    corpus = df["text"].tolist() + [boosted if boosted else ""]

    vect = TfidfVectorizer(ngram_range=(1,2), stop_words="english", min_df=1)
    X = vect.fit_transform(corpus)
    user_vec = X[-1]
    course_vecs = X[:-1]
    sim = cosine_similarity(course_vecs, user_vec).ravel()

    out = df.copy()
    out["base_sim"] = sim

    pref_num = difficulty_numeric(preferred_diff)
    out["diff_penalty"] = 1 - 0.2 * np.abs(out["DiffNum"] - pref_num)

    has_prereqs = ~out["Prereqs"].eq("")
    met = out["Prereqs"].apply(lambda s: prereqs_met(s, set(taken_ids)))
    out["prereq_penalty"] = np.where(~has_prereqs | met | allow_adv, 1.0, 0.85)

    interest_tokens = {w.strip().lower() for w in user_doc.split(",") if w.strip()}
    def tag_bonus(tag_str: str) -> float:
        tags = {t.strip().lower() for t in tag_str.split(",") if t.strip()}
        inter = len(tags & interest_tokens)
        return min(0.05 * inter, 0.15)
    out["tag_bonus"] = out["Tags"].apply(tag_bonus)

    out["score"] = (out["base_sim"] * 0.75 + out["tag_bonus"]) * out["diff_penalty"] * out["prereq_penalty"]
    out = out[~out["CourseID"].isin(taken_ids)]

    def explain(row) -> str:
        bits = []
        if row["tag_bonus"] > 0: bits.append("matches your interests")
        if row["diff_penalty"] < 1: bits.append("harder/easier than your preference")
        if row["prereq_penalty"] < 1: bits.append("missing prereqs")
        return ", ".join(bits) or "good overall match"

    out["Why"] = out.apply(explain, axis=1)
    out = out.sort_values("score", ascending=False).head(k)
    return out[["CourseID","Title","Difficulty","Tags","Prereqs","score","Why"]]

# ---------------- Run only when clicked ----------------
if st.sidebar.button("Get Recommendations"):
    if not major or not interests:
        st.warning("⚠️ Please select a major and enter your interests first!")
    else:
        recs = recommend(
            df, completed, interests, preferred_level,
            allow_adv=allow_advanced, k=top_n
        )

        st.subheader("📊 Recommended courses")
        st.dataframe(recs)

        st.subheader("📈 Match score (higher is better)")
        chart = alt.Chart(recs).mark_bar().encode(
            x="Title",
            y="score",
            color="Difficulty"
        )
        st.altair_chart(chart, use_container_width=True)

        # Download CSV
        csv = recs.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download recommendations (CSV)", csv, "recommendations.csv", "text/csv")

# footer
st.caption("Note: I used TF-IDF + a few simple rules. Next step is collaborative filtering with real student histories.")

