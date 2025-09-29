# College Course Recommender (Streamlit)

I built this to help students pick classes. It uses TF-IDF similarity on course descriptions + your interests,
and mixes in a few rules (difficulty preference, prerequisites). It explains *why* each course is suggested.

## ✨ Features
- Enter completed courses + interests
- Content-based recommendations (TF-IDF with bigrams)
- Difficulty preference + prereq awareness
- Explanations column (“why this course”)
- Bar/Scatter visualizations (Altair)
- CSV export

## 📦 Project Structure
```
course-recommender/
├─ app.py
├─ courses.csv
├─ requirements.txt
├─ .gitignore
└─ README.md
```

## 🚀 Quickstart
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open the URL that appears (usually http://localhost:8501).

## 🧠 How it works
- Build a text corpus by concatenating **Title + Description + Tags** for each course.
- Vectorize with **TF-IDF (1-2 grams)** and compute similarity to your interests.
- Adjust score with small **difficulty** and **prerequisite** penalties (or allow overrides).
- Return top-k with a **Why** explanation for each recommendation.
- Visualize scores + difficulty vs. score and provide CSV export.

## 🛣️ Roadmap / TODO
- Collaborative filtering (similar students → similar courses)
- Save user sessions to SQLite
- Better keyword extraction and boosting
- Import real catalogs from different universities

## 📸 Screenshots (add later)
- `ui-home.png` – main screen
- `chart-bar.png` – bar of scores
- `chart-scatter.png` – difficulty vs score

## 📝 License
MIT (use however, just give credit if you want).
