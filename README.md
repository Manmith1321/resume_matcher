<<<<<<< HEAD
=======
<<<<<<< HEAD
# RESUME-AI
=======
# ⚡ ResumeAI — Job Matcher

AI-powered resume analysis and job matching app built with **Streamlit**, **TF-IDF**, and **cosine similarity**.

---

## Features

| Feature | Details |
# ⚡ ResumeAI — Job Matcher

AI-powered resume analysis and job matching app built with **Streamlit**, **TF-IDF**, and **cosine similarity**.

---

## Features

| Feature | Details |
|---|---|
| 📄 Resume Upload | PDF or TXT; paste text supported |
| 🔍 NLP Parsing | Skills, contact info, section extraction |
| 🎯 Job Matching | TF-IDF + skill-overlap scoring against 15 roles |
| 📊 Score Breakdown | TF-IDF score + Skill Fit score per role |
| 💡 Suggestions | Critical fixes, improvements, ATS tips |
| ⬇️ Export | Download improvement report as .txt |

# ⚡ ResumeAI — Job Matcher

AI-powered resume analysis and job matching app built with **Streamlit**, **TF-IDF**, and **cosine similarity**.

---

## Features

| Feature | Details |
|---|---|
| 📄 Resume Upload | PDF or TXT; paste text supported |
| 🔍 NLP Parsing | Skills, contact info, section extraction |
| 🎯 Job Matching | TF-IDF + skill-overlap scoring against 15 roles |
| 📊 Score Breakdown | TF-IDF score + Skill Fit score per role |
| 💡 Suggestions | Critical fixes, improvements, ATS tips |
| ⬇️ Export | Download improvement report as .txt |

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the app

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## Project Structure

```
resume_matcher/
├── app.py                  # Entry point, routing, global CSS
├── requirements.txt
├── utils/
│   ├── extractor.py        # PDF/TXT text extraction
│   ├── parser.py           # NLP parsing (skills, contact, sections)
│   ├── matcher.py          # TF-IDF job matching engine
│   └── suggestions.py      # Suggestions generator
└── README.md
```

---

## How Matching Works

```
Resume Text
  │
  ▼
TF-IDF Vectorizer  ──▶  Cosine Similarity (50%)
            │
Skill Extraction   ──▶  Skill Overlap Score (50%)
  (must-have 60%               │
   nice-to-have 40%)           ▼
          Final Match %
```

---

## Supported Job Roles

- Software Engineer · Frontend Developer · Backend Developer · Full Stack Developer
- Data Scientist · ML Engineer · Data Engineer · NLP Engineer
- DevOps Engineer · Cloud Architect · Site Reliability Engineer
- Product Manager · Business Analyst · UX/UI Designer · Cybersecurity Analyst

---

## Customising Job Roles

Edit `utils/matcher.py` → `JOB_ROLES` dict. Each role has:
- `description` — narrative text fed to TF-IDF
- `must_have` — required skills (higher weight)
- `nice_to_have` — bonus skills
- `category` — grouping label

---

## License

MIT
