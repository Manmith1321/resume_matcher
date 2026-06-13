# Resume Matcher

An AI-powered Resume Matcher built with **Python** and **Streamlit** that analyzes resumes, extracts skills, compares them with job descriptions, and provides matching scores and personalized suggestions.

## Features

* 📄 Upload and analyze resumes
* 🔍 Extract skills and keywords from resumes
* 📋 Compare resumes with job descriptions
* 📊 Calculate resume-job match score
* 💡 Provide personalized suggestions for improvement
* 🎨 Interactive web interface using Streamlit

## Project Structure

```
resume_matcher/
│
├── app.py                 # Main Streamlit application
├── requirements.txt       # Project dependencies
├── .gitignore
│
└── utils/
    ├── __init__.py
    ├── extractor.py       # Resume text extraction
    ├── parser.py          # Resume parsing and processing
    ├── matcher.py         # Matching algorithm
    └── suggestions.py     # Improvement suggestions
```

## Installation

### Clone the Repository

```bash
git clone https://github.com/Manmith1321/resume_matcher.git
cd resume_matcher
```

### Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

#### macOS/Linux

```bash
source venv/bin/activate
```

#### Windows

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```
http://localhost:8501
```

## Technologies Used

* Python
* Streamlit
* Natural Language Processing (NLP)
* PDF/Text Parsing
* Machine Learning Concepts

## Future Improvements

* Multiple resume format support
* Advanced skill extraction
* Semantic matching using AI models
* Resume ranking system
* ATS compatibility analysis
* Job recommendation system

## Author

**Challa Manmith Vardhan**

GitHub: https://github.com/Manmith1321
