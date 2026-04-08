"""NLP parsing: extract structured info from raw resume text."""
import re
from typing import Dict, List

# ── Master skill vocabulary ────────────────────────────────────────────────────
SKILL_VOCAB = {
    # Programming
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "kotlin", "swift", "r", "scala", "php", "ruby", "matlab", "bash", "shell",
    # Web / Frontend
    "react", "vue", "angular", "next.js", "nuxt", "html", "css", "sass",
    "tailwind", "webpack", "vite", "graphql", "rest", "api",
    # Backend / Infra
    "node.js", "django", "flask", "fastapi", "spring", "express", "rails",
    "docker", "kubernetes", "terraform", "ansible", "nginx", "linux",
    # Cloud
    "aws", "gcp", "azure", "s3", "ec2", "lambda", "bigquery", "firebase",
    # Data / ML / AI
    "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
    "spark", "hadoop", "kafka", "airflow", "dbt",
    "machine learning", "deep learning", "nlp", "computer vision",
    "tensorflow", "pytorch", "keras", "scikit-learn", "xgboost",
    "pandas", "numpy", "matplotlib", "seaborn", "plotly",
    "data analysis", "data visualization", "statistics", "a/b testing",
    "feature engineering", "model deployment", "mlops",
    # DevOps / SRE
    "ci/cd", "jenkins", "github actions", "gitlab", "prometheus", "grafana",
    # PM / Design
    "product management", "agile", "scrum", "jira", "confluence",
    "figma", "sketch", "ux", "ui", "user research",
    # Soft
    "leadership", "communication", "teamwork", "problem solving",
    "project management", "stakeholder management",
    # Misc
    "git", "github", "microservices", "system design", "algorithms",
    "data structures", "object oriented", "functional programming",
}

# ── Section headers ────────────────────────────────────────────────────────────
SECTION_PATTERNS = {
    "experience": r"(work\s*experience|professional\s*experience|employment|experience)",
    "education": r"(education|academic|qualification)",
    "skills": r"(skills|technical\s*skills|core\s*competencies|technologies)",
    "projects": r"(projects|personal\s*projects|key\s*projects)",
    "certifications": r"(certifications?|licenses?|credentials?)",
    "summary": r"(summary|objective|profile|about)",
}

EMAIL_RE = re.compile(r'[\w.+-]+@[\w-]+\.[a-z]{2,}', re.I)
PHONE_RE = re.compile(r'(\+?\d[\d\s\-().]{7,}\d)')
URL_RE   = re.compile(r'https?://\S+|www\.\S+', re.I)
YEAR_RE  = re.compile(r'\b(19|20)\d{2}\b')


def extract_skills(text: str) -> List[str]:
    """Return list of matched skills from text (case-insensitive)."""
    text_lower = text.lower()
    found = []
    for skill in sorted(SKILL_VOCAB):
        # whole-word match
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            found.append(skill)
    return found


def extract_contact(text: str) -> Dict:
    emails = EMAIL_RE.findall(text)
    phones = PHONE_RE.findall(text)
    urls   = URL_RE.findall(text)
    return {
        "email": emails[0] if emails else None,
        "phone": phones[0] if phones else None,
        "linkedin": next((u for u in urls if 'linkedin' in u.lower()), None),
        "github":   next((u for u in urls if 'github' in u.lower()), None),
    }


def extract_years_of_experience(text: str) -> int:
    """Rough heuristic: span of years mentioned."""
    years = [int(y) for y in YEAR_RE.findall(text)]
    if len(years) >= 2:
        return max(years) - min(years)
    return 0


def extract_sections(text: str) -> Dict[str, str]:
    """Split resume into rough sections by heading detection."""
    lines = text.split('\n')
    sections: Dict[str, List[str]] = {k: [] for k in SECTION_PATTERNS}
    sections["other"] = []
    current = "other"

    for line in lines:
        stripped = line.strip()
        matched = False
        for section, pattern in SECTION_PATTERNS.items():
            if re.match(pattern, stripped, re.I) and len(stripped) < 50:
                current = section
                matched = True
                break
        if not matched:
            sections[current].append(line)

    return {k: '\n'.join(v).strip() for k, v in sections.items()}


def parse_resume(text: str) -> Dict:
    """Full parse: returns structured resume dict."""
    sections = extract_sections(text)
    skills   = extract_skills(text)
    contact  = extract_contact(text)
    yoe      = extract_years_of_experience(text)

    # Word count heuristics
    wc = len(text.split())
    completeness = min(100, int(
        (bool(contact["email"]) * 10) +
        (bool(contact["phone"]) * 5) +
        (bool(contact["linkedin"]) * 10) +
        (bool(sections["summary"].strip()) * 10) +
        (bool(sections["experience"].strip()) * 20) +
        (bool(sections["education"].strip()) * 15) +
        (bool(sections["skills"].strip()) * 15) +
        (bool(sections["projects"].strip()) * 10) +
        (min(len(skills), 15) / 15 * 5)
    ))

    return {
        "raw_text": text,
        "sections": sections,
        "skills": skills,
        "contact": contact,
        "years_of_experience": yoe,
        "word_count": wc,
        "completeness_score": completeness,
    }
