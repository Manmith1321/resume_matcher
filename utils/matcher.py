"""TF-IDF + cosine similarity job matching engine."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import Dict, List, Tuple

# ── Job Role Database ─────────────────────────────────────────────────────────
JOB_ROLES: Dict[str, Dict] = {
    "Software Engineer": {
        "description": """
        Software engineer developing scalable applications. Proficient in Python, Java, JavaScript,
        algorithms, data structures, object oriented programming, system design, REST APIs, git,
        microservices, docker, CI/CD, unit testing, agile, code review, databases, SQL.
        """,
        "must_have": ["python", "java", "javascript", "git", "algorithms", "sql"],
        "nice_to_have": ["docker", "kubernetes", "aws", "system design", "microservices"],
        "category": "Engineering",
    },
    "Frontend Developer": {
        "description": """
        Frontend developer skilled in React, Vue, Angular, TypeScript, JavaScript, HTML, CSS,
        responsive design, performance optimisation, webpack, REST APIs, figma, UX, accessibility,
        cross-browser compatibility, git, agile, tailwind, next.js.
        """,
        "must_have": ["react", "javascript", "typescript", "html", "css"],
        "nice_to_have": ["vue", "angular", "next.js", "figma", "tailwind", "webpack"],
        "category": "Engineering",
    },
    "Data Scientist": {
        "description": """
        Data scientist with expertise in machine learning, statistics, Python, R, SQL, data analysis,
        data visualization, pandas, numpy, scikit-learn, tensorflow, pytorch, feature engineering,
        A/B testing, Jupyter, matplotlib, seaborn, model deployment, hypothesis testing.
        """,
        "must_have": ["python", "machine learning", "statistics", "sql", "pandas"],
        "nice_to_have": ["r", "tensorflow", "pytorch", "spark", "airflow", "deep learning"],
        "category": "Data",
    },
    "ML Engineer": {
        "description": """
        Machine learning engineer deploying production ML systems. Expert in Python, tensorflow,
        pytorch, mlops, model deployment, docker, kubernetes, aws, spark, feature engineering,
        deep learning, NLP, computer vision, scikit-learn, model monitoring, CI/CD pipelines.
        """,
        "must_have": ["python", "machine learning", "tensorflow", "docker", "model deployment"],
        "nice_to_have": ["mlops", "kubernetes", "spark", "deep learning", "aws", "pytorch"],
        "category": "Data",
    },
    "Data Engineer": {
        "description": """
        Data engineer building robust data pipelines. Skilled in Python, SQL, Spark, Kafka, Airflow,
        dbt, AWS, GCP, BigQuery, Redshift, data warehousing, ETL, PostgreSQL, MongoDB, Hadoop,
        Terraform, docker, data modelling, data quality.
        """,
        "must_have": ["python", "sql", "spark", "kafka", "airflow"],
        "nice_to_have": ["dbt", "aws", "gcp", "bigquery", "terraform", "docker"],
        "category": "Data",
    },
    "Product Manager": {
        "description": """
        Product manager driving strategy and roadmap. Experienced in product management, agile, scrum,
        stakeholder management, user research, A/B testing, data analysis, Jira, Confluence, roadmap,
        go-to-market, prioritisation, metrics, KPIs, SQL, figma, communication, leadership.
        """,
        "must_have": ["product management", "agile", "stakeholder management", "data analysis"],
        "nice_to_have": ["sql", "figma", "user research", "a/b testing", "jira", "scrum"],
        "category": "Product",
    },
    "DevOps Engineer": {
        "description": """
        DevOps engineer automating infrastructure and deployments. Expert in docker, kubernetes,
        terraform, ansible, CI/CD, Jenkins, GitHub Actions, AWS, GCP, Azure, Linux, bash,
        Prometheus, Grafana, monitoring, nginx, python, shell scripting, microservices, security.
        """,
        "must_have": ["docker", "kubernetes", "ci/cd", "aws", "linux", "terraform"],
        "nice_to_have": ["ansible", "prometheus", "grafana", "jenkins", "azure", "bash"],
        "category": "Infrastructure",
    },
    "Backend Developer": {
        "description": """
        Backend developer building APIs and services. Skilled in Python, Java, Node.js, Go,
        Django, Flask, FastAPI, Spring, Express, REST, GraphQL, SQL, PostgreSQL, MongoDB,
        Redis, microservices, docker, git, system design, authentication, performance optimisation.
        """,
        "must_have": ["python", "java", "sql", "rest", "git", "docker"],
        "nice_to_have": ["go", "nodejs", "graphql", "redis", "mongodb", "microservices"],
        "category": "Engineering",
    },
    "Cloud Architect": {
        "description": """
        Cloud architect designing scalable cloud solutions. Expert in AWS, GCP, Azure, Terraform,
        Kubernetes, microservices, serverless, lambda, S3, EC2, networking, security, cost optimisation,
        docker, CI/CD, system design, databases, data engineering, Python.
        """,
        "must_have": ["aws", "gcp", "azure", "terraform", "kubernetes", "system design"],
        "nice_to_have": ["lambda", "docker", "microservices", "python", "networking", "security"],
        "category": "Infrastructure",
    },
    "Full Stack Developer": {
        "description": """
        Full stack developer building end-to-end applications. Proficient in React, Node.js,
        Python, JavaScript, TypeScript, HTML, CSS, REST APIs, SQL, MongoDB, docker, git,
        authentication, deployment, AWS, CI/CD, system design, agile.
        """,
        "must_have": ["react", "javascript", "node.js", "sql", "html", "css", "git"],
        "nice_to_have": ["typescript", "python", "mongodb", "docker", "aws", "graphql"],
        "category": "Engineering",
    },
    "UX/UI Designer": {
        "description": """
        UX UI designer creating user-centred digital experiences. Expert in Figma, Sketch,
        user research, UX, UI, wireframing, prototyping, design systems, accessibility,
        HTML, CSS, usability testing, information architecture, visual design, communication.
        """,
        "must_have": ["figma", "ux", "ui", "user research"],
        "nice_to_have": ["sketch", "html", "css", "accessibility", "prototyping"],
        "category": "Design",
    },
    "Cybersecurity Analyst": {
        "description": """
        Cybersecurity analyst protecting systems and data. Expert in network security, penetration testing,
        vulnerability assessment, Linux, Python, bash, firewalls, SIEM, incident response,
        compliance, encryption, cloud security AWS, identity management, risk assessment.
        """,
        "must_have": ["linux", "python", "network security"],
        "nice_to_have": ["aws", "bash", "encryption", "compliance", "docker"],
        "category": "Security",
    },
    "NLP Engineer": {
        "description": """
        NLP engineer building language AI systems. Expert in Python, NLP, transformers, BERT,
        GPT, huggingface, tensorflow, pytorch, text classification, named entity recognition,
        sentiment analysis, machine learning, deep learning, scikit-learn, pandas, model deployment.
        """,
        "must_have": ["python", "nlp", "machine learning", "tensorflow", "pytorch"],
        "nice_to_have": ["deep learning", "model deployment", "pandas", "scikit-learn"],
        "category": "Data",
    },
    "Business Analyst": {
        "description": """
        Business analyst bridging business and technology. Skilled in data analysis, SQL, Excel,
        Python, Tableau, Power BI, statistics, requirements gathering, stakeholder management,
        process improvement, agile, Jira, communication, data visualization, reporting.
        """,
        "must_have": ["data analysis", "sql", "communication", "stakeholder management"],
        "nice_to_have": ["python", "statistics", "agile", "jira", "data visualization"],
        "category": "Business",
    },
    "Site Reliability Engineer": {
        "description": """
        Site reliability engineer ensuring system uptime and performance. Expert in Linux, Python,
        Kubernetes, docker, Prometheus, Grafana, CI/CD, AWS, monitoring, automation, bash,
        incident response, performance tuning, Terraform, microservices, system design.
        """,
        "must_have": ["linux", "python", "kubernetes", "docker", "monitoring"],
        "nice_to_have": ["aws", "prometheus", "grafana", "terraform", "bash", "ci/cd"],
        "category": "Infrastructure",
    },
}

CATEGORIES = sorted(set(v["category"] for v in JOB_ROLES.values()))


def compute_match_scores(resume_parsed: Dict) -> List[Dict]:
    """Run TF-IDF cosine similarity + skill overlap scoring."""
    resume_text = resume_parsed["raw_text"]
    resume_skills = set(resume_parsed["skills"])

    corpus = [resume_text] + [jd["description"] for jd in JOB_ROLES.values()]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    cosine_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    results = []
    for i, (role, meta) in enumerate(JOB_ROLES.items()):
        tfidf_score = float(cosine_scores[i])

        # Skill overlap score
        must_have    = set(meta["must_have"])
        nice_to_have = set(meta["nice_to_have"])
        must_matched = resume_skills & must_have
        nice_matched = resume_skills & nice_to_have
        must_missing = must_have - resume_skills
        bonus_skills = resume_skills - must_have - nice_to_have  # extra skills

        skill_score = (
            len(must_matched) / max(len(must_have), 1) * 0.6 +
            len(nice_matched) / max(len(nice_to_have), 1) * 0.4
        )

        # Weighted final
        final_score = tfidf_score * 0.5 + skill_score * 0.5
        final_pct   = min(100, int(final_score * 100))

        results.append({
            "role": role,
            "category": meta["category"],
            "score": final_pct,
            "tfidf_score": round(tfidf_score * 100, 1),
            "skill_score": round(skill_score * 100, 1),
            "must_matched": sorted(must_matched),
            "must_missing": sorted(must_missing),
            "nice_matched": sorted(nice_matched),
            "nice_missing": sorted(nice_to_have - resume_skills),
            "bonus_skills": sorted(bonus_skills)[:5],
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results
