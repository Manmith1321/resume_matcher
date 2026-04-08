import streamlit as st
import re
import io
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Any, Dict, List, Optional, Set, cast, TypedDict

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="ResumeAI · Job Matcher", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');
:root{--bg:#0a0a0f;--surface:#13131a;--border:#1e1e2e;--accent:#7c3aed;--accent2:#06b6d4;--accent3:#f59e0b;--text:#e2e8f0;--muted:#64748b;--success:#10b981;--danger:#ef4444}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;background:var(--bg);color:var(--text)}
.stApp{background:var(--bg)}
[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border)}
h1,h2,h3{font-family:'Space Mono',monospace}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1.25rem;margin-bottom:.75rem}
.card-l{border-left:3px solid var(--accent)}.card-g{border-left:3px solid var(--success)}.card-y{border-left:3px solid var(--accent3)}.card-r{border-left:3px solid var(--danger)}.card-b{border-left:3px solid var(--accent2)}
.tag{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.73rem;font-weight:600;margin:2px}
.tg{background:#10b98122;color:#10b981;border:1px solid #10b98155}.tm{background:#ef444422;color:#ef4444;border:1px solid #ef444455}.tb{background:#7c3aed22;color:#a78bfa;border:1px solid #7c3aed55}.tc{background:#06b6d422;color:#06b6d4;border:1px solid #06b6d455}
.stButton>button{background:linear-gradient(135deg,#7c3aed,#9333ea);color:white;border:none;border-radius:8px;font-family:'Space Mono',monospace;font-size:.85rem;padding:.5rem 1.5rem;transition:all .2s}
.stButton>button:hover{transform:translateY(-1px);box-shadow:0 4px 20px #7c3aed55}
[data-testid="stMetric"]{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:1rem}
.hero{font-family:'Space Mono',monospace;font-size:1.9rem;font-weight:700;background:linear-gradient(135deg,#7c3aed,#06b6d4);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.sub{color:#64748b;font-size:.95rem;margin-bottom:1.5rem}
.badge{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:50%;background:linear-gradient(135deg,#7c3aed,#9333ea);color:white;font-family:'Space Mono',monospace;font-size:.7rem;font-weight:700;margin-right:.4rem}
hr{border-color:var(--border)}
[data-testid="stSidebarNav"]{display:none!important}
</style>
""", unsafe_allow_html=True)

# ── DATA ──────────────────────────────────────────────────────────────────────
SKILL_VOCAB = {
    "python","java","javascript","typescript","c++","c#","go","rust","kotlin","swift","r","scala","php","ruby","matlab","bash","shell",
    "react","vue","angular","next.js","nuxt","html","css","sass","tailwind","webpack","vite","graphql","rest","api",
    "node.js","django","flask","fastapi","spring","express","rails","docker","kubernetes","terraform","ansible","nginx","linux",
    "aws","gcp","azure","s3","ec2","lambda","bigquery","firebase",
    "sql","mysql","postgresql","mongodb","redis","elasticsearch","spark","hadoop","kafka","airflow","dbt",
    "machine learning","deep learning","nlp","computer vision","tensorflow","pytorch","keras","scikit-learn","xgboost",
    "pandas","numpy","matplotlib","seaborn","plotly","data analysis","data visualization","statistics","a/b testing",
    "feature engineering","model deployment","mlops",
    "ci/cd","jenkins","github actions","gitlab","prometheus","grafana",
    "product management","agile","scrum","jira","confluence","figma","sketch","ux","ui","user research",
    "leadership","communication","teamwork","problem solving","project management","stakeholder management",
    "git","github","microservices","system design","algorithms","data structures","object oriented","functional programming",
}

JOB_ROLES = {
    "Software Engineer":     {"desc":"Python Java JavaScript algorithms data structures object oriented system design REST APIs git microservices docker CI/CD SQL agile code review testing","must":["python","java","javascript","git","sql"],"nice":["docker","kubernetes","aws","system design","microservices"],"cat":"Engineering"},
    "Frontend Developer":    {"desc":"React Vue Angular TypeScript JavaScript HTML CSS responsive design webpack REST APIs figma UX accessibility next.js tailwind git agile","must":["react","javascript","html","css"],"nice":["typescript","vue","next.js","figma","tailwind","webpack"],"cat":"Engineering"},
    "Data Scientist":        {"desc":"machine learning statistics Python R SQL data analysis data visualization pandas numpy scikit-learn tensorflow pytorch feature engineering A/B testing matplotlib seaborn deep learning","must":["python","machine learning","statistics","sql","pandas"],"nice":["r","tensorflow","pytorch","spark","deep learning"],"cat":"Data"},
    "ML Engineer":           {"desc":"machine learning Python tensorflow pytorch mlops model deployment docker kubernetes AWS spark feature engineering deep learning NLP computer vision scikit-learn CI/CD","must":["python","machine learning","tensorflow","docker","model deployment"],"nice":["mlops","kubernetes","spark","deep learning","aws","pytorch"],"cat":"Data"},
    "Data Engineer":         {"desc":"Python SQL Spark Kafka Airflow dbt AWS GCP BigQuery data warehousing ETL PostgreSQL MongoDB Hadoop Terraform docker data modelling pipelines","must":["python","sql","spark","kafka","airflow"],"nice":["dbt","aws","gcp","bigquery","terraform","docker"],"cat":"Data"},
    "Product Manager":       {"desc":"product management agile scrum stakeholder management user research A/B testing data analysis Jira roadmap go-to-market metrics KPIs SQL figma communication leadership","must":["product management","agile","stakeholder management","data analysis"],"nice":["sql","figma","user research","a/b testing","jira","scrum"],"cat":"Product"},
    "DevOps Engineer":       {"desc":"docker kubernetes terraform ansible CI/CD Jenkins GitHub Actions AWS GCP Azure Linux bash Prometheus Grafana monitoring nginx python shell scripting microservices","must":["docker","kubernetes","ci/cd","aws","linux","terraform"],"nice":["ansible","prometheus","grafana","jenkins","azure","bash"],"cat":"Infrastructure"},
    "Backend Developer":     {"desc":"Python Java Node.js Go Django Flask FastAPI Spring Express REST GraphQL SQL PostgreSQL MongoDB Redis microservices docker git system design authentication","must":["python","sql","rest","git","docker"],"nice":["go","node.js","graphql","redis","mongodb","microservices"],"cat":"Engineering"},
    "Cloud Architect":       {"desc":"AWS GCP Azure Terraform Kubernetes microservices serverless lambda S3 EC2 networking security cost optimisation docker CI/CD system design databases Python","must":["aws","gcp","azure","terraform","kubernetes","system design"],"nice":["lambda","docker","microservices","python","networking"],"cat":"Infrastructure"},
    "Full Stack Developer":  {"desc":"React Node.js Python JavaScript TypeScript HTML CSS REST APIs SQL MongoDB docker git authentication deployment AWS CI/CD system design agile","must":["react","javascript","node.js","sql","html","css","git"],"nice":["typescript","python","mongodb","docker","aws","graphql"],"cat":"Engineering"},
    "UX/UI Designer":        {"desc":"Figma Sketch user research UX UI wireframing prototyping design systems accessibility HTML CSS usability testing information architecture visual design communication","must":["figma","ux","ui","user research"],"nice":["sketch","html","css","accessibility","prototyping"],"cat":"Design"},
    "NLP Engineer":          {"desc":"Python NLP transformers BERT GPT huggingface tensorflow pytorch text classification named entity recognition sentiment analysis machine learning deep learning scikit-learn pandas model deployment","must":["python","nlp","machine learning","tensorflow","pytorch"],"nice":["deep learning","model deployment","pandas","scikit-learn"],"cat":"Data"},
    "Site Reliability Eng":  {"desc":"Linux Python Kubernetes docker Prometheus Grafana CI/CD AWS monitoring automation bash incident response performance tuning Terraform microservices system design","must":["linux","python","kubernetes","docker","monitoring"],"nice":["aws","prometheus","grafana","terraform","bash","ci/cd"],"cat":"Infrastructure"},
    "Business Analyst":      {"desc":"data analysis SQL Excel Python Tableau Power BI statistics requirements gathering stakeholder management process improvement agile Jira communication data visualization reporting","must":["data analysis","sql","communication","stakeholder management"],"nice":["python","statistics","agile","jira","data visualization"],"cat":"Business"},
    "Cybersecurity Analyst": {"desc":"network security penetration testing vulnerability assessment Linux Python bash firewalls SIEM incident response compliance encryption cloud security AWS identity management risk assessment","must":["linux","python"],"nice":["aws","bash","encryption","compliance","docker"],"cat":"Security"},
}


class Contact(TypedDict):
    email: Optional[str]
    phone: Optional[str]
    linkedin: Optional[str]
    github: Optional[str]

class ParsedResume(TypedDict):
    raw: str
    sections: Dict[str, str]
    skills: List[str]
    contact: Contact
    yoe: int
    wc: int
    completeness: int

class MatchResult(TypedDict):
    role: str
    cat: str
    score: int
    tfidf: float
    skill_score: float
    must_match: List[str]
    must_miss: List[str]
    nice_match: List[str]
    nice_miss: List[str]

# ── NLP UTILS ─────────────────────────────────────────────────────────────────
EMAIL_RE = re.compile(r'[\w.+-]+@[\w-]+\.[a-z]{2,}', re.I)
PHONE_RE = re.compile(r'(\+?\d[\d\s\-().]{7,}\d)')
URL_RE   = re.compile(r'https?://\S+|www\.\S+', re.I)
YEAR_RE  = re.compile(r'\b(19|20)\d{2}\b')
SECTION_PAT = {
    "experience":     r"(work\s*experience|professional\s*experience|employment|experience)",
    "education":      r"(education|academic|qualification)",
    "skills":         r"(skills|technical\s*skills|core\s*competencies|technologies)",
    "projects":       r"(projects|personal\s*projects|key\s*projects)",
    "certifications": r"(certifications?|licenses?|credentials?)",
    "summary":        r"(summary|objective|profile|about)",
}

def extract_pdf(fbytes: bytes) -> str:
    try:
        import fitz
        doc = fitz.open(stream=fbytes, filetype="pdf")
        t = ""
        for p in doc:
            t += p.get_text() + "\n"
            for link in p.get_links():
                if "uri" in link and link["uri"]:
                    t += link["uri"] + "\n"
        doc.close(); return t.strip()
    except Exception: pass
    try:
        import pdfplumber, io as _io
        t = ""
        with pdfplumber.open(_io.BytesIO(fbytes)) as pdf:
            for p in pdf.pages:
                x = p.extract_text()
                if x: t += x + "\n"
                for link in getattr(p, "hyperlinks", []):
                    if "uri" in link and link["uri"]:
                        t += link["uri"] + "\n"
        return t.strip()
    except Exception: return ""

def clean(t: str) -> str:
    t = re.sub(r'\r\n|\r','\n',t); t = re.sub(r'[^\x20-\x7E\n]',' ',t)
    t = re.sub(r'\n{3,}','\n\n',t); t = re.sub(r'[ \t]{2,}',' ',t)
    return t.strip()

def extract_skills(t: str) -> List[str]:
    tl = t.lower()
    return [s for s in sorted(SKILL_VOCAB) if re.search(r'\b'+re.escape(s)+r'\b', tl)]

def extract_contact(t: str) -> Contact:
    em = EMAIL_RE.findall(t); ph = PHONE_RE.findall(t); ur = URL_RE.findall(t)
    ln_m = re.search(r'(?:https?://)?(?:www\.)?linkedin\.com/[^\s]+', t, re.I)
    gh_m = re.search(r'(?:https?://)?(?:www\.)?github\.com/[^\s]+', t, re.I)
    return {"email":em[0] if em else None,"phone":ph[0] if ph else None,
            "linkedin":ln_m.group(0) if ln_m else next((u for u in ur if 'linkedin' in u.lower()),None),
            "github":gh_m.group(0) if gh_m else next((u for u in ur if 'github' in u.lower()),None)}

def extract_sections(t: str) -> Dict[str, str]:
    lines=t.split('\n'); secs={k:[] for k in SECTION_PAT}; secs["other"]=[]; cur="other"
    for line in lines:
        s=line.strip(); matched=False
        for sec,pat in SECTION_PAT.items():
            if re.match(pat,s,re.I) and len(s)<50: cur=sec; matched=True; break
        if not matched: secs[cur].append(line)
    return {k:'\n'.join(v).strip() for k,v in secs.items()}

def parse_resume(t: str) -> ParsedResume:
    secs=extract_sections(t); sk=extract_skills(t); co=extract_contact(t)
    yrs=[int(y) for y in YEAR_RE.findall(t)]
    yoe=(max(yrs)-min(yrs)) if len(yrs)>=2 else 0
    wc=len(t.split())
    score=min(100,int(bool(co["email"])*10+bool(co["phone"])*5+bool(co["linkedin"])*10+
        bool(secs["summary"].strip())*10+bool(secs["experience"].strip())*20+
        bool(secs["education"].strip())*15+bool(secs["skills"].strip())*15+
        bool(secs["projects"].strip())*10+min(len(sk),15)/15*5))
    return {"raw":t,"sections":secs,"skills":sk,"contact":co,"yoe":yoe,"wc":wc,"completeness":score}

def compute_matches(parsed: ParsedResume) -> List[MatchResult]:
    corpus=[parsed["raw"]]+[r["desc"] for r in JOB_ROLES.values()]
    vec=TfidfVectorizer(stop_words="english",ngram_range=(1,2),max_features=5000,sublinear_tf=True)
    mat=vec.fit_transform(corpus)
    cos=cosine_similarity(mat[0:1],mat[1:]).flatten()
    rsk=set(parsed["skills"]); out=[]
    for i,(role,meta) in enumerate(JOB_ROLES.items()):
        must=set(meta["must"]); nice=set(meta["nice"])
        mm=rsk&must; nm=rsk&nice
        ss=(len(mm)/max(len(must),1)*0.6+len(nm)/max(len(nice),1)*0.4)
        final=min(100,int((float(cos[i])*0.5+ss*0.5)*100))
        out.append({"role":role,"cat":meta["cat"],"score":final,
                    "tfidf":round(float(cos[i])*100,1),"skill_score":round(ss*100,1),
                    "must_match":sorted(mm),"must_miss":sorted(must-rsk),
                    "nice_match":sorted(nm),"nice_miss":sorted(nice-rsk)})
    return sorted(out,key=lambda x:x["score"],reverse=True)

def tags(items: List[str], cls: str) -> str:
    return " ".join(f'<span class="tag {cls}">{s}</span>' for s in items)

def irow(label: str, val: Any, ok: bool=True) -> None:
    c="#10b981" if ok else "#ef4444"
    st.markdown(f'<div style="margin-bottom:.4rem"><span style="color:#64748b;font-size:.78rem">{label}</span><br><span style="color:{c};font-size:.88rem">{val}</span></div>',unsafe_allow_html=True)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""<div style='padding:.75rem 0 .25rem'>
        <div style='font-family:Space Mono,monospace;font-size:1.15rem;font-weight:700;
        background:linear-gradient(135deg,#7c3aed,#06b6d4);-webkit-background-clip:text;-webkit-text-fill-color:transparent'>⚡ ResumeAI</div>
        <div style='color:#64748b;font-size:.78rem;margin-top:2px'>Job Match Engine</div></div>""",unsafe_allow_html=True)
    st.markdown("---")
    page=st.radio("Nav",["🏠 Home","📄 Resume Analyzer","🎯 Job Matcher","💡 Suggestions"],label_visibility="collapsed")
    st.markdown("---")
    hr=("parsed" in st.session_state); hm=("matches" in st.session_state)
    st.markdown(f"""<div style='font-size:.78rem;line-height:2'>
        <div>{'🟢' if hr else '⚪'} Resume loaded</div>
        <div>{'🟢' if hm else '⚪'} Matches computed</div></div>""",unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""<div style='color:#64748b;font-size:.76rem;line-height:1.7'>
        <b style='color:#94a3b8'>How it works</b><br>
        1. Upload resume (PDF/TXT)<br>2. Go to Resume Analyzer<br>3. Run Job Matcher<br>4. Read Suggestions</div>""",unsafe_allow_html=True)

# ── PAGE: HOME ────────────────────────────────────────────────────────────────
if "Home" in page:
    st.markdown('<div class="hero">AI Resume + Job Matcher</div>',unsafe_allow_html=True)
    st.markdown('<div class="sub">Upload your resume · Get match scores · Improve your profile</div>',unsafe_allow_html=True)
    c1,c2,c3=st.columns(3)
    for col,icon,title,desc in [(c1,"📄","Parse Resume","Upload PDF or paste text. Extracts skills, contact info, experience & more."),(c2,"🎯","Match Jobs","TF-IDF + cosine similarity scores your resume against 15 curated job roles."),(c3,"💡","Get Better","Personalised suggestions: missing skills, ATS keywords, formatting tips.")]:
        col.markdown(f'<div class="card card-l"><div style="font-size:1.8rem;margin-bottom:.4rem">{icon}</div><div style="font-family:Space Mono,monospace;font-weight:700;margin-bottom:.2rem">{title}</div><div style="color:#64748b;font-size:.84rem">{desc}</div></div>',unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""<div style='display:flex;flex-direction:column;gap:.75rem;padding:.5rem 0'>
        <div><span class='badge'>1</span>Go to <b>Resume Analyzer</b> and upload your resume</div>
        <div><span class='badge'>2</span>Go to <b>Job Matcher</b> to see match scores</div>
        <div><span class='badge'>3</span>Check <b>Suggestions</b> for personalised tips</div></div>""",unsafe_allow_html=True)

# ── PAGE: RESUME ANALYZER ─────────────────────────────────────────────────────
elif "Resume Analyzer" in page:
    st.markdown("## 📄 Resume Analyzer")
    st.markdown('<div class="sub">Upload your resume to extract skills, contact info, and a completeness score.</div>',unsafe_allow_html=True)
    tab_up,tab_paste=st.tabs(["📂 Upload File","✏️ Paste Text"])
    raw=""
    with tab_up:
        uploaded=st.file_uploader("Choose PDF or TXT",type=["pdf","txt"])
        if uploaded:
            if uploaded.type=="application/pdf": raw=extract_pdf(uploaded.read())
            else: raw=uploaded.read().decode("utf-8",errors="ignore")
    with tab_paste:
        pasted=st.text_area("Paste resume text here",height=200,placeholder="Paste your full resume…")
        if pasted.strip(): raw=pasted.strip()

    if raw:
        raw=clean(raw); parsed=parse_resume(raw)
        st.session_state["parsed"]=parsed; st.session_state.pop("matches",None)
        st.success("✅ Resume parsed! Head to **Job Matcher** to see your scores.")
        st.markdown("---")
        m1,m2,m3,m4=st.columns(4)
        m1.metric("Completeness",f"{parsed['completeness']}%"); m2.metric("Skills Found",len(parsed["skills"]))
        m3.metric("Approx. YoE",f"{parsed['yoe']} yrs"); m4.metric("Word Count",parsed["wc"])
        st.markdown("---")
        st.markdown("#### 👤 Contact Info")
        c=parsed["contact"]; cc1,cc2=st.columns(2)
        with cc1:
            irow("Email",c["email"] or "Not found",bool(c["email"]))
            irow("Phone",c["phone"] or "Not found",bool(c["phone"]))
        with cc2:
            irow("LinkedIn",c["linkedin"] or "Not found",bool(c["linkedin"]))
            irow("GitHub",c["github"] or "Not found",bool(c["github"]))
        st.markdown("---")
        st.markdown("#### 🛠 Extracted Skills")
        if parsed["skills"]:
            st.markdown(f'<div style="line-height:2.2">{tags(sorted(parsed["skills"]),"tg")}</div>',unsafe_allow_html=True)
        else:
            st.warning("No recognised skills found. Ensure your resume uses standard skill names.")
        st.markdown("---")
        st.markdown("#### 📂 Sections Detected")
        for sec,content in parsed["sections"].items():
            if content.strip() and sec!="other":
                with st.expander(f"📌 {sec.title()}  ({len(content.split())} words)"):
                    st.text(content[:600]+("…" if len(content)>600 else ""))
        st.markdown("---")
        st.markdown("#### 🎯 Profile Completeness")
        score=parsed["completeness"]
        colour="#10b981" if score>=70 else "#f59e0b" if score>=40 else "#ef4444"
        st.progress(score/100)
        st.markdown(f'<div style="color:{colour};font-family:Space Mono,monospace;font-size:1rem;margin-top:.2rem">{score}% complete</div>',unsafe_allow_html=True)
    elif "parsed" in st.session_state:
        st.info("Resume already loaded — re-upload or paste to replace.")
        st.metric("Skills in memory",len(st.session_state["parsed"]["skills"]))
    else:
        st.markdown('<div class="card" style="text-align:center;padding:3rem;color:#64748b"><div style="font-size:3rem;margin-bottom:1rem">📄</div><div style="font-family:Space Mono,monospace">Upload or paste your resume to get started</div></div>',unsafe_allow_html=True)

# ── PAGE: JOB MATCHER ─────────────────────────────────────────────────────────
elif "Job Matcher" in page:
    st.markdown("## 🎯 Job Matcher")
    st.markdown('<div class="sub">See how well your resume matches each role using TF-IDF + skill overlap scoring.</div>',unsafe_allow_html=True)
    if "parsed" not in st.session_state:
        st.warning("⚠️ Please upload and parse your resume in the **Resume Analyzer** tab first.")
        st.stop()
    parsed=cast(ParsedResume, st.session_state["parsed"])
    if "matches" not in st.session_state:
        with st.spinner("Computing match scores with TF-IDF…"):
            st.session_state["matches"]=compute_matches(parsed)
    results=cast(List[MatchResult], st.session_state["matches"])
    cats=sorted(set(r["cat"] for r in results))
    f1,f2,f3=st.columns([2,2,1])
    cat_f=f1.selectbox("Category",["All"]+cats)
    min_s=f2.slider("Min Score",0,100,0,5)
    top_n=f3.selectbox("Show Top",[5,10,15,"All"])
    filtered=[r for r in results if r["score"]>=min_s]
    if cat_f!="All": filtered=[r for r in filtered if r["cat"]==cat_f]
    if top_n!="All": filtered=filtered[:int(top_n)] # type: ignore
    st.markdown(f"**{len(filtered)} roles** · sorted by score"); st.markdown("---")
    for r in filtered:
        s=r["score"]; col="#10b981" if s>=70 else "#f59e0b" if s>=40 else "#ef4444"
        with st.expander(f"{r['role']}  ·  {r['cat']}  ·  {s}%",expanded=(s>=70)):
            left,right=st.columns([1,3])
            with left:
                st.markdown(f'<div style="text-align:center;padding:.5rem"><div style="font-family:Space Mono,monospace;font-size:2.4rem;font-weight:700;color:{col}">{s}%</div><div style="color:#64748b;font-size:.75rem">Match Score</div><br><div style="font-size:.75rem;color:#64748b">TF-IDF <b style="color:{col}">{r["tfidf"]}%</b></div><div style="font-size:.75rem;color:#64748b">Skill Fit <b style="color:{col}">{r["skill_score"]}%</b></div></div>',unsafe_allow_html=True)
            with right:
                if r["must_match"]: st.markdown("**✅ Required skills you have:**"); st.markdown(tags(r["must_match"],"tg"),unsafe_allow_html=True)
                if r["must_miss"]:  st.markdown("**❌ Required skills missing:**");  st.markdown(tags(r["must_miss"],"tm"),unsafe_allow_html=True)
                if r["nice_match"]: st.markdown("**⭐ Nice-to-have matched:**");      st.markdown(tags(r["nice_match"],"tb"),unsafe_allow_html=True)
                if r["nice_miss"]:  st.markdown("**💡 Nice-to-have gaps:**");         st.markdown(tags(r["nice_miss"][:5],"tc"),unsafe_allow_html=True)
    if filtered:
        st.markdown("---"); st.markdown("### 📊 Score Overview")
        try:
            import pandas as pd,altair as alt
            df=pd.DataFrame(filtered[:12])[["role","score","cat"]]
            chart=(alt.Chart(df).mark_bar(cornerRadiusTopLeft=4,cornerRadiusTopRight=4)
                .encode(x=alt.X("score:Q",scale=alt.Scale(domain=[0,100]),title="Match Score (%)"),
                        y=alt.Y("role:N",sort="-x",title=""),
                        color=alt.Color("cat:N",legend=alt.Legend(title="Category")),
                        tooltip=["role","score","cat"])
                .properties(height=min(400,len(filtered)*36+60)))
            st.altair_chart(chart,use_container_width=True)
        except Exception:
            for r in filtered[:10]: st.progress(r["score"]/100,text=f"{r['role']}  {r['score']}%")

# ── PAGE: SUGGESTIONS ─────────────────────────────────────────────────────────
elif "Suggestions" in page:
    st.markdown("## 💡 Resume Improvement Suggestions")
    st.markdown('<div class="sub">Personalised tips to make your resume stand out and pass ATS screening.</div>',unsafe_allow_html=True)
    if "parsed" not in st.session_state:
        st.warning("⚠️ Please upload and parse your resume in the **Resume Analyzer** tab first.")
        st.stop()
    parsed=cast(ParsedResume, st.session_state["parsed"]); results=cast(List[MatchResult], st.session_state.get("matches",[]))
    c=parsed["contact"]; secs=parsed["sections"]; sk=parsed["skills"]
    sugg={"critical":[],"improvements":[],"skills":[],"formatting":[],"ats":[]}
    if not c["email"]:    sugg["critical"].append("❌ No email address found — always include a professional email.")
    if not c["phone"]:    sugg["critical"].append("❌ No phone number detected — add a contact number.")
    if not secs["experience"].strip(): sugg["critical"].append("❌ Work experience section appears missing.")
    if not secs["education"].strip():  sugg["critical"].append("❌ Education section missing.")
    if parsed["wc"]<200:  sugg["critical"].append(f"❌ Resume too short ({parsed['wc']} words) — aim for 400–800.")
    if not c["linkedin"]: sugg["improvements"].append("🔗 Add LinkedIn profile URL for recruiter visibility.")
    if not c["github"]:   sugg["improvements"].append("🐙 Add GitHub profile to showcase technical work.")
    if not secs["summary"].strip():   sugg["improvements"].append("📝 Add a 2–3 sentence professional summary at the top.")
    if not secs["projects"].strip():  sugg["improvements"].append("🚀 Include a Projects section with 2–3 key achievements.")
    if not secs["certifications"].strip(): sugg["improvements"].append("🏆 List relevant certifications.")
    if parsed["wc"]>1200: sugg["improvements"].append(f"✂️ Resume is long ({parsed['wc']} words) — trim to 1 page if <5 yrs exp.")
    gaps=set()
    for r in results[:3]: gaps.update(r["must_miss"]); gaps.update(r["nice_miss"])
    gaps-=set(sk)
    for s in sorted(gaps)[:8]: sugg["skills"].append(f"📌 Consider learning/adding: **{s}**") # type: ignore
    sugg["formatting"]=["📐 Use consistent heading hierarchy.","📅 Consistent date format: 'Jan 2022 – Mar 2024'.","📏 Keep margins ≥ 0.5 inches, font ≥ 10pt.","🎨 Use a single accent colour sparingly."]
    sugg["ats"]=["🤖 Mirror exact keywords from the job description.","📄 Submit as PDF unless the posting asks for .docx.","🚫 Avoid tables, text boxes, columns — ATS parsers skip them.","📊 Quantify achievements: 'improved speed by 40%'.","🔑 Include the exact job title in your summary."]
    if results:
        tm=results[0]; col="#10b981" if tm["score"]>=70 else "#f59e0b" if tm["score"]>=40 else "#ef4444"
        mt=tags(tm["must_miss"],"tm") if tm["must_miss"] else ""
        st.markdown(f'<div class="card card-g" style="margin-bottom:1.5rem"><div style="font-family:Space Mono,monospace;font-size:.78rem;color:#64748b;margin-bottom:.2rem">YOUR BEST MATCH</div><div style="font-size:1.3rem;font-weight:700;color:{col}">{tm["role"]}</div><div style="color:{col};font-size:.95rem;margin:.2rem 0">{tm["score"]}% match</div>{"<div style=margin-top:.4rem>Missing: "+mt+"</div>" if mt else ""}</div>',unsafe_allow_html=True)
    cmap={"critical":"#ef4444","improvements":"#f59e0b","skills":"#7c3aed","formatting":"#06b6d4","ats":"#10b981"}
    clsmap={"critical":"card-r","improvements":"card-y","skills":"card-l","formatting":"card-b","ats":"card-g"}
    for title,key in [("🚨 Critical Issues","critical"),("📈 Key Improvements","improvements"),("🛠 Skills to Add","skills"),("📐 Formatting Tips","formatting"),("🤖 ATS Optimisation","ats")]:
        items=sugg[key]; cnt=len(items); ch=cmap[key]; cls=clsmap[key]
        with st.expander(f"{title} ({cnt})",expanded=(key in ("critical","improvements"))):
            if items:
                for item in items:
                    st.markdown(f'<div class="card {cls}" style="padding:.6rem 1rem;margin-bottom:.4rem">{item}</div>',unsafe_allow_html=True)
            else:
                st.markdown('<div style="color:#64748b;padding:.5rem">✨ No issues found here.</div>',unsafe_allow_html=True)
    st.markdown("---")
    report="\n".join(["# Resume Improvement Report",f"Completeness:{parsed['completeness']}%  |  Skills:{len(sk)}  |  Words:{parsed['wc']}",
        *[f"\n## {t}\n"+"\n".join(f"- {i}" for i in sugg[k]) for t,k in [("Critical","critical"),("Improvements","improvements"),("Skills","skills"),("Formatting","formatting"),("ATS","ats")]]])
    st.download_button("⬇️ Download Report (.txt)",data=report,file_name="resume_suggestions.txt",mime="text/plain")
