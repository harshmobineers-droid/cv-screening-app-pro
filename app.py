# app.py — CV Screening Pro (Role-wise JD, Ranking, Keywords, Backup, Tracker; No ATS) + Requirement Fit
import io, re, math, tempfile, json, sqlite3, hashlib, zipfile, textwrap
from datetime import datetime
from typing import List, Dict, Tuple

import streamlit as st
import pandas as pd
import numpy as np
import pdfplumber
import docx2txt
import altair as alt
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import cm

st.set_page_config(page_title="HR Mobineers – CV Screening Pro", page_icon="📄", layout="wide", initial_sidebar_state="expanded")

STYLES = """
<style>
.block-container { padding-top: 0.8rem; padding-bottom: 2rem; }
.chip { display:inline-block; padding:4px 10px; border-radius:999px; margin:4px 6px 0 0; font-size:12px; background:#eef2ff; color:#3730a3; }
.small { color:#64748b; font-size:0.85rem; }
.kw { display:inline-block; padding:3px 8px; border-radius:10px; margin:3px 6px 0 0; font-size:12px; background:#f1f5f9; color:#0f172a; }
.kw.missing { background:#fff1f2; color:#9f1239; }
</style>
"""
st.markdown(STYLES, unsafe_allow_html=True)

# ------------------ DB ------------------
DB_PATH = 'data.db'

def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute('PRAGMA journal_mode=WAL;')
    return conn

def init_db():
    conn = get_conn(); cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS roles(
            role TEXT PRIMARY KEY,
            jd TEXT NOT NULL,
            created_at TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS runs(
            run_id TEXT PRIMARY KEY,
            ts TEXT,
            role TEXT,
            jd_hash TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS results(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT,
            ts TEXT,
            resume_name TEXT,
            role TEXT,
            score REAL,
            skills_match REAL,
            exp_years REAL,
            exp_score REAL,
            edu_score REAL,
            jd_match REAL,
            matched TEXT,
            missing TEXT,
            cv_keywords TEXT,
            jd_keywords TEXT,
            notes TEXT,
            tags TEXT,
            status TEXT,
            interview_date TEXT,
            location TEXT,
            education_text TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS audit(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT,
            action TEXT,
            details TEXT
        )
    """)
    conn.commit(); return conn


def log_action(action: str, details: Dict):
    conn = get_conn(); cur = conn.cursor()
    cur.execute('INSERT INTO audit (ts, action, details) VALUES (?,?,?)', (datetime.utcnow().isoformat(), action, json.dumps(details)))
    conn.commit(); conn.close()

# ------------------ NLP helpers ------------------
STOPWORDS = set([s.strip() for s in """
a,an,the,of,in,on,for,with,and,or,to,from,by,at,as,is,are,was,were,be,been,being,this,that,these,those,will,shall,can,could,should,would,may,might,about,into,over,per,via,within,without,across,through,up,down,out,off,so,if,then,than,too,very,more,most,least,not,no,yes,also,using,use,used,including,include,includes,ability,experience,years,year,responsibilities,responsibility,candidate,role,job,work,working
""".split(',')])

DEGREE_PAT = re.compile(r"\b(b\.tech|btech|b\.sc|bsc|bca|be|mca|m\.tech|mtech|b\.e|m\.e)\b", re.I)
YEARS_PAT = re.compile(r"(\d{1,2})\+?\s*(years|yrs)", re.I)


def clean_text(t: str) -> str:
    if not t: return ""
    t = t.replace("\u00A0", " ")
    t = re.sub(r"[\r\n]+", " ", t)
    t = re.sub(r"[^a-zA-Z0-9+#\./\- ]", " ", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()


def tokenize(t: str) -> List[str]:
    t = clean_text(t).lower()
    toks = re.split(r"[^a-z0-9+#\./\-]+", t)
    return [w for w in toks if w and w not in STOPWORDS and len(w)>1]


def term_freq(tokens: List[str]) -> Dict[str, float]:
    tf = {}
    for t in tokens: tf[t] = tf.get(t, 0.0) + 1.0
    total = float(len(tokens) or 1)
    for k in list(tf.keys()): tf[k] = tf[k] / total
    return tf


def inverse_doc_freq(doc_tokens: List[List[str]]) -> Dict[str, float]:
    N = len(doc_tokens)
    df = {}
    for arr in doc_tokens:
        for t in set(arr):
            df[t] = df.get(t, 0) + 1
    idf = {}
    for t,d in df.items(): idf[t] = math.log((N+1)/(d+0.5)) + 1.0
    return idf


def build_vector(tf: Dict[str, float], idf: Dict[str, float]) -> Dict[str, float]:
    return {t: tf.get(t, 0.0) * idf.get(t, 0.0) for t in tf.keys()}


def cosine_sim(v1: Dict[str, float], v2: Dict[str, float]) -> float:
    keys = set(v1.keys()) | set(v2.keys())
    dot = sum(v1.get(k,0.0)*v2.get(k,0.0) for k in keys)
    n1 = math.sqrt(sum((v1.get(k,0.0))**2 for k in keys))
    n2 = math.sqrt(sum((v2.get(k,0.0))**2 for k in keys))
    if n1==0.0 or n2==0.0: return 0.0
    return dot/(n1*n2)


def top_keywords(tokens: List[str], topn:int=20)->List[str]:
    tf = term_freq(tokens)
    return [w for (w,_) in sorted(tf.items(), key=lambda x:x[1], reverse=True)[:topn]]


def extract_years(text:str)->float:
    yrs = [int(m[0]) for m in YEARS_PAT.findall(text or "")]
    return float(max(yrs)) if yrs else 0.0


def extract_education(text:str)->str:
    hits = DEGREE_PAT.findall(text or "")
    uniq = sorted(set([h.lower().replace('.','') for h in hits]))
    if not uniq: return ""
    canon = []
    for h in uniq:
        if 'btech' in h: canon.append('B.Tech')
        elif 'bsc' in h: canon.append('BSc')
        elif 'bca' in h: canon.append('BCA')
        elif h=='be': canon.append('BE')
        elif 'mtech' in h: canon.append('M.Tech')
        elif 'mca' in h: canon.append('MCA')
        elif h=='me': canon.append('ME')
    return ', '.join(sorted(set(canon)))

# ------------------ Parsers ------------------

def parse_pdf(uploaded_file)->str:
    with pdfplumber.open(io.BytesIO(uploaded_file.getvalue())) as pdf:
        texts=[]
        for p in pdf.pages:
            try: texts.append(p.extract_text() or "")
            except: pass
    return clean_text("\n".join(texts))


def parse_docx(uploaded_file)->str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
        tmp.write(uploaded_file.getbuffer()); tmp_path = tmp.name
    try:
        text = docx2txt.process(tmp_path) or ""
    finally:
        try:
            import os; os.remove(tmp_path)
        except: pass
    return clean_text(text)


def file_to_text(uploaded_file)->str:
    name = (uploaded_file.name or "").lower()
    if name.endswith(".pdf"): return parse_pdf(uploaded_file)
    if name.endswith(".docx"): return parse_docx(uploaded_file)
    raise ValueError(f"Unsupported file: {uploaded_file.name}")

# ------------------ Role presets (added: DBA, SQL Developer, QA Tester, iOS Tester) ------------------
DEFAULT_ROLES = {
    "Data Analyst": "Responsibilities: SQL, Excel, dashboards (Power BI/Tableau), Python basics, data cleaning, EDA, reporting. Experience: 2+ years.",
    "Backend Developer": "Responsibilities: APIs, databases, server-side frameworks (Django/Node), testing, performance. Experience: 3+ years.",
    "HR Manager": "Responsibilities: recruitment, employee relations, compliance, HR analytics, stakeholder mgmt. Experience: 5+ years.",
    "Sales Executive": "Responsibilities: lead gen, CRM (Salesforce/HubSpot), pipeline mgmt, negotiation, targets. Experience: 2+ years.",
    "DBA": "Responsibilities: SQL Server administration (backup/restore, HA/DR, security), performance tuning (DMVs, plans), automation (SQL Agent/PowerShell). Experience: 5+ years.",
    "SQL Developer": "Responsibilities: T‑SQL (stored procedures, functions, triggers), ETL (SSIS), reporting (SSRS), performance tuning, version control (Git). Experience: 3+ years.",
    "QA Tester": "Responsibilities: Test cases/plans, defect tracking (JIRA), manual & automation testing (Selenium/TestNG or PyTest), API testing (Postman), CI (Jenkins). Experience: 2+ years.",
    "iOS Tester": "Responsibilities: iOS app testing (Xcode, XCTest/XCUITest), device/simulator testing, bug tracking (JIRA), performance profiling (Instruments), optional Appium. Experience: 2+ years."
}

# ------------------ Scoring ------------------

def compute_scores(jd_text:str, cv_text:str)->Dict[str,float]:
    jd_tokens = tokenize(jd_text)
    cv_tokens = tokenize(cv_text)
    idf = inverse_doc_freq([jd_tokens, cv_tokens])
    jd_vec = build_vector(term_freq(jd_tokens), idf)
    cv_vec = build_vector(term_freq(cv_tokens), idf)
    jd_match = max(0.0, min(1.0, cosine_sim(jd_vec, cv_vec)))

    jd_kws = set(top_keywords(jd_tokens, 30))
    cv_kws = set(top_keywords(cv_tokens, 50))
    inter = jd_kws & cv_kws
    skills_match = (len(inter) / max(1, len(jd_kws)))

    jd_req_yrs = extract_years(jd_text)
    cv_yrs = extract_years(cv_text)
    exp_score = min(cv_yrs/jd_req_yrs, 1.0) if jd_req_yrs>0 else min(cv_yrs/10.0, 1.0)

    edu_text = extract_education(cv_text)
    edu_score = 1.0 if edu_text else 0.5

    w_sk, w_exp, w_edu, w_jd = st.session_state.get('weights', (0.35,0.30,0.10,0.25))
    final_score = (skills_match*w_sk) + (exp_score*w_exp) + (edu_score*w_edu) + (jd_match*w_jd)

    return {
        "jd_match": jd_match,
        "skills_match": skills_match,
        "exp_years": cv_yrs,
        "exp_score": exp_score,
        "edu_score": edu_score,
        "final_score": final_score,
        "jd_keywords": list(jd_kws),
        "cv_keywords": list(cv_kws),
        "matched_keywords": list(sorted(inter)),
        "missing_keywords": list(sorted(jd_kws - inter)),
        "education_text": edu_text
    }

# ------------------ Requirement Fit (role-aware) ------------------
# Rule Types: min_years, presence_any

REQ_RULES = {
    "DBA": [
        {"Requirement": "Total experience (5+ yrs)", "Type": "min_years", "Min": 5},
        {"Requirement": "HADR/Failover", "Type": "presence_any", "Keywords": ["always on","availability group","log shipping","mirroring","cluster","clustering","replication","failover","hadr"]},
        {"Requirement": "Backup & Maintenance", "Type": "presence_any", "Keywords": ["backup","restore","maintenance plan","point-in-time","pitr","recovery model"]},
        {"Requirement": "Performance tuning/DMVs", "Type": "presence_any", "Keywords": ["dmv","execution plan","query store","index tuning","performance tuning","deadlock","blocking"]},
        {"Requirement": "Security & Automation", "Type": "presence_any", "Keywords": ["security","roles","permissions","auditing","sql agent","powershell","job"]},
    ],
    "SQL Developer": [
        {"Requirement": "Total experience (3+ yrs)", "Type": "min_years", "Min": 3},
        {"Requirement": "Core T‑SQL", "Type": "presence_any", "Keywords": ["t-sql","stored procedure","function","trigger","view","cte"]},
        {"Requirement": "ETL/Reporting", "Type": "presence_any", "Keywords": ["ssis","ssrs","etl","tabular","report"]},
        {"Requirement": "Perf tuning", "Type": "presence_any", "Keywords": ["query optimization","execution plan","index","statistics"]},
        {"Requirement": "Version control/CI", "Type": "presence_any", "Keywords": ["git","azure devops","jenkins","github actions"]},
    ],
    "QA Tester": [
        {"Requirement": "Total experience (2+ yrs)", "Type": "min_years", "Min": 2},
        {"Requirement": "Manual QA", "Type": "presence_any", "Keywords": ["test cases","test plan","stlc","sdlc","defect","bug"]},
        {"Requirement": "Automation (Web)", "Type": "presence_any", "Keywords": ["selenium","webdriver","testng","pytest","page object"]},
        {"Requirement": "API testing", "Type": "presence_any", "Keywords": ["postman","rest assured","api testing"]},
        {"Requirement": "CI/CD & Tracking", "Type": "presence_any", "Keywords": ["jenkins","jira","azure devops"]},
    ],
    "iOS Tester": [
        {"Requirement": "Total experience (2+ yrs)", "Type": "min_years", "Min": 2},
        {"Requirement": "iOS tooling", "Type": "presence_any", "Keywords": ["xcode","xctest","xcuittest","instruments","simulator","device testing"]},
        {"Requirement": "Automation (Mobile)", "Type": "presence_any", "Keywords": ["appium","xcui","automation"]},
        {"Requirement": "Bug tracking", "Type": "presence_any", "Keywords": ["jira","bug","defect"]},
        {"Requirement": "Swift/Obj‑C basics", "Type": "presence_any", "Keywords": ["swift","objective-c"]},
    ],
}

GENERIC_RULES = [
    {"Requirement": "Total experience (2+ yrs)", "Type": "min_years", "Min": 2},
    {"Requirement": "Core skills present", "Type": "presence_any", "Keywords": ["sql","python","excel","dashboard","api","testing","git"]},
]

def find_keywords(text: str, kws: List[str]) -> List[str]:
    low = (text or "").lower(); found = []
    for k in kws:
        if k.lower() in low: found.append(k)
    return sorted(list(set(found)))


def eval_min_years(text: str, min_years: int) -> Tuple[str,str]:
    yrs = [int(m[0]) for m in YEARS_PAT.findall(text or "")]
    if yrs:
        mx = max(yrs)
        return ("✅" if mx >= min_years else "❌", f"found {mx} yrs")
    return ("❓", "years not found")


def eval_presence_any(text: str, keywords: List[str]) -> Tuple[str,str]:
    hits = find_keywords(text, keywords)
    if hits:
        return ("✅", ", ".join(hits))
    return ("❌", "not found")

EVAL_MAP = {
    'min_years': lambda t, cfg: eval_min_years(t, cfg.get('Min', 0)),
    'presence_any': lambda t, cfg: eval_presence_any(t, cfg.get('Keywords', [])),
}


def build_requirement_fit(resume_texts: Dict[str,str], role: str) -> pd.DataFrame:
    rules = REQ_RULES.get(role, GENERIC_RULES)
    rows = []
    for req in rules:
        row = { 'Requirement': req['Requirement'] }
        rtype = req['Type']
        for cand, text in resume_texts.items():
            status, evidence = EVAL_MAP[rtype](text, req)
            row[cand] = f"{status} {evidence}"
        rows.append(row)
    return pd.DataFrame(rows)

# ------------------ INIT UI ------------------
init_db()
with st.sidebar:
    st.header("⚙️ Settings")
    w_sk = st.slider("Weight: Skills", 0.0, 1.0, 0.35, 0.05)
    w_exp = st.slider("Weight: Experience", 0.0, 1.0, 0.30, 0.05)
    w_edu = st.slider("Weight: Education", 0.0, 1.0, 0.10, 0.05)
    w_jd  = st.slider("Weight: JD Similarity", 0.0, 1.0, 0.25, 0.05)
    total = w_sk + w_exp + w_edu + w_jd
    if abs(total-1.0)>1e-6:
        st.warning(f"Weights sum to {total:.2f}. Normalizing.")
        s = total if total>0 else 1.0
        w_sk, w_exp, w_edu, w_jd = [x/s for x in [w_sk, w_exp, w_edu, w_jd]]
    st.session_state['weights'] = (w_sk, w_exp, w_edu, w_jd)

    st.divider(); st.subheader("Backup")
    if st.button("⬇️ Export Backup (ZIP)"):
        from io import BytesIO
        data = io.BytesIO()
        # compute backup
        conn = get_conn()
        df_runs = pd.read_sql_query('SELECT * FROM runs', conn)
        df_results = pd.read_sql_query('SELECT * FROM results', conn)
        df_roles = pd.read_sql_query('SELECT * FROM roles', conn)
        df_audit = pd.read_sql_query('SELECT * FROM audit', conn)
        with zipfile.ZipFile(data, 'w', zipfile.ZIP_DEFLATED) as z:
            z.writestr('runs.csv', df_runs.to_csv(index=False))
            z.writestr('results.csv', df_results.to_csv(index=False))
            z.writestr('roles.csv', df_roles.to_csv(index=False))
            z.writestr('audit.csv', df_audit.to_csv(index=False))
        data.seek(0)
        st.download_button("Download backup.zip", data=data.getvalue(), file_name="cv_screening_backup.zip", mime="application/zip")

left, right = st.columns([0.75, 0.25])
with left:
    st.markdown("### 📄 HR Mobineers – CV Screening Pro")
    st.caption("Role-wise JD matching • Scoring & Ranking • Keyword extraction • Bulk screening • Notes/Tags • Tracker • Analytics • Backup (No ATS)")
with right:
    st.markdown("<div class='small' style='text-align:right;'>Runs on Streamlit Cloud</div>", unsafe_allow_html=True)

# ------------------ Roles & JD ------------------
conn = get_conn(); cur = conn.cursor()
for r, j in DEFAULT_ROLES.items():
    cur.execute('INSERT OR IGNORE INTO roles(role,jd,created_at) VALUES (?,?,?)', (r, j, datetime.utcnow().isoformat()))
conn.commit(); conn.close()

conn = get_conn()
roles_df = pd.read_sql_query('SELECT role,jd FROM roles ORDER BY role', conn)
conn.close()

role_names = roles_df['role'].tolist() + ['Custom']
role = st.selectbox("Select Job Role", role_names, index=0)

if role != 'Custom':
    jd_text = st.text_area("Job Description (editable)", value=roles_df[roles_df['role']==role]['jd'].values[0], height=180)
else:
    jd_text = st.text_area("Job Description (editable)", value='', height=180, placeholder="Paste or type JD here...")

with st.expander("Manage Roles"):
    colr1, colr2 = st.columns([0.5,0.5])
    with colr1: new_role = st.text_input("Role name")
    with colr2: new_jd = st.text_area("Role JD", height=120)
    if st.button("Save/Update Role"):
        if new_role and new_jd:
            conn = get_conn(); cur = conn.cursor()
            cur.execute("INSERT INTO roles(role,jd,created_at) VALUES (?,?,?) ON CONFLICT(role) DO UPDATE SET jd=excluded.jd", (new_role, new_jd, datetime.utcnow().isoformat()))
            conn.commit(); conn.close(); st.success(f"Saved role: {new_role}")
            log_action('role_save', {'role': new_role})
        else:
            st.warning("Enter role name and JD.")

# Optional JD upload
jd_up = st.file_uploader("Or upload JD (PDF/DOCX/TXT)", type=["pdf","docx","txt"], accept_multiple_files=False)
if jd_up is not None:
    try:
        if jd_up.name.lower().endswith('.pdf'): jd_text = parse_pdf(jd_up)
        elif jd_up.name.lower().endswith('.docx'): jd_text = parse_docx(jd_up)
        else: jd_text = jd_up.getvalue().decode('utf-8', errors='ignore')
        st.info("JD replaced by uploaded content.")
    except Exception as e:
        st.error(f"Failed to parse JD: {e}")

# ------------------ Upload Resumes ------------------
files = st.file_uploader("Upload Resumes (PDF/DOCX)", type=["pdf","docx"], accept_multiple_files=True)

# Filters
with st.expander("Filters (apply after screening)"):
    f_min_exp  = st.slider("Min years of experience", 0, 30, 0)
    f_location = st.text_input("Location contains (optional)")
    f_degree   = st.multiselect("Education contains", ["B.Tech","BSc","BCA","BE","M.Tech","MCA","ME"], [])
    f_skill    = st.text_input("Must include skill (e.g., SQL, Power BI)")

run = st.button("🚀 Analyze & Rank", type="primary", use_container_width=True)

# ------------------ Analyze ------------------
if run:
    if not jd_text.strip():
        st.warning("Please enter or upload a Job Description."); st.stop()
    if not files:
        st.warning("Please upload at least one resume."); st.stop()

    progress = st.progress(0, text="Parsing resumes…")
    rows = []
    for i, f in enumerate(files, start=1):
        try: text = file_to_text(f)
        except Exception: text = ""
        scores = compute_scores(jd_text, text)
        rows.append({
            'Resume': f.name,
            'Score(%)': round(scores['final_score']*100, 1),
            'SkillsMatch(0-1)': round(scores['skills_match'], 3),
            'JDMatch(0-1)': round(scores['jd_match'], 3),
            'ExpYears': round(scores['exp_years'], 1),
            'ExpScore(0-1)': round(scores['exp_score'], 3),
            'Education': scores['education_text'],
            'Matched': ", ".join(scores['matched_keywords']),
            'Missing': ", ".join(scores['missing_keywords']),
            '_matched_list': scores['matched_keywords'],
            '_missing_list': scores['missing_keywords'],
            '_cv_keywords': scores['cv_keywords'],
            '_jd_keywords': scores['jd_keywords'],
            '_raw_text': text,
            'Notes': '', 'Status': '—', 'InterviewDate': '', 'Location': ''
        })
        progress.progress(i/len(files), text=f"Processed: {f.name}")

    df = pd.DataFrame(rows).sort_values(by=['Score(%)','ExpYears'], ascending=[False, False]).reset_index(drop=True)

    # Apply filters
    if f_min_exp > 0: df = df[df['ExpYears'] >= f_min_exp]
    if f_location: df = df[df['Location'].str.contains(f_location, case=False, na=False)]
    if f_degree:
        pat = '|'.join([re.escape(d) for d in f_degree])
        df = df[df['Education'].str.contains(pat, case=False, na=False)]
    if f_skill: df = df[df['Matched'].str.contains(f_skill, case=False, na=False)]

    st.subheader("Results & Ranking")
    st.dataframe(
        df.drop(columns=['_matched_list','_missing_list','_cv_keywords','_jd_keywords','_raw_text']),
        use_container_width=True, height=420,
        column_config={'Score(%)': st.column_config.ProgressColumn("Score", min_value=0, max_value=100)}
    )

    # Save run
    run_id = hashlib.md5((datetime.utcnow().isoformat()+role).encode()).hexdigest()[:10]
    conn = get_conn(); cur = conn.cursor()
    cur.execute('INSERT INTO runs(run_id,ts,role,jd_hash) VALUES (?,?,?,?)', (run_id, datetime.utcnow().isoformat(), role, hashlib.md5(jd_text.encode()).hexdigest()))
    for _, r in df.iterrows():
        cur.execute("INSERT INTO results(run_id, ts, resume_name, role, score, skills_match, exp_years, exp_score, edu_score, jd_match, matched, missing, cv_keywords, jd_keywords, notes, tags, status, interview_date, location, education_text) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, datetime.utcnow().isoformat(), r['Resume'], role, float(r['Score(%)']), float(r['SkillsMatch(0-1)']), float(r['ExpYears']), float(r['ExpScore(0-1)']), float(1.0 if r['Education'] else 0.5), float(r['JDMatch(0-1)']), json.dumps(r['_matched_list']), json.dumps(r['_missing_list']), json.dumps(r['_cv_keywords']), json.dumps(r['_jd_keywords']), r['Notes'], '', r['Status'], r['InterviewDate'], r['Location'], r['Education']))
    conn.commit(); conn.close(); log_action('analyze_run', {'run_id': run_id, 'role': role, 'n': len(df)})

    # Downloads
    csv_bytes = df.drop(columns=['_matched_list','_missing_list','_cv_keywords','_jd_keywords','_raw_text']).to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download Results (CSV)", data=csv_bytes, file_name=f"results_{role}_{run_id}.csv", mime="text/csv")

    pdf_bytes = summary_pdf(df, role, jd_text)
    st.download_button("⬇️ Download Summary (PDF)", data=pdf_bytes, file_name=f"summary_{role}_{run_id}.pdf", mime="application/pdf")

    with io.BytesIO() as output:
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.drop(columns=['_matched_list','_missing_list','_cv_keywords','_jd_keywords','_raw_text']).to_excel(writer, sheet_name='Summary', index=False)
            detail = df.copy(); detail['CVKeywords'] = detail['_cv_keywords'].apply(lambda x: ", ".join(x)); detail['JDKeywords'] = detail['_jd_keywords'].apply(lambda x: ", ".join(x))
            detail = detail.drop(columns=['_matched_list','_missing_list','_cv_keywords','_jd_keywords','_raw_text'])
            detail.to_excel(writer, sheet_name='Detail', index=False)
        st.download_button("⬇️ Download Report (Excel)", data=output.getvalue(), file_name=f"report_{role}_{run_id}.xlsx", mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

    st.divider()
    st.subheader("Notes, Tags & Status")
    edit_df = df[['Resume','Score(%)','ExpYears','Education','Location','Notes','Status','InterviewDate']].copy()
    edit_df = st.data_editor(edit_df, use_container_width=True, num_rows='dynamic', key='editor')
    if st.button("💾 Save Notes/Status"):
        conn = get_conn(); cur = conn.cursor()
        for _, r in edit_df.iterrows():
            cur.execute('UPDATE results SET notes=?, status=?, interview_date=?, location=? WHERE run_id=? AND resume_name=?', (r.get('Notes',''), r.get('Status',''), str(r.get('InterviewDate','')), r.get('Location',''), run_id, r['Resume']))
        conn.commit(); conn.close(); log_action('notes_update', {'run_id': run_id, 'rows': len(edit_df)})
        st.success("Saved notes/status.")

    st.divider();
    tab1, tab2 = st.tabs(["📈 Analytics", "📑 Requirement Fit"])
    with tab1:
        st.subheader("Analytics (this run)")
        chart_df = df.copy(); chart_df['Name'] = chart_df['Resume'].apply(lambda s: s.rsplit('.',1)[0])
        c1, c2 = st.columns(2)
        with c1:
            score_chart = alt.Chart(chart_df).mark_bar(color="#0ea5e9").encode(x=alt.X('Name:N', sort='-y'), y=alt.Y('Score(%) :Q')).properties(height=300)
            st.altair_chart(score_chart, use_container_width=True)
        with c2:
            kw_count = chart_df.apply(lambda r: len(r['_matched_list']), axis=1)
            chart_kw = alt.Chart(pd.DataFrame({'Name':chart_df['Name'], 'MatchedKW':kw_count})).mark_bar(color="#6366f1").encode(x=alt.X('Name:N', sort='-y'), y=alt.Y('MatchedKW:Q')).properties(height=300)
            st.altair_chart(chart_kw, use_container_width=True)
        agg_missing = {}
        for lst in df['_missing_list']:
            for k in lst: agg_missing[k] = agg_missing.get(k,0)+1
        if agg_missing:
            miss_df = pd.DataFrame(sorted(agg_missing.items(), key=lambda x:x[1], reverse=True)[:20], columns=['Keyword','Count'])
            st.bar_chart(miss_df.set_index('Keyword'))

    with tab2:
        st.caption("Evidence-based requirement-by-requirement matrix (role aware).")
        resume_texts = { row['Resume']: row['_raw_text'] for _, row in df.iterrows() }
        req_df = build_requirement_fit(resume_texts, role)
        st.dataframe(req_df, use_container_width=True, height=400)
        csv = req_df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download Requirement Fit (CSV)", data=csv, file_name=f"requirement_fit_{role}_{run_id}.csv", mime="text/csv")
        html = req_df.to_html(index=False)
        st.download_button("⬇️ Download Requirement Fit (HTML)", data=html, file_name=f"requirement_fit_{role}_{run_id}.html", mime="text/html")

# ------------------ Tracker & History ------------------
st.markdown('---'); st.subheader('📅 Application Tracker & History')
conn = get_conn(); all_results = pd.read_sql_query('SELECT * FROM results ORDER BY ts DESC', conn); conn.close()
if not all_results.empty:
    display = all_results[['ts','run_id','resume_name','role','score','exp_years','education_text','status','interview_date','location','notes']].copy()
    display.columns = ['Timestamp','RunID','Resume','Role','Score(%)','ExpYears','Education','Status','InterviewDate','Location','Notes']
    st.dataframe(display, use_container_width=True, height=360)
    colf1, colf2, colf3 = st.columns(3)
    with colf1: role_filter = st.selectbox('Filter by role', ['All'] + sorted(display['Role'].unique().tolist()))
    with colf2: status_filter = st.selectbox('Filter by status', ['All'] + sorted([s for s in display['Status'].dropna().unique().tolist() if s]))
    with colf3: min_score = st.slider('Min score (%)', 0, 100, 0)
    df_f = display.copy()
    if role_filter!='All': df_f = df_f[df_f['Role']==role_filter]
    if status_filter!='All': df_f = df_f[df_f['Status']==status_filter]
    df_f = df_f[df_f['Score(%)']>=min_score]
    st.dataframe(df_f, use_container_width=True, height=320)
    total = len(display); shortlisted = len(display[display['Status'].str.contains('Shortlist', case=False, na=False)]); rejected = len(display[display['Status'].str.contains('Reject', case=False, na=False)])
    ratio = f"{shortlisted}/{rejected or 1}"; st.caption(f"Total CVs screened: **{total}** • Shortlisted vs Rejected ratio: **{ratio}**")
else:
    st.info('No history yet. Run screening to populate tracker.')

# ------------------ Smart Suggestions ------------------
st.markdown('---'); st.subheader('🧠 Smart Suggestions')
with st.expander('Skill Gap & Training Suggestions (select a run)'):
    conn = get_conn(); run_ids = pd.read_sql_query('SELECT DISTINCT run_id FROM results ORDER BY ts DESC', conn)['run_id'].tolist(); conn.close()
    if run_ids:
        sel_run = st.selectbox('Run ID', run_ids)
        conn = get_conn(); rset = pd.read_sql_query('SELECT resume_name, matched, missing FROM results WHERE run_id=?', conn, params=(sel_run,)); conn.close()
        if not rset.empty:
            agg = {}; [agg.__setitem__(k, agg.get(k,0)+1) for _, row in rset.iterrows() for k in json.loads(row['missing'] or '[]')]
            top_miss = sorted(agg.items(), key=lambda x:x[1], reverse=True)[:10]
            if top_miss:
                st.write('**Top Missing Skills:** ', ", ".join([f"{k} ({c})" for k,c in top_miss]))
                links = [f"- {k}: [Coursera](https://www.coursera.org/search?query={k.replace(' ','+')}) · [Udemy](https://www.udemy.com/courses/search/?q={k.replace(' ','+')})" for k,_ in top_miss[:5]]
                st.markdown('**Suggested Courses:**\n' + "\n".join(links))
            else:
                st.info('No significant skill gaps detected.')

# ------------------ Interview Questions ------------------
st.markdown('---'); st.subheader('🧾 Interview Question Generator (Bonus)')
with st.expander('Generate questions using JD + CV keywords'):
    conn = get_conn(); last_run = pd.read_sql_query('SELECT run_id FROM runs ORDER BY ts DESC LIMIT 1', conn); conn.close()
    if not last_run.empty:
        conn = get_conn(); det = pd.read_sql_query('SELECT resume_name, matched, missing FROM results WHERE run_id=?', conn, params=(last_run['run_id'].iloc[0],)); conn.close()
        target = st.selectbox('Select resume', det['resume_name'].tolist())
        row = det[det['resume_name']==target].iloc[0]
        matched = json.loads(row['matched'] or '[]'); missing = json.loads(row['missing'] or '[]')
        qs = []
        for k in matched[:5]:
            qs.append(f'Explain a project where you used {k}. What was the objective and outcome?')
            qs.append(f'What best practices do you follow when working with {k}?')
        for k in missing[:3]:
            qs.append(f'You have limited exposure to {k}. How would you ramp up quickly if the role requires it?')
        st.write("\n".join(qs))
        st.download_button('⬇️ Download Questions (TXT)', data="\n".join(qs).encode('utf-8'), file_name=f"questions_{target}.txt")
    else:
        st.info('Run screening to generate questions.')
