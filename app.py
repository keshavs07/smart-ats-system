from flask import Flask, render_template, request, redirect
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import sqlite3
import os

app = Flask(__name__)
model = SentenceTransformer('all-MiniLM-L6-v2')


# -----------------------
# DATABASE SETUP
# -----------------------
def init_db():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            required_skills TEXT,
            preferred_skills TEXT
        )
    ''')
    conn.commit()
    conn.close()


init_db()


# -----------------------
# PDF TEXT EXTRACTION
# -----------------------
def extract_text_from_pdf(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text.lower()


# -----------------------
# HOME PAGE
# -----------------------
@app.route('/')
def home():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT id, title FROM jobs")
    jobs = c.fetchall()
    conn.close()

    return render_template("index.html", jobs=jobs)


# -----------------------
# ADD JOB PAGE
# -----------------------
@app.route('/add_job', methods=['GET', 'POST'])
def add_job():
    if request.method == 'POST':
        title = request.form['title']
        required = request.form['required']
        preferred = request.form['preferred']

        conn = sqlite3.connect("database.db")
        c = conn.cursor()
        c.execute("INSERT INTO jobs (title, required_skills, preferred_skills) VALUES (?, ?, ?)",
                  (title, required, preferred))
        conn.commit()
        conn.close()

        return redirect('/')

    return render_template("add_job.html")


# -----------------------
# MATCH RESUME
# -----------------------
@app.route('/match', methods=['POST'])
def match():
    job_id = request.form['job_id']
    pdf_file = request.files['resume']

    resume_text = extract_text_from_pdf(pdf_file)

    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT title, required_skills, preferred_skills FROM jobs WHERE id=?", (job_id,))
    job = c.fetchone()
    conn.close()

    title = job[0]
    required = job[1].lower().split(',')
    preferred = job[2].lower().split(',')

    # Skill match scoring
    matched_required = [s.strip() for s in required if s.strip() in resume_text]
    matched_preferred = [s.strip() for s in preferred if s.strip() in resume_text]

    required_score = len(matched_required) / len(required) if required else 0
    preferred_score = len(matched_preferred) / len(preferred) if preferred else 0

    skill_score = (required_score * 0.7 + preferred_score * 0.3) * 100

    # Semantic similarity
    job_description_text = job[1] + " " + job[2]

    resume_vector = model.encode([resume_text])
    job_vector = model.encode([job_description_text])

    similarity = cosine_similarity(resume_vector, job_vector)[0][0] * 100

    final_score = round((similarity * 0.6 + skill_score * 0.4), 2)

    return render_template(
        "result.html",
        title=title,
        final_score=final_score,
        similarity=round(similarity, 2),
        skill_score=round(skill_score, 2),
        matched_required=matched_required,
        matched_preferred=matched_preferred
    )


if __name__ == "__main__":
    app.run(debug=True)