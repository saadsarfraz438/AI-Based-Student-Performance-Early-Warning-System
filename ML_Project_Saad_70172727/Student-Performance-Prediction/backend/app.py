import os, joblib, pandas as pd, psycopg2
from pathlib import Path
from dotenv import load_dotenv
from psycopg2.extras import RealDictCursor
from flask import Flask, request, jsonify
from features import risk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env.local")
load_dotenv(PROJECT_ROOT / ".env")

app = Flask(__name__)
B = joblib.load(os.path.join(os.path.dirname(__file__), "model.joblib"))
model, META = B["model"], B["meta"]
DATABASE_URL = os.getenv("DATABASE_URL")
CFG = {"dsn": DATABASE_URL} if DATABASE_URL else {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "dbname": os.getenv("DB_NAME", "student_performance"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", ""),
    "sslmode": os.getenv("DB_SSLMODE", "prefer"),
}

def q(sql, args=()):
    con = psycopg2.connect(cursor_factory=RealDictCursor, **CFG)
    con.autocommit = True
    try:
        with con.cursor() as c:
            c.execute(sql, args)
            if c.description:
                rows = c.fetchall()
                if sql.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE")):
                    return rows[0][next(iter(rows[0]))] if rows else None
                return rows
            return None
    finally:
        con.close()

q("CREATE TABLE IF NOT EXISTS students(id SERIAL PRIMARY KEY, name VARCHAR(100) NOT NULL, email VARCHAR(120))")
q("CREATE TABLE IF NOT EXISTS predictions(id SERIAL PRIMARY KEY, student_id INTEGER NOT NULL, score REAL, risk VARCHAR(20), inputs JSONB, created TIMESTAMP DEFAULT CURRENT_TIMESTAMP, FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE)")

def score(row):
    return float(min(100, max(0, model.predict(pd.DataFrame([row]))[0])))

def factors(row, s):
    """What-if: score gained if a weak input were raised to the typical value."""
    out = []
    for k, m in META.items():
        gain = score({**row, k: m["typical"]}) - s
        if gain > 0.2: out.append({"factor": k, "gain": round(gain, 1)})
    return sorted(out, key=lambda f: -f["gain"])[:3]

@app.get("/")
def home(): return app.send_static_file("index.html")

@app.get("/api/meta")
def meta(): return jsonify(features=META, model=B["name"])

@app.route("/api/students", methods=["GET","POST"])
def students():
    if request.method == "POST":
        d = request.get_json()
        name = (d.get("name") or "").strip()
        if not name: return jsonify(error="Name is required"), 400
        return jsonify(id=q("INSERT INTO students(name,email) VALUES(%s,%s) RETURNING id", (name, d.get("email"))))
    return jsonify(q("SELECT s.*, p.score, p.risk FROM students s LEFT JOIN predictions p ON p.id=(SELECT MAX(id) FROM predictions WHERE student_id=s.id) ORDER BY s.id"))

@app.post("/api/predict")
def predict():
    d = request.get_json()
    if not q("SELECT id FROM students WHERE id=%s", (d.get("student_id"),)):
        return jsonify(error="Select a registered student"), 400
    row = {}
    for k, m in META.items():
        v = d.get("inputs", {}).get(k)
        if m["type"] == "num":
            try: v = float(v)
            except (TypeError, ValueError): return jsonify(error=f"{k} must be a number"), 400
            if not m["min"] <= v <= m["max"]: return jsonify(error=f"{k} must be {m['min']:g} to {m['max']:g}"), 400
        elif v not in m["options"]: return jsonify(error=f"Invalid {k}"), 400
        row[k] = v
    s = score(row); r = risk(s)
    q("INSERT INTO predictions(student_id,score,risk,inputs) VALUES(%s,%s,%s,%s) RETURNING id", (d["student_id"], s, r, pd.Series(row).to_json()))
    return jsonify(score=round(s,1), risk=r, factors=factors(row, s))

@app.get("/api/history/<int:sid>")
def history(sid):
    return jsonify(q("SELECT score,risk,TO_CHAR(created, 'DD Mon HH24:MI') AS date FROM predictions WHERE student_id=%s ORDER BY id", (sid,)))

if __name__ == "__main__": app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
