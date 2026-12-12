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
        if gain > 0.2:
            out.append({"factor": k, "gain": round(gain, 1), "typical": m["typical"]})
    return sorted(out, key=lambda f: -f["gain"])[:3]

def validate_inputs(raw):
    """Validate and coerce all 19 model feature inputs against META bounds/options."""
    raw = raw or {}
    row = {}
    for k, m in META.items():
        v = raw.get(k)
        if m["type"] == "num":
            try:
                v = float(v)
            except (TypeError, ValueError):
                return None, f"{k} must be a number"
            if not m["min"] <= v <= m["max"]:
                return None, f"{k} must be {m['min']:g} to {m['max']:g}"
        elif v not in m["options"]:
            return None, f"Invalid {k}"
        row[k] = v
    return row, None

@app.get("/")
def home(): return app.send_static_file("index.html")

@app.get("/api/health")
def health():
    try:
        q("SELECT 1")
        return jsonify(status="ok", database="connected", model=B["name"])
    except Exception as exc:
        return jsonify(status="error", error=str(exc)), 500

@app.get("/api/meta")
def meta():
    return jsonify(
        features=META,
        model=B["name"],
        thresholds={"high_below": 60, "medium_below": 70},
    )

@app.route("/api/students", methods=["GET","POST"])
def students():
    if request.method == "POST":
        d = request.get_json() or {}
        name = (d.get("name") or "").strip()
        if not name: return jsonify(error="Name is required"), 400
        email = (d.get("email") or "").strip() or None
        return jsonify(id=q("INSERT INTO students(name,email) VALUES(%s,%s) RETURNING id", (name, email)))
    return jsonify(q("""
        SELECT s.*, p.score, p.risk,
               TO_CHAR(p.created, 'DD Mon HH24:MI') AS last_assessed,
               COALESCE(cnt.prediction_count, 0) AS prediction_count
        FROM students s
        LEFT JOIN predictions p ON p.id=(SELECT MAX(id) FROM predictions WHERE student_id=s.id)
        LEFT JOIN (SELECT student_id, COUNT(*)::int AS prediction_count FROM predictions GROUP BY student_id) cnt
               ON cnt.student_id=s.id
        ORDER BY s.id
    """))

@app.route("/api/students/<int:sid>", methods=["PUT", "DELETE"])
def student_detail(sid):
    if request.method == "DELETE":
        deleted = q("DELETE FROM students WHERE id=%s RETURNING id", (sid,))
        if not deleted:
            return jsonify(error="Student not found"), 404
        return jsonify(deleted=deleted)
    d = request.get_json() or {}
    name = (d.get("name") or "").strip()
    if not name:
        return jsonify(error="Name is required"), 400
    email = (d.get("email") or "").strip() or None
    updated = q("UPDATE students SET name=%s, email=%s WHERE id=%s RETURNING id", (name, email, sid))
    if not updated:
        return jsonify(error="Student not found"), 404
    return jsonify(id=updated, name=name, email=email)

@app.post("/api/simulate")
def simulate():
    d = request.get_json() or {}
    row, err = validate_inputs(d.get("inputs"))
    if err:
        return jsonify(error=err), 400
    s = score(row)
    return jsonify(score=round(s, 1), risk=risk(s), factors=factors(row, s))

@app.post("/api/predict")
def predict():
    d = request.get_json() or {}
    if not q("SELECT id FROM students WHERE id=%s", (d.get("student_id"),)):
        return jsonify(error="Select a registered student"), 400
    row, err = validate_inputs(d.get("inputs"))
    if err:
        return jsonify(error=err), 400
    s = score(row); r = risk(s)
    pid = q("INSERT INTO predictions(student_id,score,risk,inputs) VALUES(%s,%s,%s,%s) RETURNING id", (d["student_id"], s, r, pd.Series(row).to_json()))
    return jsonify(id=pid, score=round(s,1), risk=r, factors=factors(row, s))

@app.get("/api/history/<int:sid>")
def history(sid):
    return jsonify(q("SELECT id,score,risk,inputs,TO_CHAR(created, 'DD Mon HH24:MI') AS date FROM predictions WHERE student_id=%s ORDER BY id", (sid,)))

@app.delete("/api/predictions/<int:pid>")
def delete_prediction(pid):
    deleted = q("DELETE FROM predictions WHERE id=%s RETURNING id", (pid,))
    if not deleted:
        return jsonify(error="Prediction not found"), 404
    return jsonify(deleted=deleted)

if __name__ == "__main__": app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
