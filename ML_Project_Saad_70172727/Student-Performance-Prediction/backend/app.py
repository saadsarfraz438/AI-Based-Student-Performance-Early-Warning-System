import os, re, difflib, joblib, pandas as pd, psycopg2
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
q("CREATE TABLE IF NOT EXISTS team_members(id SERIAL PRIMARY KEY, name VARCHAR(80) NOT NULL, role VARCHAR(80) NOT NULL, email VARCHAR(120), avatar_color VARCHAR(20) DEFAULT '#4f46e5')")
q("CREATE TABLE IF NOT EXISTS interventions(id SERIAL PRIMARY KEY, student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE, member_id INTEGER REFERENCES team_members(id) ON DELETE SET NULL, assignee_name VARCHAR(80) NOT NULL, action_type VARCHAR(60) NOT NULL, priority VARCHAR(20) DEFAULT 'Medium', status VARCHAR(24) DEFAULT 'Open', note TEXT NOT NULL, due_date VARCHAR(20), created TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")

_tm_count = q("SELECT COUNT(*) AS c FROM team_members")
if _tm_count and _tm_count[0].get("c", 0) == 0:
    for _name, _role, _color in [
        ("Member 1 (Coordinator)", "Lead Academic Advisor", "#4f46e5"),
        ("Member 2 (Mentor)", "Student Success Mentor", "#0ea5e9"),
        ("Member 3 (Analyst)", "ML & Data Analyst", "#10b981"),
        ("Member 4 (Counselor)", "Intervention Specialist", "#f59e0b"),
    ]:
        q("INSERT INTO team_members(name,role,avatar_color) VALUES(%s,%s,%s)", (_name, _role, _color))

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

_MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "missing", "undefined"}
_CANON_META = {re.sub(r"[^a-z0-9]", "", k.lower()): k for k in META}
_CAT_ALIASES = {
    "y": "Yes", "yes": "Yes", "true": "Yes", "1": "Yes",
    "n": "No", "no": "No", "false": "No", "0": "No",
    "hs": "High School", "highschool": "High School",
    "postgrad": "Postgraduate", "pg": "Postgraduate", "postgraduate": "Postgraduate",
    "med": "Medium", "mid": "Medium",
    "pos": "Positive", "neg": "Negative", "neu": "Neutral",
    "pub": "Public", "pri": "Private", "mod": "Moderate", "col": "College",
}

def canonicalize_row_keys(raw):
    """Map messy CSV column headers (casing, spaces, hyphens) to canonical model keys."""
    out = {}
    for k, v in (raw or {}).items():
        if k is None:
            continue
        ck = re.sub(r"[^a-z0-9]", "", str(k).lower())
        if ck in _CANON_META:
            out[_CANON_META[ck]] = v
        elif ck in {"name", "studentname", "fullname", "student"} and "name" not in out:
            out["name"] = v
        elif ck in {"email", "emailaddress", "studentemail"} and "email" not in out:
            out["email"] = v
        elif ck in {"examscore", "actualscore"} and "actual_score" not in out:
            out["actual_score"] = v
    return out

def _match_category(val, options):
    """Match a noisy categorical string (case, whitespace, abbreviation, missing letters) to valid options."""
    cleaned = re.sub(r"\s+", " ", str(val).strip())
    low = cleaned.lower()
    opt_by_low = {o.lower(): o for o in options}
    if low in opt_by_low:
        return opt_by_low[low], cleaned != opt_by_low[low]

    compact = re.sub(r"[^a-z0-9]", "", low)
    if compact in _CAT_ALIASES and _CAT_ALIASES[compact] in options:
        return _CAT_ALIASES[compact], True

    # Unique prefix match (e.g. 'm' -> 'Medium' or 'Male', 'h' -> 'High', 'fem' -> 'Female')
    prefix_hits = [o for o in options if o.lower().startswith(low) and len(low) >= 1]
    if len(prefix_hits) == 1:
        return prefix_hits[0], True

    # Fuzzy match for missing/swapped letters (e.g. 'medum' -> 'Medium', 'positve' -> 'Positive')
    close = difflib.get_close_matches(low, list(opt_by_low.keys()), n=1, cutoff=0.55)
    if close:
        return opt_by_low[close[0]], True
    return None, False

def clean_and_impute_row(raw, auto_clean=True):
    """Normalize headers/values and impute missing cells using training META typical values."""
    src = canonicalize_row_keys(raw) if auto_clean else (raw or {})
    if not auto_clean:
        row, err = validate_inputs(src)
        return row, err, {"imputed": 0, "normalized": 0, "clamped": 0}, src

    row = {}
    stats = {"imputed": 0, "normalized": 0, "clamped": 0}
    for k, m in META.items():
        v = src.get(k)
        sval = "" if v is None else str(v).strip()
        is_missing = sval.lower() in _MISSING_TOKENS

        if m["type"] == "num":
            if is_missing:
                row[k] = float(m["typical"])
                stats["imputed"] += 1
                continue
            num_str = re.sub(r"[%,\s]", "", sval)
            try:
                num = float(num_str)
            except ValueError:
                match = re.search(r"[-+]?\d*\.?\d+", sval)
                if match:
                    num = float(match.group(0))
                    stats["normalized"] += 1
                else:
                    row[k] = float(m["typical"])
                    stats["imputed"] += 1
                    continue
            if num_str != sval:
                stats["normalized"] += 1
            if num < m["min"]:
                num = float(m["min"])
                stats["clamped"] += 1
            elif num > m["max"]:
                num = float(m["max"])
                stats["clamped"] += 1
            row[k] = num
        else:
            if is_missing:
                row[k] = m["typical"]
                stats["imputed"] += 1
                continue
            matched, changed = _match_category(sval, m["options"])
            if matched is None:
                row[k] = m["typical"]
                stats["imputed"] += 1
            else:
                row[k] = matched
                if changed:
                    stats["normalized"] += 1
    return row, None, stats, src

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
               COALESCE(cnt.prediction_count, 0) AS prediction_count,
               COALESCE(iv.open_interventions, 0) AS open_interventions
        FROM students s
        LEFT JOIN predictions p ON p.id=(SELECT MAX(id) FROM predictions WHERE student_id=s.id)
        LEFT JOIN (SELECT student_id, COUNT(*)::int AS prediction_count FROM predictions GROUP BY student_id) cnt
               ON cnt.student_id=s.id
        LEFT JOIN (SELECT student_id, COUNT(*)::int AS open_interventions FROM interventions WHERE status != 'Resolved' GROUP BY student_id) iv
               ON iv.student_id=s.id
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

@app.post("/api/goal_seek")
def goal_seek():
    d = request.get_json() or {}
    row, err = validate_inputs(d.get("inputs"))
    if err:
        return jsonify(error=err), 400
    try:
        target = float(d.get("target_score", 70))
    except (TypeError, ValueError):
        return jsonify(error="target_score must be a number"), 400
    target = min(100.0, max(0.0, target))
    base = score(row)
    if base >= target:
        return jsonify(
            current_score=round(base, 1),
            target_score=round(target, 1),
            gap=0.0,
            projected_score=round(base, 1),
            reaches_target=True,
            steps=[],
        )

    candidates = []
    controllable_num = {
        "Attendance": min(META["Attendance"]["max"], row["Attendance"] + 15),
        "Hours_Studied": min(META["Hours_Studied"]["max"], row["Hours_Studied"] + 10),
        "Tutoring_Sessions": min(META["Tutoring_Sessions"]["max"], row["Tutoring_Sessions"] + 2),
        "Sleep_Hours": max(row["Sleep_Hours"], 8.0),
    }
    for k, proposed in controllable_num.items():
        if proposed > row[k]:
            candidates.append((k, proposed))
    for k, best in [
        ("Access_to_Resources", "High"),
        ("Parental_Involvement", "High"),
        ("Motivation_Level", "High"),
        ("Teacher_Quality", "High"),
        ("Internet_Access", "Yes"),
    ]:
        if k in META and row.get(k) != best and best in META[k]["options"]:
            candidates.append((k, best))

    working = dict(row)
    cur = base
    steps = []
    remaining = list(candidates)
    while cur < target and remaining and len(steps) < 5:
        best_choice = None
        best_gain = 0.0
        for k, val in remaining:
            ns = score({**working, k: val})
            g = ns - cur
            if g > best_gain:
                best_gain = g
                best_choice = (k, val, ns)
        if not best_choice or best_gain <= 0.1:
            break
        k, val, ns = best_choice
        steps.append({
            "factor": k,
            "from_value": working[k],
            "to_value": val,
            "gain": round(ns - cur, 1),
            "new_score": round(ns, 1),
        })
        working[k] = val
        cur = ns
        remaining = [(rk, rv) for rk, rv in remaining if rk != k]

    return jsonify(
        current_score=round(base, 1),
        target_score=round(target, 1),
        gap=round(max(0.0, target - base), 1),
        projected_score=round(cur, 1),
        reaches_target=cur >= target,
        steps=steps,
    )

@app.post("/api/batch_predict")
def batch_predict():
    d = request.get_json() or {}
    rows = d.get("rows")
    if not isinstance(rows, list) or len(rows) == 0:
        return jsonify(error="Provide a non-empty list of student rows"), 400
    if len(rows) > 1000:
        return jsonify(error="Batch limit is 1000 rows per request"), 400
    save_to_db = bool(d.get("save"))
    auto_clean = d.get("auto_clean", True)

    valid_items = []
    errors = []
    clean_totals = {"imputed": 0, "normalized": 0, "clamped": 0, "cleaned_rows": 0}

    for idx, item in enumerate(rows, start=1):
        if not isinstance(item, dict):
            errors.append({"row": idx, "error": "Invalid row format"})
            continue
        parsed_row, err, cstats, canon_src = clean_and_impute_row(item, auto_clean=bool(auto_clean))
        if err:
            errors.append({"row": idx, "name": item.get("name"), "error": err})
            continue
        row_fixes = cstats["imputed"] + cstats["normalized"] + cstats["clamped"]
        if row_fixes > 0:
            clean_totals["cleaned_rows"] += 1
        clean_totals["imputed"] += cstats["imputed"]
        clean_totals["normalized"] += cstats["normalized"]
        clean_totals["clamped"] += cstats["clamped"]

        actual_val = None
        raw_actual = canon_src.get("actual_score")
        if raw_actual is not None and str(raw_actual).strip().lower() not in _MISSING_TOKENS:
            try:
                actual_val = float(str(raw_actual).strip())
            except ValueError:
                actual_val = None

        valid_items.append({
            "idx": idx,
            "row": parsed_row,
            "cstats": cstats,
            "name": (str(canon_src.get("name") or "").strip()) or f"Batch Student {idx}",
            "email": (str(canon_src.get("email") or "").strip()) or None,
            "actual_score": actual_val,
        })

    results = []
    if valid_items:
        preds = model.predict(pd.DataFrame([v["row"] for v in valid_items]))
        scores = [float(min(100, max(0, p))) for p in preds]

        # Batch all what-if factor candidates into a single model.predict call for speed
        cand_rows = []
        cand_meta = []
        for r_idx, (v, base_s) in enumerate(zip(valid_items, scores)):
            row_dict = v["row"]
            for k, m in META.items():
                if row_dict[k] != m["typical"]:
                    cand_rows.append({**row_dict, k: m["typical"]})
                    cand_meta.append((r_idx, k, base_s))

        row_gains = [[] for _ in valid_items]
        if cand_rows:
            cand_preds = model.predict(pd.DataFrame(cand_rows))
            for (r_idx, k, base_s), raw_c in zip(cand_meta, cand_preds):
                cs = float(min(100, max(0, raw_c)))
                gain = cs - base_s
                if gain > 0.2:
                    row_gains[r_idx].append({"factor": k, "gain": round(gain, 1)})

        actual_errors = []
        for r_idx, (v, s) in enumerate(zip(valid_items, scores)):
            r = risk(s)
            top = sorted(row_gains[r_idx], key=lambda f: -f["gain"])[:3]
            student_id = None
            if save_to_db:
                student_id = q("INSERT INTO students(name,email) VALUES(%s,%s) RETURNING id", (v["name"], v["email"]))
                q("INSERT INTO predictions(student_id,score,risk,inputs) VALUES(%s,%s,%s,%s) RETURNING id", (student_id, s, r, pd.Series(v["row"]).to_json()))
            if v["actual_score"] is not None:
                actual_errors.append(abs(s - v["actual_score"]))
            results.append({
                "row": v["idx"],
                "student_id": student_id,
                "name": v["name"],
                "email": v["email"],
                "score": round(s, 1),
                "actual_score": round(v["actual_score"], 1) if v["actual_score"] is not None else None,
                "risk": r,
                "top_factor": top[0]["factor"] if top else None,
                "top_gain": top[0]["gain"] if top else 0.0,
                "cleaned": v["cstats"],
            })
        actual_mae = round(sum(actual_errors) / len(actual_errors), 2) if actual_errors else None
    else:
        actual_mae = None

    avg = round(sum(r["score"] for r in results) / len(results), 1) if results else 0.0
    return jsonify(
        results=results,
        errors=errors,
        saved=save_to_db,
        cleaning=clean_totals,
        summary={
            "total": len(results),
            "high": sum(1 for r in results if r["risk"] == "High Risk"),
            "medium": sum(1 for r in results if r["risk"] == "Medium Risk"),
            "low": sum(1 for r in results if r["risk"] == "Low Risk"),
            "avg_score": avg,
            "error_count": len(errors),
            "actual_mae": actual_mae,
        },
    )

@app.route("/api/team", methods=["GET", "POST"])
def team():
    if request.method == "POST":
        d = request.get_json() or {}
        name = (d.get("name") or "").strip()
        role = (d.get("role") or "").strip()
        if not name or not role:
            return jsonify(error="Member name and role are required"), 400
        email = (d.get("email") or "").strip() or None
        color = (d.get("avatar_color") or "#4f46e5").strip()
        mid = q("INSERT INTO team_members(name,role,email,avatar_color) VALUES(%s,%s,%s,%s) RETURNING id", (name, role, email, color))
        return jsonify(id=mid)
    return jsonify(q("""
        SELECT tm.*,
               COALESCE(iv.assigned_count, 0) AS assigned_count,
               COALESCE(iv.open_count, 0) AS open_count
        FROM team_members tm
        LEFT JOIN (
            SELECT member_id,
                   COUNT(*)::int AS assigned_count,
                   SUM(CASE WHEN status != 'Resolved' THEN 1 ELSE 0 END)::int AS open_count
            FROM interventions
            GROUP BY member_id
        ) iv ON iv.member_id = tm.id
        ORDER BY tm.id
    """))

@app.route("/api/team/<int:mid>", methods=["PUT", "DELETE"])
def team_member_detail(mid):
    if request.method == "DELETE":
        deleted = q("DELETE FROM team_members WHERE id=%s RETURNING id", (mid,))
        if not deleted:
            return jsonify(error="Team member not found"), 404
        return jsonify(deleted=deleted)
    d = request.get_json() or {}
    name = (d.get("name") or "").strip()
    role = (d.get("role") or "").strip()
    if not name or not role:
        return jsonify(error="Member name and role are required"), 400
    email = (d.get("email") or "").strip() or None
    color = (d.get("avatar_color") or "#4f46e5").strip()
    updated = q("UPDATE team_members SET name=%s, role=%s, email=%s, avatar_color=%s WHERE id=%s RETURNING id", (name, role, email, color, mid))
    if not updated:
        return jsonify(error="Team member not found"), 404
    return jsonify(id=updated)

@app.route("/api/interventions", methods=["GET", "POST"])
def interventions():
    if request.method == "POST":
        d = request.get_json() or {}
        sid = d.get("student_id")
        if not q("SELECT id FROM students WHERE id=%s", (sid,)):
            return jsonify(error="Select a valid registered student"), 400
        note = (d.get("note") or "").strip()
        action_type = (d.get("action_type") or "").strip()
        assignee_name = (d.get("assignee_name") or "").strip()
        if not note or not action_type or not assignee_name:
            return jsonify(error="Action type, assignee, and note are required"), 400
        member_id = d.get("member_id") or None
        priority = d.get("priority") or "Medium"
        status = d.get("status") or "Open"
        due_date = (d.get("due_date") or "").strip() or None
        iid = q(
            "INSERT INTO interventions(student_id,member_id,assignee_name,action_type,priority,status,note,due_date) VALUES(%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
            (sid, member_id, assignee_name, action_type, priority, status, note, due_date),
        )
        return jsonify(id=iid)

    sid = request.args.get("student_id", type=int)
    sql = """
        SELECT i.*, s.name AS student_name, p.score AS latest_score, p.risk AS latest_risk,
               TO_CHAR(i.created, 'DD Mon HH24:MI') AS created_at
        FROM interventions i
        JOIN students s ON s.id = i.student_id
        LEFT JOIN predictions p ON p.id = (SELECT MAX(id) FROM predictions WHERE student_id = s.id)
    """
    args = ()
    if sid:
        sql += " WHERE i.student_id = %s"
        args = (sid,)
    sql += " ORDER BY i.id DESC"
    return jsonify(q(sql, args))

@app.route("/api/interventions/<int:iid>", methods=["PUT", "DELETE"])
def intervention_detail(iid):
    if request.method == "DELETE":
        deleted = q("DELETE FROM interventions WHERE id=%s RETURNING id", (iid,))
        if not deleted:
            return jsonify(error="Intervention not found"), 404
        return jsonify(deleted=deleted)
    d = request.get_json() or {}
    status = d.get("status") or "Open"
    priority = d.get("priority") or "Medium"
    assignee_name = (d.get("assignee_name") or "").strip()
    note = (d.get("note") or "").strip()
    if not assignee_name or not note:
        return jsonify(error="Assignee and note are required"), 400
    member_id = d.get("member_id") or None
    due_date = (d.get("due_date") or "").strip() or None
    updated = q(
        "UPDATE interventions SET status=%s, priority=%s, assignee_name=%s, member_id=%s, note=%s, due_date=%s WHERE id=%s RETURNING id",
        (status, priority, assignee_name, member_id, note, due_date, iid),
    )
    if not updated:
        return jsonify(error="Intervention not found"), 404
    return jsonify(id=updated)

if __name__ == "__main__": app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
