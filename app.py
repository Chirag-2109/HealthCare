# app.py
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify, Response
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
import os
from openai import OpenAI
import joblib
import pandas as pd
from markupsafe import escape
import numpy as np
from datetime import datetime, timedelta
import io, csv
import re
from jinja2 import TemplateNotFound, TemplateSyntaxError
import logging
import json

# initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))   

# path to the default tips file (place default_tips.json next to app.py)
DEFAULT_TIPS_PATH = os.path.join(os.path.dirname(__file__), "default_tips.json")

# Load default tips at startup (fall back to an empty dict if file missing)
try:
    with open(DEFAULT_TIPS_PATH, "r", encoding="utf-8") as f:
        DEFAULT_TIPS = json.load(f)
except Exception as e:
    app.logger.warning(f"Could not load default tips from {DEFAULT_TIPS_PATH}: {e}")
    DEFAULT_TIPS = {}


# Basic logging to console
logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
app.secret_key = os.urandom(24)
DB_NAME = "database.db"

# ======== Load Machine Learning Models (adjust paths as required) ========
def _safe_load(path):
    try:
        if os.path.exists(path):
            return joblib.load(path)
    except Exception as e:
        app.logger.warning(f"Could not load model at {path}: {e}")
    return None

# put your real paths here or rely on relative 'models/...' if present
#general_disease_model = _safe_load("models/general_disease_model.pkl")
stroke_model = _safe_load("models/stroke_model.pkl")
diabetes_model = _safe_load("models/diabetes_model.pkl")
heart_model = _safe_load("models/heart_model.pkl")
mental_model = _safe_load("models/mental_model.pkl")

# ======== Initialize Database ========
def init_db():
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS health_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                disease TEXT,
                prediction TEXT,
                date TEXT,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT,
                time TEXT,
                repeat TEXT DEFAULT 'Once',
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                disease TEXT,
                tip TEXT,
                date TEXT,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS programs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                disease TEXT,
                title TEXT,
                plan_json TEXT,
                created_at TEXT,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)
        # new table to store chat logs (optional)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                message TEXT,
                response TEXT,
                created_at TEXT
            )
        """)
        conn.commit()


# ======== Helpers ========
def _to_float_value(pred):
    if pred is None:
        return 0.0
    s = str(pred)
    m = re.search(r"prob:\s*([0-9]+(?:\.[0-9]+)?)\%?", s, flags=re.I)
    if m:
        try:
            return float(m.group(1))
        except:
            pass
    m = re.search(r"score:\s*([0-9]+(?:\.[0-9]+)?)", s, flags=re.I)
    if m:
        try:
            return float(m.group(1))
        except:
            pass
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*\(", s)
    if m:
        try:
            return float(m.group(1))
        except:
            pass
    try:
        return float(s)
    except:
        pass
    low_tokens = ["not", "no", "none", "negative", "not diabetic", "no heart"]
    high_tokens = ["diabetic", "detected", "positive", "yes", "heart disease"]
    sl = s.lower()
    for t in high_tokens:
        if t in sl:
            return 100.0
    for t in low_tokens:
        if t in sl:
            return 0.0
    return 0.0

def _generate_chat_response(user_id, message_text):
    """
    Lightweight rule-based chatbot helper. Returns a response string.
    Uses DEFAULT_TIPS and some user records if available.
    """
    m = (message_text or "").strip().lower()

    # Emergency detection (be conservative)
    emergency_keywords = ["chest pain", "shortness of breath", "weak on one side",
                          "face droop", "slurred", "sudden", "faint", "severe pain", "unconscious"]
    for kw in emergency_keywords:
        if kw in m:
            return ("If someone is experiencing sudden severe symptoms (chest pain, difficulty breathing, "
                    "face drooping, sudden weakness or slurred speech), seek emergency medical care immediately "
                    "(call your local emergency number). I can help with non-urgent guidance too.")

    # Quick help intents
    if any(x in m for x in ["help", "how", "what can you do", "how to use"]):
        return ("Hello — I can help you: 1) explain results (diabetes/heart/mental), "
                "2) suggest tips and short plans, 3) explain how to save/export plans or set reminders. "
                "Try: 'Explain my last diabetes result', 'Tips for heart health', or 'How to save a plan'.")

    # Ask about saving or exporting
    if "save plan" in m or "save the plan" in m:
        return ("To save a plan, open the plan page and click the 'Save Plan' button — you'll be redirected to view the saved program. "
                "On the dashboard you can open saved programs from 'Saved Programs'.")

    if "download" in m or "export" in m or "json" in m:
        return ("You can download the plan as a JSON file by opening the plan and clicking 'Download JSON'. "
                "If that button isn't working please check browser console or let me know the error message.")

    # Ask for tips on a condition — try to find matching default tips
    for cond in DEFAULT_TIPS.keys():
        if cond.lower() in m or cond.split()[0].lower() in m:
            tips = DEFAULT_TIPS.get(cond, [])
            if tips:
                first = tips[:4]
                return f"Here are some quick tips for {cond}:\n• " + "\n• ".join(first)

    # If user asks about "my last" or "latest" results, try to fetch last record
    if "last" in m or "latest" in m:
        try:
            with sqlite3.connect(DB_NAME) as conn:
                cursor = conn.cursor()
                if user_id:
                    cursor.execute("SELECT disease, prediction, date FROM health_records WHERE user_id=? ORDER BY date DESC LIMIT 1", (user_id,))
                    r = cursor.fetchone()
                else:
                    cursor.execute("SELECT disease, prediction, date FROM health_records ORDER BY date DESC LIMIT 1")
                    r = cursor.fetchone()
                if r:
                    disease, prediction, date = r[0], r[1], r[2]
                    return f"Your most recent record: {disease} — {prediction} (on {date}). Ask me to 'explain result' for more."
                else:
                    return "I don't see any saved records yet. Run a check (e.g. Diabetes or Heart) and I'll be able to explain the result."
        except Exception:
            pass

    # If the message asks for explanation of a disease name
    if "diabetes" in m:
        return ("Diabetes: If you have high probability, confirm with HbA1c or fasting glucose, "
                "reduce refined carbs, and increase daily activity. If you want, say 'explain my last diabetes result' or 'create a diabetes plan'.")
    if "heart" in m or "cardio" in m:
        return ("Heart: for elevated risk, please consult a cardiologist for ECG/stress tests. "
                "General advice: reduce salt, stop smoking, increase aerobic activity and watch cholesterol.")
    if "mental" in m or "phq" in m:
        return ("Mental health: If symptoms are severe (suicidal thoughts or inability to function), seek immediate help. "
                "For milder symptoms, try sleep hygiene, activity, social contact and consider contacting a professional.")

    # Generic fallback: look for tips keywords
    for key, tips_list in DEFAULT_TIPS.items():
        for tip in tips_list:
            if any(word in m for word in tip.lower().split()[:3]):  # naive match
                return f"Related tip from {key}: {tip}"

    # final fallback: polite default
    return ("Sorry, I didn't fully understand that. Try asking: 'What does my last result mean?', "
            "'tips for diabetes', 'how to set a reminder', or type 'help' for options.")


def _slugify(name):
    s = (name or "result").strip().lower()
    s = re.sub(r"[\s\(\)\/]+", "_", s)
    s = re.sub(r"[^a-z0-9_\-]", "", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if not s:
        s = "result"
    return s

def _parse_label_and_proba(db_pred_string, prob_pct):
    label = None
    proba = None
    if db_pred_string:
        label = str(db_pred_string).split('|')[0].strip()
    try:
        if prob_pct is not None:
            # prob_pct may be 0..1 or 0..100; normalize to fraction
            val = float(prob_pct)
            if 0 <= val <= 1:
                proba = val
            elif 1 < val <= 100:
                proba = val / 100.0
            else:
                proba = None
            return label, proba
    except Exception:
        pass
    if db_pred_string:
        m = re.search(r"prob:\s*([0-9]+(?:\.[0-9]+)?)\%?", str(db_pred_string), flags=re.I)
        if m:
            try:
                proba = float(m.group(1)) / 100.0
                return label, proba
            except:
                pass
    if db_pred_string:
        m = re.search(r"score:\s*([0-9]+(?:\.[0-9]+)?)", str(db_pred_string), flags=re.I)
        if m:
            try:
                val = float(m.group(1))
                if val > 1.0:
                    proba = val / 100.0
                else:
                    proba = val
                return label, proba
            except:
                pass
    return label, None

# Robust renderer that always provides plan_for_js and plan_json_raw
def _render_result_page(disease_name, db_pred_string, explanation, prob_pct,
                        saved_id=None, back_url=None, auto_tips=None, inputs=None, plan=None):
    rec = {
        "id": saved_id,
        "disease": disease_name,
        "prediction": db_pred_string,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M")
    }

    try:
        if not back_url:
            back_url = request.referrer or url_for('dashboard')
    except Exception:
        back_url = url_for('dashboard')

    try:
        label, proba_frac = _parse_label_and_proba(db_pred_string, prob_pct)
    except Exception as e:
        app.logger.error(f"_parse_label_and_proba error: {e}")
        label, proba_frac = None, None

    # normalize to 0..100 for templates
    prob_pct_for_template = None
    if proba_frac is not None:
        try:
            prob_pct_for_template = round(float(proba_frac) * 100, 1)
        except Exception:
            prob_pct_for_template = None
    elif isinstance(prob_pct, (int, float)):
        try:
            v = float(prob_pct)
            if v <= 1:
                prob_pct_for_template = round(v * 100, 1)
            else:
                prob_pct_for_template = round(v, 1)
        except:
            prob_pct_for_template = None

    # prepare plan JSON string safe for display & download (avoid \u0026 escaping)
    plan_safe = plan or {}
    try:
        plan_json_raw = json.dumps(plan_safe, indent=2, ensure_ascii=False)
    except Exception:
        plan_json_raw = json.dumps(plan_safe, indent=2)

    ctx = dict(
        rec=rec,
        explanation=(explanation or ""),
        prob_pct=prob_pct_for_template,   # percentage 0..100 (float)
        proba=proba_frac,                 # fraction 0..1 or None
        prediction=(label or (db_pred_string or "")),
        auto_tips=(auto_tips or []),
        inputs=(inputs or {}),
        back_url=back_url,
        plan=(plan_safe or {}),
        plan_for_js=plan_safe,
        plan_json_raw=plan_json_raw
    )

    # try per-disease templates first
    slug = _slugify(disease_name)
    candidates = [f"{slug}_result.html", f"{slug}result.html", "result.html", "diabetes_result.html"]

    for tpl in candidates:
        try:
            return render_template(tpl, **ctx)
        except TemplateNotFound:
            continue
        except TemplateSyntaxError as tse:
            app.logger.error(f"Template syntax error in {tpl}: {tse}")
            continue
        except Exception as e:
            app.logger.error(f"Unexpected error rendering {tpl}: {e}")
            continue

    # fallback minimal HTML
    safe_html = f"""
    <h3>{disease_name} — Result</h3>
    <p><strong>Prediction:</strong> {ctx.get('prediction')}</p>
    <p><strong>Confidence:</strong> {ctx.get('prob_pct') or 'N/A'}</p>
    <p><strong>Explanation:</strong> {ctx.get('explanation')}</p>
    """
    return safe_html, 200

# ======== Plan generator (diabetes example) ========
def generate_diabetes_plan(inputs: dict, prediction_label: str, prob_pct):
    positive = False
    if prediction_label and 'diabetic' in str(prediction_label).lower():
        positive = True
    if prob_pct is not None:
        try:
            if float(prob_pct) >= 50:
                positive = True
        except:
            pass

    age = inputs.get("Age")
    glucose = inputs.get("Glucose")
    bmi = inputs.get("BMI")

    title = "4-Week Diabetes Action Plan"
    if positive:
        goal = "Confirm diagnosis & stabilize blood sugar: tests, structured meal plan, and monitoring."
        intensity = "high"
        risk_bucket = "high"
        monitoring_every = 3
    else:
        goal = "Reduce risk & improve metabolic health."
        intensity = "low" if (prob_pct is not None and prob_pct < 40) else "moderate"
        risk_bucket = "low" if (prob_pct is None or prob_pct < 40) else "moderate"
        monitoring_every = 7

    # basic building blocks
    nutrition_basics = [
        "Breakfast: protein + fiber (eggs/Greek yogurt + oats/fruit).",
        "Lunch: lean protein + vegetables + whole grain (controlled portion).",
        "Dinner: light protein + vegetables; avoid late heavy meals.",
        "Avoid sugary drinks and processed snacks; prefer water and whole fruit."
    ]
    activity_basics = [
        "30 minute brisk walk (can be split 2×15).",
        "Two short mobility breaks (5–10 min) during day.",
        "2× weekly simple strength (bodyweight squats, pushups, planks)."
    ]
    monitoring_basics = [
        "If possible: record fasting glucose each morning.",
        "Keep a short food log: time, item, portion, satiety."
    ]

    # tweaks
    try:
        if bmi not in (None, "") and float(bmi) >= 30:
            nutrition_basics.append("Prefer smaller frequent meals; include healthy fats for satiety.")
            activity_basics.append("Add 10–15 minute walk after meals.")
    except:
        pass
    try:
        if glucose not in (None, "") and float(glucose) > 140:
            nutrition_basics.insert(0, "STRICT: avoid sweets & processed carbs until retest.")
            monitoring_basics.insert(0, "Repeat fasting glucose in 1 week and log results.")
    except:
        pass

    if positive:
        week_focus = [
            "Week 1 — Confirm & baseline",
            "Week 2 — Structure meals & daily walks",
            "Week 3 — Intensify monitoring & strengthen habit",
            "Week 4 — Review & plan follow-up"
        ]
    else:
        week_focus = [
            "Week 1 — Baseline & small goals",
            "Week 2 — Build consistency",
            "Week 3 — Optimize meals & activity",
            "Week 4 — Sustain & plan next steps"
        ]

    weeks = []
    for w in range(4):
        days = []
        for d in range(1, 8):
            tasks = []
            tasks.append(nutrition_basics[(d-1) % len(nutrition_basics)])
            tasks.append(activity_basics[(d-1) % len(activity_basics)])
            if d % 2 == 0:
                tasks.append(monitoring_basics[(d//2 - 1) % len(monitoring_basics)])
            if w >= 1 and d in (2,5):
                tasks.append("Add 10–15 minutes higher-intensity walking (gentle intervals).")
            if d == 1:
                tasks.append("Weekly checkpoint: note one measurable goal for this week.")
            days.append({"day": f"Day {d}", "tasks": tasks})
        weeks.append({"week": week_focus[w], "days": days})

    plan = {
        "title": title,
        "goal": goal,
        "intensity": intensity,
        "monitoring_every_days": monitoring_every,
        "risk_bucket": risk_bucket,
        "summary": {
            "prediction": prediction_label,
            "confidence_pct": round(float(prob_pct), 1) if prob_pct is not None else None,
            "personal": {"Age": age, "Glucose": glucose, "BMI": bmi}
        },
        "weeks": weeks,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
    }
    return plan

# ======== Plan generator (stroke example) ========

def generate_stroke_plan(inputs: dict, prediction_label: str, prob_pct):
    """Return a concise prevention/follow-up plan for stroke risk.
    Inputs is the dictionary of user inputs for display and tweaking rules."""
    # simple risk decision
    risk_bucket = "low"
    intensity = "low"
    monitoring_every = 14
    try:
        if prob_pct is not None and float(prob_pct) >= 50:
            risk_bucket = "high"
            intensity = "high"
            monitoring_every = 3
        elif prob_pct is not None and float(prob_pct) >= 30:
            risk_bucket = "moderate"
            intensity = "moderate"
            monitoring_every = 7
    except:
        pass

    title = "1-Week Stroke Prevention Starter" if risk_bucket != "high" else "1-Week Urgent Stroke Risk Plan"
    goal = ("Immediate clinician assessment and urgent tests if high risk; "
            "short-term prevention and monitoring otherwise.") if risk_bucket == "high" else "Short-term prevention and monitoring."

    # building blocks
    tasks_common = [
        "Monitor blood pressure twice daily and record readings.",
        "Avoid smoking and limit alcohol.",
        "Aim for 20–30 minutes brisk walking daily (as medically appropriate).",
        "Reduce salt and processed foods; follow a Mediterranean-like plate."
    ]
    if risk_bucket == "high":
        tasks_common.insert(0, "Seek immediate medical advice; if sudden neurological symptoms call emergency services.")
    # build a minimal week
    weeks = []
    days = []
    for d in range(1, 8):
        day_tasks = []
        # rotate tasks
        day_tasks.append(tasks_common[(d-1) % len(tasks_common)])
        if d % 2 == 0:
            day_tasks.append("Check resting pulse and note any palpitations or dizziness.")
        if d == 7:
            day_tasks.append("Weekly checkpoint: review readings and plan next steps with clinician.")
        days.append({"day": f"Day {d}", "tasks": day_tasks})
    weeks.append({"week": "Week 1 — Starter", "days": days})

    plan = {
        "title": title,
        "goal": goal,
        "intensity": intensity,
        "monitoring_every_days": monitoring_every,
        "risk_bucket": risk_bucket,
        "summary": {
            "prediction": prediction_label,
            "confidence_pct": round(float(prob_pct), 1) if prob_pct is not None else None,
            "personal": inputs
        },
        "weeks": weeks,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
    }
    return plan


# ======== Routes ========
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        with sqlite3.connect(DB_NAME) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
            user = cursor.fetchone()
        if user and check_password_hash(user[3], password):
            session['user_id'] = user[0]
            session['user_name'] = user[1]
            return redirect(url_for('dashboard'))
        else:
            flash("Invalid email or password", "danger")
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        hashed_password = generate_password_hash(password)
        try:
            with sqlite3.connect(DB_NAME) as conn:
                cursor = conn.cursor()
                cursor.execute("INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
                               (name, email, hashed_password))
                conn.commit()
            flash("Account created successfully!", "success")
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash("Email already registered!", "danger")
    return render_template('register.html')

@app.route('/dashboard')
def dashboard():
    if "user_id" not in session:
        return redirect(url_for('login'))
    user_id = session["user_id"]
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM health_records WHERE user_id=?", (user_id,))
        records_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(DISTINCT disease) FROM health_records WHERE user_id=?", (user_id,))
        diseases_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM reminders WHERE user_id=?", (user_id,))
        medications_count = cursor.fetchone()[0]

        cursor.execute("SELECT id, title, time, repeat FROM reminders WHERE user_id=? ORDER BY time ASC", (user_id,))
        reminders = [{"id": row[0], "title": row[1], "time": row[2], "repeat": (row[3] if len(row)>3 else 'Once')} for row in cursor.fetchall()]

               # Recommendations (merge user-saved tips with default tips)
        cursor.execute("SELECT id, disease, tip, date FROM recommendations WHERE user_id=? ORDER BY date DESC", (user_id,))
        user_tips_rows = cursor.fetchall()
        user_recommendations = [{"id": r[0], "disease": r[1] or "General", "tip": r[2], "date": r[3], "source": "user"} for r in user_tips_rows]

        # Build default tips entries (id=None, source=default) for display
        default_recommendations = []
        try:
            for disease_key, tips_list in DEFAULT_TIPS.items():
                for i, tip_text in enumerate(tips_list):
                    default_recommendations.append({
                        "id": None,
                        "disease": disease_key or "General",
                        "tip": tip_text,
                        "date": "",      # no date for defaults
                        "source": "default"
                    })
        except Exception as e:
            app.logger.debug(f"Error preparing default tips: {e}")

        # Merge: user tips first (so user's own tips appear before defaults for same disease)
        recommendations = user_recommendations + default_recommendations


        cursor.execute("SELECT id, disease, date, prediction FROM health_records WHERE user_id=? ORDER BY date DESC LIMIT 10", (user_id,))
        recent_changes = [{"id": row[0], "title": row[1], "date": row[2], "note": row[3]} for row in cursor.fetchall()]

        cursor.execute("SELECT disease, prediction, date FROM health_records WHERE user_id=? ORDER BY date DESC LIMIT 3", (user_id,))
        recent_predictions = [{"disease": row[0], "prediction": row[1], "date": row[2]} for row in cursor.fetchall()]

        cursor.execute("SELECT date, prediction FROM health_records WHERE user_id=? ORDER BY date ASC", (user_id,))
        all_rows = cursor.fetchall()
        series_data = {}
        series_data['All'] = {
            "dates": [r[0] for r in all_rows],
            "values": [_to_float_value(r[1]) for r in all_rows],
            "raw": [r[1] for r in all_rows]
        }

        cursor.execute("SELECT DISTINCT disease FROM health_records WHERE user_id=?", (user_id,))
        disease_rows = cursor.fetchall()
        disease_list = [r[0] for r in disease_rows if r[0] is not None]
        for disease in disease_list:
            cursor.execute("SELECT date, prediction FROM health_records WHERE user_id=? AND disease=? ORDER BY date ASC", (user_id, disease))
            rows = cursor.fetchall()
            series_data[disease] = {
                "dates": [r[0] for r in rows],
                "values": [_to_float_value(r[1]) for r in rows],
                "raw": [r[1] for r in rows]
            }

        cursor.execute("SELECT disease, COUNT(*) FROM health_records WHERE user_id=? GROUP BY disease", (user_id,))
        breakdown = cursor.fetchall()

        breakdown_labels = [row[0] for row in breakdown if row[0] and row[0].strip().lower() != "general disease"]
        breakdown_counts = [row[1] for row in breakdown if row[0] and row[0].strip().lower() != "general disease"]


        cursor.execute("SELECT id, disease, title, plan_json, created_at FROM programs WHERE user_id=? ORDER BY created_at DESC", (user_id,))
        prog_rows = cursor.fetchall()
        programs = []
        for pr in prog_rows:
            pid, disease, title, plan_json_text, created_at = pr[0], pr[1], pr[2], pr[3], pr[4]
            try:
                plan_obj = json.loads(plan_json_text) if plan_json_text else {}
            except Exception:
                plan_obj = {}
            programs.append({
                "id": pid,
                "disease": disease,
                "title": title,
                "plan": plan_obj,
                "created_at": created_at
            })

          # --- build series_keys but drop 'General' from the list shown in UI ---
        # --- build series_keys but drop 'General Disease' from the list shown in UI ---
        series_keys = ['All'] + [d for d in disease_list if d and d.strip().lower() != 'general disease' and d != 'All']


        # ---- Compute a practical health_index from latest per-disease scores ----
        latest_scores = []
        try:
            for key, sd in series_data.items():
                if not key: 
                    continue
                if str(key).lower() in ('all', 'general'):
                    continue
                vals = sd.get('values', []) or []
                # prefer numeric values in 'values'; if not numeric, try parsing raw
                if vals:
                    last_val = vals[-1]
                    try:
                        # numeric already
                        num = float(last_val)
                    except Exception:
                        # fallback parse from raw text if available
                        rawlist = sd.get('raw', []) or []
                        if rawlist:
                            try:
                                num = float(_to_float_value(rawlist[-1]))
                            except Exception:
                                num = None
                        else:
                            num = None
                    if num is not None:
                        # clamp 0..100
                        latest_scores.append(max(0.0, min(100.0, num)))
        except Exception:
            # tolerate any parsing issues
            latest_scores = []

        if latest_scores:
            health_index = int(round(sum(latest_scores) / len(latest_scores)))
        else:
            # fallback heuristic: more records and fewer distinct diseases -> better index
            try:
                health_index = max(20, min(95, int(round(50 + (records_count - diseases_count) * 2))))
            except Exception:
                health_index = 50

        # ---- Latest overall risk (from 'All' series) for display ----
        latest_date = None
        latest_risk_val = None
        latest_risk_raw = None
        try:
            all_series = series_data.get('All', {})
            dates = all_series.get('dates', []) or []
            values = all_series.get('values', []) or []
            raw = all_series.get('raw', []) or []
            if dates:
                latest_date = dates[-1]
            if raw and raw[-1] is not None:
                # try parsing raw for a probability-like value
                latest_risk_val = _to_float_value(raw[-1])
                latest_risk_raw = raw[-1]
            elif values and values[-1] is not None:
                latest_risk_val = float(values[-1])
            # clamp/round for UI
            if latest_risk_val is not None:
                latest_risk_val = round(float(max(0.0, min(100.0, latest_risk_val))), 1)
        except Exception:
            latest_date = None
            latest_risk_val = None
            latest_risk_raw = None

    # ======= prepare context passed to template =======
    context = {
        "records_count": records_count,
        "next_reminder": reminders[0]["time"] if reminders else None,
        "recommendations": recommendations,
        "diseases_count": diseases_count,
        "medications_count": medications_count,
        "recent_changes": recent_changes,
        "reminders": reminders,
        "recent_predictions": recent_predictions,
        "risk_dates": series_data.get('All', {}).get("dates", []),
        "risk_values": series_data.get('All', {}).get("values", []),
        "breakdown_labels": breakdown_labels,
        "breakdown_counts": breakdown_counts,
        "series_data": series_data,
        "series_keys": series_keys,
        "programs": programs,
        # newly added server-side values for UI:
        "health_index": health_index,
        "latest_risk_val": latest_risk_val,
        "latest_risk_raw": latest_risk_raw,
        "latest_date": latest_date
    }
    return render_template('dashboard.html', **context)


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

# ======== Reminders & tips APIs ========
@app.route('/chat', methods=['POST'])
def chat():
    """
    AI chatbot endpoint powered by OpenAI GPT.
    Only accessible when logged in.
    """
    if 'user_id' not in session:
        return jsonify({"ok": False, "error": "Login required"}), 403

    try:
        data = request.get_json() or {}
        message = (data.get('message') or "").strip()
        if not message:
            return jsonify({"ok": False, "error": "Empty message"}), 400

        # Call GPT
        completion = client.chat.completions.create(
            model="gpt-4o-mini",  # or gpt-4o, gpt-5 when available
            messages=[
                {"role": "system", "content": (
                    "You are a helpful AI health assistant inside a web app. "
                    "Answer user questions clearly. Provide general health info, "
                    "tips, and explanations of their results, but remind them that "
                    "you are not a doctor and urgent symptoms require emergency care."
                )},
                {"role": "user", "content": message}
            ],
            max_tokens=300
        )

        reply = completion.choices[0].message.content

        # Save to chat_logs
        with sqlite3.connect(DB_NAME) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO chat_logs (user_id, message, response, created_at) VALUES (?, ?, ?, ?)",
                (session['user_id'], message[:2000], reply[:2000], datetime.now().strftime("%Y-%m-%d %H:%M"))
            )
            conn.commit()

        return jsonify({"ok": True, "reply": reply})

    except Exception as e:
        app.logger.exception("Chatbot error")
        return jsonify({"ok": False, "error": str(e)}), 500



@app.route('/add_reminder', methods=['POST'])
def add_reminder():
    if 'user_id' not in session:
        flash("Please log in to add reminders.", "warning")
        return redirect(url_for('login'))
    title = request.form.get('reminder_title', '').strip()
    time_str = request.form.get('reminder_time', '').strip()
    repeat = request.form.get('reminder_repeat', 'Once').strip()
    if not title or not time_str:
        flash("Please provide both title and time for the reminder.", "danger")
        return redirect(url_for('dashboard'))
    normalized = time_str
    try:
        if len(time_str) == 5 and time_str.count(':') == 1:
            today = datetime.now().date()
            dt = datetime.strptime(f"{today} {time_str}", "%Y-%m-%d %H:%M")
            normalized = dt.strftime("%Y-%m-%d %H:%M")
        else:
            dt = datetime.fromisoformat(time_str)
            normalized = dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        normalized = time_str
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("INSERT INTO reminders (user_id, title, time, repeat) VALUES (?, ?, ?, ?)",
                       (session['user_id'], title, normalized, repeat))
        conn.commit()
    flash("Reminder added.", "success")
    return redirect(url_for('dashboard'))

@app.route('/delete_reminder/<int:reminder_id>', methods=['POST'])
def delete_reminder(reminder_id):
    if 'user_id' not in session:
        flash("Please log in.", "warning")
        return redirect(url_for('login'))
    user_id = session['user_id']
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM reminders WHERE id=? AND user_id=?", (reminder_id, user_id))
        if cursor.fetchone():
            cursor.execute("DELETE FROM reminders WHERE id=? AND user_id=?", (reminder_id, user_id))
            conn.commit()
            flash("Reminder deleted.", "info")
        else:
            flash("Reminder not found or not authorized.", "danger")
    return redirect(url_for('dashboard'))

@app.route('/snooze_reminder/<int:reminder_id>', methods=['POST'])
def snooze_reminder(reminder_id):
    if 'user_id' not in session:
        flash("Please log in.", "warning")
        return redirect(url_for('login'))
    user_id = session['user_id']
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT time FROM reminders WHERE id=? AND user_id=?", (reminder_id, user_id))
        row = cursor.fetchone()
        if not row:
            flash("Reminder not found.", "danger")
            return redirect(url_for('dashboard'))
        old_time = row[0]
        try:
            if len(old_time) == 5 and old_time.count(':') == 1:
                today = datetime.now().date()
                dt = datetime.strptime(f"{today} {old_time}", "%Y-%m-%d %H:%M")
            else:
                dt = datetime.fromisoformat(old_time)
            dt_new = dt + timedelta(minutes=30)
            new_time = dt_new.strftime("%Y-%m-%d %H:%M")
            cursor.execute("UPDATE reminders SET time=? WHERE id=? AND user_id=?", (new_time, reminder_id, user_id))
            conn.commit()
            flash("Reminder snoozed by 30 minutes.", "success")
        except Exception:
            flash("Could not snooze this reminder (unrecognized time format).", "warning")
    return redirect(url_for('dashboard'))

@app.route('/api/reminders')
def api_reminders():
    if "user_id" not in session:
        return jsonify([]), 200
    user_id = session['user_id']
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, title, time, repeat FROM reminders WHERE user_id=? ORDER BY time ASC", (user_id,))
        rows = cursor.fetchall()
    out = [{"id": r[0], "title": r[1], "time": r[2], "repeat": r[3] if len(r)>3 else 'Once'} for r in rows]
    return jsonify(out)

@app.route('/reminders/view')
def view_reminders():
    if 'user_id' not in session:
        flash("Please log in to view reminders.", "warning")
        return redirect(url_for('login'))

    user_id = session['user_id']
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, title, time, repeat FROM reminders WHERE user_id=? ORDER BY time ASC", (user_id,))
        reminders = [
            {"id": row[0], "title": row[1], "time": row[2], "repeat": row[3]}
            for row in cursor.fetchall()
        ]

    return render_template("view_reminders.html", reminders=reminders)

from flask import jsonify

@app.route('/get_reminders')
def get_reminders():
    if 'user_id' not in session:
        return jsonify([])
    user_id = session['user_id']
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, title, time, repeat FROM reminders WHERE user_id=?", (user_id,))
        rows = cursor.fetchall()
    return jsonify([
        {"id": r[0], "title": r[1], "time": r[2], "repeat": r[3]}
        for r in rows
    ])





@app.route('/add_tip', methods=['POST'])
def add_tip():
    if 'user_id' not in session:
        flash("Please log in to add tips.", "warning")
        return redirect(url_for('login'))

    disease = request.form.get('disease', 'General') or 'General'
    tip = request.form.get('tip', '').strip()
    if not tip:
        flash("Tip content required.", "danger")
        return redirect(url_for('dashboard'))

    date_now = datetime.now().strftime("%Y-%m-%d %H:%M")
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO recommendations (user_id, disease, tip, date) VALUES (?, ?, ?, ?)",
            (session['user_id'], disease, tip, date_now)
        )
        conn.commit()
        saved_id = cursor.lastrowid

    flash("Tip added.", "success")

    # If the request was AJAX (fetch), return JSON containing the saved tip
    if request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.is_json:
        return jsonify({
            "ok": True,
            "tip": {"id": saved_id, "disease": disease, "tip": tip, "date": date_now, "source": "user"}
        }), 200

    # normal POST redirect
    return redirect(url_for('dashboard'))


@app.route('/delete_tip/<int:tip_id>', methods=['POST'])
def delete_tip(tip_id):
    if 'user_id' not in session:
        flash("Please log in.", "warning")
        return redirect(url_for('login'))
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM recommendations WHERE id=? AND user_id=?", (tip_id, session['user_id']))
        conn.commit()
    flash("Tip deleted.", "info")
    return redirect(url_for('dashboard'))

# ======== Predictions & result pages ========
# Render stroke input form (tries multiple template names to match what you named)
@app.route('/stroke_check')
def stroke_check():
    # try commonly used template names so user can name either stroke.html or stroke_model.html
    for tpl in ("stroke_model.html", "stroke.html", "stroke_check.html"):
        try:
            return render_template(tpl)
        except TemplateNotFound:
            continue
    # fallback: inform developer
    return "Stroke check template not found. Please create templates/stroke_model.html or templates/stroke.html"

# Prediction route
@app.route('/predict_stroke', methods=['POST'])
def predict_stroke():
    if stroke_model is None:
        return "Stroke model not loaded. Place models/stroke_model.pkl and restart the server."

    try:
        # Read raw form values (keep categorical as strings where possible)
        gender = request.form.get("gender", "Male")
        age = float(request.form.get("age", 0) or 0)
        hypertension = int(request.form.get("hypertension", 0) or 0)
        heart_disease = int(request.form.get("heart_disease", 0) or 0)
        ever_married = request.form.get("ever_married", "No")
        work_type = request.form.get("work_type", "Private")
        residence = request.form.get("Residence_type", "Urban")
        avg_glucose = request.form.get("avg_glucose_level", "")
        avg_glucose = float(avg_glucose) if avg_glucose not in (None, "", "NaN") else 0.0
        bmi_val = request.form.get("bmi", "")
        bmi_val = float(bmi_val) if bmi_val not in (None, "", "NaN") else 0.0
        smoking = request.form.get("smoking_status", "never smoked")

        # Column names — MUST match what the pipeline expects when it was trained
        cols = [
            "gender","age","hypertension","heart_disease","ever_married",
            "work_type","Residence_type","avg_glucose_level","bmi","smoking_status"
        ]

        # Build a DataFrame with raw values (strings for categorical). This is the recommended way
        # when your saved model is a Pipeline/ColumnTransformer that expects column names
        row = {
            "gender": gender,
            "age": age,
            "hypertension": hypertension,
            "heart_disease": heart_disease,
            "ever_married": ever_married,
            "work_type": work_type,
            "Residence_type": residence,
            "avg_glucose_level": avg_glucose,
            "bmi": bmi_val,
            "smoking_status": smoking
        }
        X_df = pd.DataFrame([row], columns=cols)

        proba_frac = None
        pred_raw = None

        # First try: pass DataFrame (works if your model is a pipeline that accepts DF)
        try:
            if hasattr(stroke_model, "predict_proba"):
                probs = stroke_model.predict_proba(X_df)[0]
                if hasattr(stroke_model, "classes_"):
                    try:
                        pos_idx = list(stroke_model.classes_).index(1)
                    except ValueError:
                        pos_idx = -1
                else:
                    pos_idx = -1
                proba_frac = float(probs[pos_idx]) if pos_idx >= 0 else float(probs[-1])
            elif hasattr(stroke_model, "decision_function"):
                score = stroke_model.decision_function(X_df)[0]
                proba_frac = float(1.0 / (1.0 + np.exp(-score)))
            pred_raw = stroke_model.predict(X_df)[0]
        except Exception as e_df:
            # If the model expects a numeric array instead of a DataFrame with column names,
            # try a fallback by encoding categorical values to conservative integers and use numpy array.
            app.logger.info("stroke_model did not accept DataFrame input — attempting numeric fallback. Error: %s", e_df)

            # conservative encodings (only used for fallback)
            gender_map = {"Male": 1, "Female": 0, "Other": 2}
            smoking_map = {"never smoked": 0, "formerly smoked": 1, "smokes": 2, "Unknown": 3}
            ever_map = {"Yes": 1, "No": 0}
            residence_map = {"Urban": 1, "Rural": 0}
            work_map = {
                "Private": 2, "Self-employed": 3, "Govt_job": 1,
                "children": 0, "Never_worked": 4, "never_worked": 4
            }

            g = gender_map.get(gender, 2)
            s = smoking_map.get(smoking, 3)
            em = ever_map.get(ever_married, 0)
            res = residence_map.get(residence, 1)
            wt = work_map.get(work_type, 2)

            arr = np.array([[g, age, hypertension, heart_disease, em, wt, res, avg_glucose, bmi_val, s]])

            try:
                if hasattr(stroke_model, "predict_proba"):
                    probs = stroke_model.predict_proba(arr)[0]
                    if hasattr(stroke_model, "classes_"):
                        try:
                            pos_idx = list(stroke_model.classes_).index(1)
                        except ValueError:
                            pos_idx = -1
                    else:
                        pos_idx = -1
                    proba_frac = float(probs[pos_idx]) if pos_idx >= 0 else float(probs[-1])
                elif hasattr(stroke_model, "decision_function"):
                    score = stroke_model.decision_function(arr)[0]
                    proba_frac = float(1.0 / (1.0 + np.exp(-score)))
                pred_raw = stroke_model.predict(arr)[0]
            except Exception as e_arr:
                # both strategies failed — re-raise a helpful error
                app.logger.exception("Both DataFrame and numeric-array prediction failed for stroke_model")
                return f"Error during stroke prediction (model input mismatch). Details: df_err={str(e_df)}; arr_err={str(e_arr)}"

        # Normalize prediction result
        try:
            pred_int = int(pred_raw)
            result = "Stroke likely" if pred_int == 1 else "Low stroke risk"
        except Exception:
            s_label = str(pred_raw).lower()
            if "stroke" in s_label or "yes" in s_label or s_label.strip() == "1":
                result = "Stroke likely"
            else:
                result = "Low stroke risk"

        prob_pct = round(proba_frac * 100, 1) if proba_frac is not None else None

        explanation = ""
        if prob_pct is not None:
            explanation = f"Model confidence {prob_pct}%. "
            explanation += ("This indicates elevated stroke risk." if prob_pct >= 50 else "This indicates lower immediate risk but consider prevention.")
        else:
            explanation = "Prediction generated. Confidence not available."

        db_pred_string = result
        if prob_pct is not None:
            db_pred_string = f"{result}|prob:{prob_pct}%"

        saved_id = None
        if "user_id" in session:
            with sqlite3.connect(DB_NAME) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO health_records (user_id, disease, prediction, date) VALUES (?, ?, ?, ?)",
                    (session['user_id'], "Stroke", db_pred_string, datetime.now().strftime("%Y-%m-%d %H:%M"))
                )
                conn.commit()
                saved_id = cursor.lastrowid

        auto_tips = []
        if prob_pct is not None and prob_pct >= 50:
            auto_tips = [
                "If sudden symptoms occur (face droop, weakness, slurred speech) seek emergency care immediately.",
                "Control blood pressure and follow up with your clinician urgently.",
                "Avoid smoking and follow a low-salt diet; keep hydrated."
            ]
        else:
            auto_tips = [
                "Monitor blood pressure regularly and keep physical activity consistent.",
                "Avoid smoking; prioritize healthy diet and weight management."
            ]

        inputs = {
            "gender": gender, "age": age, "hypertension": hypertension,
            "heart_disease": heart_disease, "ever_married": ever_married,
            "work_type": work_type, "Residence_type": residence,
            "avg_glucose_level": avg_glucose, "bmi": bmi_val, "smoking_status": smoking
        }

        plan = generate_stroke_plan(inputs, result, prob_pct)
        return _render_result_page("Stroke", db_pred_string, explanation, prob_pct, saved_id, None, auto_tips, inputs, plan)

    except Exception as e:
        app.logger.exception("predict_stroke failed (outer)")
        return f"Error during stroke prediction: {str(e)}"



@app.route('/diabetes_check')
def diabetes_check():
    return render_template('diabetes.html')

@app.route('/predict_diabetes', methods=['POST'])
def predict_diabetes():
    if diabetes_model is None:
        return "Model not loaded."
    try:
        pregnancies = float(request.form.get('pregnancies', 0) or 0)
        glucose = float(request.form.get('glucose', 0) or 0)
        blood_pressure = float(request.form.get('blood_pressure', 0) or 0)
        skin_thickness = float(request.form.get('skin_thickness', 0) or 0)
        insulin = float(request.form.get('insulin', 0) or 0)
        bmi = float(request.form.get('bmi', 0) or 0)
        dpf = float(request.form.get('dpf', 0) or 0)
        age = float(request.form.get('age', 0) or 0)

        features = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])

        proba_frac = None
        try:
            if hasattr(diabetes_model, "predict_proba"):
                probs = diabetes_model.predict_proba(features)[0]
                if hasattr(diabetes_model, "classes_"):
                    try:
                        pos_idx = list(diabetes_model.classes_).index(1)
                    except ValueError:
                        pos_idx = -1
                else:
                    pos_idx = -1
                proba_frac = float(probs[pos_idx]) if pos_idx >= 0 else float(probs[-1])
            elif hasattr(diabetes_model, "decision_function"):
                score = diabetes_model.decision_function(features)[0]
                proba_frac = float(1.0 / (1.0 + np.exp(-score)))
        except Exception:
            proba_frac = None

        prediction_raw = diabetes_model.predict(features)[0]
        result = "Diabetic" if int(prediction_raw) == 1 else "Not Diabetic"

        feature_names = ["Pregnancies", "Glucose", "Blood Pressure", "Skin Thickness", "Insulin", "BMI", "DPF", "Age"]
        vals = [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]
        refs = [0.0, 100.0, 80.0, 20.0, 80.0, 25.0, 0.3, 40.0]
        weights = [1.0, 3.0, 1.0, 0.7, 0.8, 2.0, 1.0, 1.2]
        scores = []
        for v, ref, w in zip(vals, refs, weights):
            denom = ref if ref != 0 else 1.0
            scores.append(w * (abs(v - ref) / denom))
        idx_sorted = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top_idx = idx_sorted[:2]
        top_feats = [f"{feature_names[i]} ({vals[i]})" for i in top_idx]

        prob_pct = round((proba_frac * 100), 1) if proba_frac is not None else None
        if prob_pct is not None:
            if result == "Diabetic":
                explanation = f"Model confidence {prob_pct}%. Top contributors: {top_feats[0]} and {top_feats[1]}."
            else:
                explanation = f"Model confidence {prob_pct}%. Most influential inputs: {top_feats[0]} and {top_feats[1]}."
        else:
            explanation = f"Top contributors: {top_feats[0]} and {top_feats[1]}. Confidence not available."

        db_pred_string = result
        if prob_pct is not None:
            db_pred_string = f"{result}|prob:{prob_pct}%"

        saved_id = None
        if "user_id" in session:
            with sqlite3.connect(DB_NAME) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO health_records (user_id, disease, prediction, date)
                    VALUES (?, ?, ?, ?)
                """, (session['user_id'], "Diabetes", db_pred_string, datetime.now().strftime("%Y-%m-%d %H:%M")))
                conn.commit()
                saved_id = cursor.lastrowid

        positive_flag = ("diabetic" in result.lower()) or (prob_pct is not None and prob_pct >= 50)
        auto_tips = []
        if positive_flag:
            auto_tips = [
                "See a healthcare provider for confirmatory tests (HbA1c / fasting glucose).",
                "Reduce intake of refined sugars and processed carbs.",
                "Aim for 30 minutes of moderate exercise most days (walking, cycling).",
                "Monitor blood glucose regularly and maintain a log.",
                "Follow up with clinician as advised."
            ]
        else:
            auto_tips = [
                "Maintain a balanced diet and avoid excessive sugar.",
                "Keep active — 30 min daily helps reduce risk.",
                "Monitor glucose occasionally if you have family history."
            ]

        inputs = {
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "Blood Pressure": blood_pressure,
            "Skin Thickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "Diabetes Pedigree Function": dpf,
            "Age": age
        }

        plan = generate_diabetes_plan(inputs, result, prob_pct if prob_pct is not None else None)
        return _render_result_page("Diabetes", db_pred_string, explanation, prob_pct, saved_id, None, auto_tips, inputs, plan)
    except Exception as e:
        app.logger.exception("predict_diabetes failed")
        return f"Error: {str(e)}"

# ======== Heart ========
@app.route('/heart_check')
def heart_check():
    return render_template('heart.html')

@app.route('/predict_heart', methods=['POST'])
def predict_heart():
    if heart_model is None:
        return "Model not loaded."
    try:
        fields = ["age", "sex", "cp", "trestbps", "chol", "fbs",
                  "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
        vals = [float(request.form.get(field, 0) or 0) for field in fields]
        features = [vals]

        proba_frac = None
        try:
            if hasattr(heart_model, "predict_proba"):
                probs = heart_model.predict_proba(features)[0]
                if hasattr(heart_model, "classes_"):
                    try:
                        pos_idx = list(heart_model.classes_).index(1)
                    except ValueError:
                        pos_idx = -1
                else:
                    pos_idx = -1
                proba_frac = float(probs[pos_idx]) if pos_idx >= 0 else float(probs[-1])
            elif hasattr(heart_model, "decision_function"):
                score = heart_model.decision_function(features)[0]
                proba_frac = float(1.0 / (1.0 + np.exp(-score)))
        except Exception:
            proba_frac = None

        pred_raw = heart_model.predict(features)[0]
        result = "Heart Disease Detected" if int(pred_raw) == 1 else "No Heart Disease"

        feature_names = ["Age","Sex","Chest Pain","RestingBP","Cholesterol","FastingBS","RestECG","MaxHR","ExerciseAngina","OldPeak","Slope","CA","Thal"]
        refs = [50, 0, 0, 120, 200, 0, 0, 130, 0, 0.0, 1, 0, 2]
        weights = [1.0, 0.5, 2.0, 1.2, 1.8, 0.8, 0.8, 2.0, 1.2, 1.0, 0.8, 1.0, 1.0]
        scores = []
        for v, ref, w in zip(vals, refs, weights):
            denom = ref if ref != 0 else 1.0
            scores.append(w * (abs(v - ref) / denom))
        idx_sorted = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top_feats = [f"{feature_names[i]} ({vals[i]})" for i in idx_sorted[:2]]

        prob_pct = round((proba_frac * 100), 1) if proba_frac is not None else None
        explanation = (f"Model confidence {prob_pct}%. " if prob_pct is not None else "") + f"Top contributors: {top_feats[0]} and {top_feats[1]}."

        db_pred_string = result
        if prob_pct is not None:
            db_pred_string = f"{result}|prob:{prob_pct}%"

        saved_id = None
        if "user_id" in session:
            with sqlite3.connect(DB_NAME) as conn:
                cursor = conn.cursor()
                cursor.execute("INSERT INTO health_records (user_id, disease, prediction, date) VALUES (?, ?, ?, ?)",
                               (session['user_id'], "Heart Disease", db_pred_string, datetime.now().strftime("%Y-%m-%d %H:%M")))
                conn.commit()
                saved_id = cursor.lastrowid

        positive_flag = ("detected" in result.lower()) or (prob_pct is not None and prob_pct >= 50)
        auto_tips = []
        if positive_flag:
            auto_tips = [
                "See a cardiologist for confirmatory tests (ECG, stress test).",
                "Reduce dietary salt and processed foods.",
                "Start supervised moderate exercise (doctor's approval first).",
            ]
        else:
            auto_tips = [
                "Maintain regular exercise and a heart-healthy diet.",
                "Monitor blood pressure regularly."
            ]

        inputs = dict(zip(feature_names, vals))

        # Build a small plan-like dict for heart (simple 1-week starter)
        plan = {
            "title": "1-Week Heart Health Starter",
            "goal": "Reduce cardiovascular risk and schedule medical follow-up if advised.",
            "intensity": "moderate" if positive_flag else "low",
            "monitoring_every_days": 7,
            "risk_bucket": "high" if positive_flag else "low",
            "summary": {"prediction": result, "confidence_pct": prob_pct, "personal": {}},
            "weeks": [
                {"week": "Week 1 — Starter", "days": [
                    {"day": "Day 1", "tasks": ["Schedule clinician follow-up if advised.", "30 min light walk."]},
                    {"day": "Day 2", "tasks": ["Lower salt intake.", "10 min mobility routine."]},
                    {"day": "Day 3", "tasks": ["30 min walk.", "Record resting pulse."]},
                    {"day": "Day 4", "tasks": ["Light strength session (bodyweight).", "Avoid heavy meals before bed."]},
                    {"day": "Day 5", "tasks": ["30 min walk or cycle.", "Relaxation/breathing exercise."]},
                    {"day": "Day 6", "tasks": ["Active recovery: mobility and short walk."]},
                    {"day": "Day 7", "tasks": ["Weekly checkpoint: note changes & plan next week."]},
                ]}
            ],
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
        }

        return _render_result_page("Heart Disease", db_pred_string, explanation, prob_pct, saved_id, None, auto_tips, inputs, plan)
    except Exception as e:
        app.logger.exception("predict_heart failed")
        return f"Error: {str(e)}"

# ======== Mental ========
@app.route('/mental_check')
def mental_check():
    return render_template('mental.html')

@app.route('/predict_mental', methods=['POST'])
def predict_mental():
    if mental_model is None:
        return "Mental model not loaded. Please train model and place models/mental_model.pkl."
    try:
        phq = []
        for i in range(1,10):
            key = f"phq{i}"
            val = request.form.get(key, "")
            val_num = float(val) if val != "" else 0.0
            phq.append(val_num)

        features = np.array([phq])

        proba_frac = None
        try:
            if hasattr(mental_model, "predict_proba"):
                probs = mental_model.predict_proba(features)[0]
                if hasattr(mental_model, "classes_"):
                    try:
                        pos_idx = list(mental_model.classes_).index(1)
                    except ValueError:
                        pos_idx = -1
                else:
                    pos_idx = -1
                proba_frac = float(probs[pos_idx]) if pos_idx >= 0 else float(probs[-1])
            elif hasattr(mental_model, "decision_function"):
                score = mental_model.decision_function(features)[0]
                proba_frac = float(1.0 / (1.0 + np.exp(-score)))
        except Exception:
            proba_frac = None

        pred_raw = mental_model.predict(features)[0]
        result = "Likely depressive symptoms (PHQ-9 >= 10)" if int(pred_raw) == 1 else "No strong depressive symptoms detected (PHQ-9 < 10)"
        total_score = int(sum(phq))

        symptom_names = [f"PHQ{i}" for i in range(1,10)]
        paired = list(zip(symptom_names, phq))
        paired_sorted = sorted(paired, key=lambda x: x[1], reverse=True)
        top_two = [f"{paired_sorted[0][0]} ({paired_sorted[0][1]})", f"{paired_sorted[1][0]} ({paired_sorted[1][1]})"]

        prob_pct = round((proba_frac * 100), 1) if proba_frac is not None else None
        if prob_pct is not None:
            explanation = f"Model confidence {prob_pct}%. Top symptom items: {top_two[0]} and {top_two[1]}."
        else:
            explanation = f"PHQ-9 score {total_score}. Top symptom items: {top_two[0]} and {top_two[1]}."

        db_pred_string = f"score:{total_score}|label:{result}"
        if prob_pct is not None:
            db_pred_string = f"{db_pred_string}|prob:{prob_pct}%"

        saved_id = None
        if "user_id" in session:
            with sqlite3.connect(DB_NAME) as conn:
                cursor = conn.cursor()
                cursor.execute("INSERT INTO health_records (user_id, disease, prediction, date) VALUES (?, ?, ?, ?)",
                               (session['user_id'], "Mental Health (PHQ-9)", db_pred_string, datetime.now().strftime("%Y-%m-%d %H:%M")))
                conn.commit()
                saved_id = cursor.lastrowid

        positive_flag = ("likely depressive" in result.lower()) or (prob_pct is not None and prob_pct >= 50)
        if positive_flag:
            auto_tips = [
                "Contact a mental health professional for assessment.",
                "Prioritize sleep hygiene and daily activity.",
                "Reach out to trusted support persons; consider therapy."
            ]
        else:
            auto_tips = [
                "Monitor mood, maintain routine and regular exercise.",
                "Use healthy coping strategies and social connection."
            ]

        inputs = {"PHQ-9 total": total_score}

        # small starter plan for mental health
        plan = {
            "title": "1-Week Mental Health Starter",
            "goal": "Short-term self-care, monitoring and plan for professional assessment if symptoms persist.",
            "intensity": "high" if positive_flag else "low",
            "monitoring_every_days": 7,
            "risk_bucket": "high" if positive_flag else "low",
            "summary": {"prediction": result, "confidence_pct": prob_pct, "personal": {"PHQ-9": total_score}},
            "weeks": [
                {"week": "Week 1 — Starter", "days": [
                    {"day": "Day 1", "tasks": ["Record mood & sleep time.", "30 min walk or light activity."]},
                    {"day": "Day 2", "tasks": ["Practice brief breathing exercises (5–10 min)."]},
                    {"day": "Day 3", "tasks": ["Social contact: call or message a friend/family."]},
                    {"day": "Day 4", "tasks": ["Try a behavioural activation task (small enjoyable task)."]},
                    {"day": "Day 5", "tasks": ["Continue routine: sleep, activity, food."]},
                    {"day": "Day 6", "tasks": ["If symptoms worsen, contact a professional."]},
                    {"day": "Day 7", "tasks": ["Weekly checkpoint: consider next-step plans (therapy/assessment)."]},
                ]}
            ],
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
        }

        return _render_result_page("Mental Health (PHQ-9)", db_pred_string, explanation, prob_pct, saved_id, None, auto_tips, inputs, plan)
    except Exception as e:
        app.logger.exception("predict_mental failed")
        return f"Error: {str(e)}"

# ======== BMI route: support GET and POST so url_for('bmi') resolves ========
@app.route('/bmi', methods=['GET', 'POST'])
def bmi():
    # If GET, render bmi form (if you have bmi.html). Otherwise redirect to dashboard.
    if request.method == 'GET':
        # If you have a template to show a BMI form, render it. Otherwise redirect.
        try:
            return render_template('bmi.html')
        except TemplateNotFound:
            # If no form template, show dashboard
            return redirect(url_for('dashboard'))

    # POST -> compute BMI
    try:
        weight = float(request.form.get('weight', 0) or 0)
        height_cm = float(request.form.get('height', 0) or 0)
        height = height_cm / 100.0 if height_cm else 0.0
        if height <= 0:
            flash("Invalid height", "danger")
            return redirect(url_for('dashboard'))
        bmi_value = round(weight / (height ** 2), 2)
        if bmi_value < 18.5:
            category = "Underweight"
        elif 18.5 <= bmi_value < 25:
            category = "Normal weight"
        elif 25 <= bmi_value < 30:
            category = "Overweight"
        else:
            category = "Obese"

        db_pred_string = f"{bmi_value} ({category})"
        saved_id = None
        if "user_id" in session:
            with sqlite3.connect(DB_NAME) as conn:
                cursor = conn.cursor()
                cursor.execute("INSERT INTO health_records (user_id, disease, prediction, date) VALUES (?, ?, ?, ?)",
                               (session['user_id'], "BMI", db_pred_string, datetime.now().strftime("%Y-%m-%d %H:%M")))
                conn.commit()
                saved_id = cursor.lastrowid

        explanation = f"Your BMI is {bmi_value} which is categorized as {category}."
        auto_tips = []
        if category in ["Overweight", "Obese"]:
            auto_tips = [
                "Adopt a calorie-controlled diet with more whole foods and vegetables.",
                "Aim for at least 150 minutes of moderate aerobic activity per week.",
                "Consult a nutritionist or your doctor for a tailored plan."
            ]
        elif category == "Underweight":
            auto_tips = [
                "Increase calorie intake with nutritious, calorie-dense foods.",
                "Consider medical check if unexplained weight loss."
            ]
        else:
            auto_tips = ["Great — maintain your weight with balanced diet and regular activity."]

        inputs = {"Weight (kg)": weight, "Height (cm)": height_cm}
        return _render_result_page("BMI", db_pred_string, explanation, None, saved_id, None, auto_tips, inputs, None)
    except Exception as e:
        app.logger.exception("BMI calculation failed")
        flash(f"Error calculating BMI: {e}", "danger")
        return redirect(url_for('dashboard'))

# ======== Records pages ========
@app.route('/records')
def records():
    if "user_id" not in session:
        return redirect(url_for('login'))
    user_id = session["user_id"]
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, disease, prediction, date
            FROM health_records
            WHERE user_id=?
            ORDER BY date DESC
        """, (user_id,))
        rows = cursor.fetchall()
    records = [{"id": r[0], "disease": r[1], "prediction": r[2], "date": r[3]} for r in rows]
    return render_template('records.html', records=records)

@app.route('/view_prediction/<int:record_id>')
def view_prediction(record_id):
    if "user_id" not in session:
        return redirect(url_for('login'))
    user_id = session['user_id']
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, disease, prediction, date FROM health_records WHERE id=? AND user_id=?", (record_id, user_id))
        row = cursor.fetchone()
    if not row:
        flash("Record not found or you don't have permission to view it.", "warning")
        return redirect(url_for('records'))
    rec = {"id": row[0], "disease": row[1], "prediction": row[2], "date": row[3]}
    return render_template('view_prediction.html', rec=rec)

@app.route('/delete_record/<int:record_id>', methods=['POST'])
def delete_record(record_id):
    if "user_id" not in session:
        return redirect(url_for('login'))
    user_id = session['user_id']
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM health_records WHERE id=? AND user_id=?", (record_id, user_id))
        row = cursor.fetchone()
        if not row:
            flash("Record not found or you don't have permission to delete it.", "warning")
            return redirect(url_for('records'))
        cursor.execute("DELETE FROM health_records WHERE id=? AND user_id=?", (record_id, user_id))
        conn.commit()
    flash("Record deleted.", "success")
    return redirect(url_for('records'))

@app.route('/api/record/<int:record_id>')
def api_record(record_id):
    if "user_id" not in session:
        return jsonify({"error": "not logged in"}), 401
    user_id = session['user_id']
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, disease, prediction, date FROM health_records WHERE id=? AND user_id=?", (record_id, user_id))
        row = cursor.fetchone()
    if not row:
        return jsonify({"error": "not found"}), 404
    rec = {"id": row[0], "disease": row[1], "prediction": row[2], "date": row[3]}
    return jsonify(rec)

@app.route('/export_records')
def export_records():
    if "user_id" not in session:
        flash("Please log in to export records.", "warning")
        return redirect(url_for('login'))
    user_id = session['user_id']
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, disease, prediction, date FROM health_records WHERE user_id=? ORDER BY date DESC", (user_id,))
        rows = cursor.fetchall()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['id', 'disease', 'prediction', 'date'])
    for r in rows:
        writer.writerow(r)
    csv_text = output.getvalue()
    output.close()
    return Response(csv_text, mimetype='text/csv', headers={"Content-disposition": "attachment; filename=health_records.csv"})

# ======== Save / view program endpoints ========
@app.route('/save_program', methods=['POST'])
def save_program():
    if 'user_id' not in session:
        return jsonify({"error": "not logged in"}), 401
    user_id = session['user_id']
    data = request.get_json() or {}
    disease = data.get('disease', 'Unknown')
    title = data.get('title', f"{disease} plan")
    plan_json = json.dumps(data.get('plan', {}), ensure_ascii=False)
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("INSERT INTO programs (user_id, disease, title, plan_json, created_at) VALUES (?, ?, ?, ?, ?)",
                       (user_id, disease, title, plan_json, datetime.now().strftime("%Y-%m-%d %H:%M")))
        conn.commit()
        pid = cursor.lastrowid
    view_url = url_for('view_program', program_id=pid)
    return jsonify({"ok": True, "program_id": pid, "view_url": view_url}), 200

@app.route('/view_program/<int:program_id>')
def view_program(program_id):
    if "user_id" not in session:
        return redirect(url_for('login'))
    user_id = session['user_id']
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, disease, title, plan_json, created_at FROM programs WHERE id=? AND user_id=?", (program_id, user_id))
        row = cursor.fetchone()
    if not row:
        flash("Program not found or you don't have permission to view it.", "warning")
        return redirect(url_for('dashboard'))
    pid, disease, title, plan_json_text, created_at = row
    try:
        plan_obj = json.loads(plan_json_text) if plan_json_text else {}
    except Exception:
        plan_obj = {}
    return render_template('view_program.html', program={"id": pid, "disease": disease, "title": title, "plan": plan_obj, "created_at": created_at})

# ======== Run app ========
if __name__ == '__main__':
    init_db()
    app.run(debug=True)
