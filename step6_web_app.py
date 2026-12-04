# -*- coding: utf-8 -*-
"""
Smart Iris Biometric Identity & Achievement Verification System
Run:  streamlit run step6_web_app.py
"""

import base64
import csv
import html
import io
import json
import random
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "MMU-Iris-Database"
MODEL_PATH = BASE_DIR / "iris_cnn_model.pth"
DB_PATH = BASE_DIR / "iris_profiles.db"

RAD_RES, ANG_RES = 64, 128
TOTAL_IDS = 45
CONFIDENCE_THRESHOLD = 70.0  # below this, no identity card is shown

# OpenCV uses BGR order
EMERALD_BGR = (149, 201, 129)   # #81C995
SKY_BGR = (248, 180, 138)       # #8AB4F8


# =====================================================================
# CNN model (must match the training architecture)
# =====================================================================
class IrisCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 32, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


@st.cache_resource(show_spinner="جارِ تحميل النموذج...")
def load_model(model_path, modified_time):
    """modified_time refreshes the cache when the weights file changes."""
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in checkpoint:
                checkpoint = checkpoint[key]
                break
    state = {k.removeprefix("module."): v for k, v in checkpoint.items()}
    num_classes = state["classifier.4.weight"].shape[0]
    model = IrisCNN(num_classes)
    model.load_state_dict(state)
    model.eval()
    return model, num_classes


# =====================================================================
# Image preprocessing
# =====================================================================
def decode_gray(data):
    """Decode image bytes to grayscale (safe with non-English Windows paths)."""
    buffer = np.frombuffer(data, dtype=np.uint8)
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)


def detect_pupil(gray):
    blurred = cv2.medianBlur(gray, 5)
    _, thresh = cv2.threshold(blurred, 30, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    (x, y), radius = cv2.minEnclosingCircle(largest)
    if not 8 < radius < 80:
        return None
    r_pupil = int(radius)
    return int(x), int(y), r_pupil, int(r_pupil * 2.4)


def rubber_sheet(gray, cx, cy, r_pupil, r_iris, rad_res=RAD_RES, ang_res=ANG_RES):
    """Daugman rubber sheet: polar ring -> (rad_res, ang_res) uint8 strip."""
    theta = np.linspace(0, 2 * np.pi, ang_res)
    radii = np.linspace(r_pupil, r_iris, rad_res)
    xs = (cx + np.outer(radii, np.cos(theta))).astype(int)
    ys = (cy + np.outer(radii, np.sin(theta))).astype(int)
    height, width = gray.shape
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    strip = np.zeros((rad_res, ang_res), dtype=np.uint8)
    strip[inside] = gray[ys[inside], xs[inside]]
    return strip


def preprocess(gray):
    """Return a dict of results, or None if segmentation fails."""
    circles = detect_pupil(gray)
    if circles is None:
        return None
    cx, cy, r_pupil, r_iris = circles
    normalized = rubber_sheet(gray, cx, cy, r_pupil, r_iris)
    equalized = cv2.equalizeHist(normalized)
    _, mask = cv2.threshold(cv2.medianBlur(gray, 5), 30, 255, cv2.THRESH_BINARY_INV)
    tensor = (equalized.astype(np.float32) / 255.0).reshape(1, 1, RAD_RES, ANG_RES)

    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.circle(overlay, (cx, cy), r_pupil, EMERALD_BGR, 2, cv2.LINE_AA)
    cv2.circle(overlay, (cx, cy), r_iris, SKY_BGR, 2, cv2.LINE_AA)
    cv2.circle(overlay, (cx, cy), 2, EMERALD_BGR, -1, cv2.LINE_AA)

    return {
        "tensor": tensor,
        "strip": equalized,
        "original": gray,
        "mask": mask,
        "normalized": normalized,
        "overlay": cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
        "cx": cx,
        "cy": cy,
        "r_pupil": r_pupil,
        "r_iris": r_iris,
    }


# =====================================================================
# Dataset and class-index mapping
# =====================================================================
def list_dataset_images():
    """Return [(subject_id, path), ...] for every .bmp inside folders 1..45."""
    items = []
    if not DATASET_DIR.is_dir():
        return items
    for folder in DATASET_DIR.iterdir():
        if folder.is_dir() and folder.name.isdecimal() and 1 <= int(folder.name) <= TOTAL_IDS:
            items += [
                (int(folder.name), p)
                for p in sorted(folder.rglob("*"))
                if p.is_file() and p.suffix.lower() == ".bmp"
            ]
    return sorted(items)


def candidate_mappings(num_classes):
    """The usual ways training scripts turn folder names into class indices."""
    mappings = {}
    if num_classes <= TOTAL_IDS:
        mappings["ترتيب رقمي (index + 1)"] = {i: i + 1 for i in range(num_classes)}
        names = sorted(str(i) for i in range(1, num_classes + 1))
        mappings["ترتيب أبجدي (ImageFolder / sorted)"] = {i: int(n) for i, n in enumerate(names)}
    else:
        mappings["رقم المجلد مباشرة (label = ID)"] = {
            i: i for i in range(num_classes) if 1 <= i <= TOTAL_IDS
        }
    return mappings


@st.cache_data(show_spinner="جارِ التحقق من ترتيب الفئات...")
def detect_mapping(_model, num_classes, model_stamp, dataset_stamp):
    """Pick the mapping that agrees best with one or two images per subject."""
    samples, per_subject = [], {}
    for subject_id, path in list_dataset_images():
        if per_subject.get(subject_id, 0) >= 2:
            continue
        result = preprocess_file(path)
        if result is not None:
            samples.append((subject_id, result["tensor"]))
            per_subject[subject_id] = per_subject.get(subject_id, 0) + 1

    mappings = candidate_mappings(num_classes)
    if not samples:
        return next(iter(mappings)), None

    batch = torch.from_numpy(np.concatenate([t for _, t in samples]))
    with torch.no_grad():
        predictions = _model(batch).argmax(dim=1).tolist()

    scores = {
        name: sum(mapping.get(p) == s for p, (s, _) in zip(predictions, samples)) / len(samples)
        for name, mapping in mappings.items()
    }
    best = max(scores, key=scores.get)
    return best, scores[best]


def preprocess_file(path):
    gray = decode_gray(Path(path).read_bytes())
    return None if gray is None else preprocess(gray)


def predict(model, tensor, mapping):
    with torch.no_grad():
        probabilities = torch.softmax(model(torch.from_numpy(tensor)), dim=1)[0]
    values = probabilities.tolist()
    order = sorted(range(len(values)), key=values.__getitem__, reverse=True)[:3]
    return [(mapping.get(i), values[i] * 100) for i in order]


# =====================================================================
# SQLite database (demo records are fictional)
# =====================================================================
SEED_PROFILES = [
    ("أحمد علي الجبوري", "طالب دراسات عليا", "هندسة الحاسوب", "نشط", "المركز الأول في مسابقة الذكاء الاصطناعي الجامعية"),
    ("زينب حسين الموسوي", "باحثة", "علوم الحاسوب", "نشط", "نشر بحث محكّم في مجال الرؤية الحاسوبية"),
    ("مصطفى كريم العبيدي", "مهندس شبكات", "تقنية المعلومات", "نشط", "تصميم شبكة آمنة للحرم الجامعي"),
    ("فاطمة محمد الساعدي", "أستاذة مساعدة", "نظم المعلومات", "نشط", "جائزة التميز في التدريس الجامعي"),
    ("عمر خالد الدليمي", "طالب", "الأمن السيبراني", "نشط", "الفوز في تحدي حماية الأنظمة (CTF)"),
    ("مريم جاسم التميمي", "مطوّرة برمجيات", "هندسة البرمجيات", "نشط", "تطوير منصة إلكترونية لخدمات الطلبة"),
    ("علي حسن الكعبي", "فني مختبر", "الهندسة الإلكترونية", "نشط", "تأهيل مختبر الأنظمة المدمجة"),
    ("نور صباح الربيعي", "طالبة", "الهندسة الطبية الحيوية", "نشط", "مشروع متميز في معالجة الصور الطبية"),
    ("حيدر ماجد الخفاجي", "رئيس قسم", "هندسة الاتصالات", "نشط", "الإشراف على عشرين مشروع تخرج متميز"),
    ("سارة وليد العاني", "محللة بيانات", "علم البيانات", "نشط", "بناء لوحة تحليلات لدعم القرار الأكاديمي"),
]

STATUS_OPTIONS = ["نشط", "قيد المراجعة", "موقوف"]
# Only these exact values allow the identity card to be shown
ACTIVE_STATUSES = {"نشط", "مصرح له بالدخول (Authorized)"}


def default_profiles():
    first = ["ياسر", "هدى", "سيف", "رنا", "مهند", "دعاء", "أنس"]
    father = ["عادل", "سعد", "فاضل", "ناصر", "رعد"]
    family = ["الشمري", "الزبيدي", "البياتي", "اللامي", "الحيالي", "العزاوي"]
    roles = ["طالب/ة", "باحث/ة", "مهندس/ة", "مبرمج/ة", "معيد/ة"]
    departments = ["هندسة الحاسوب", "علوم الحاسوب", "تقنية المعلومات", "الأمن السيبراني", "علم البيانات"]
    achievements = [
        "المشاركة في المعرض العلمي السنوي",
        "إكمال برنامج تدريبي في تعلم الآلة",
        "المساهمة في مشروع برمجي لخدمة الكلية",
        "شهادة تقدير للعمل التطوعي التقني",
        "تقديم ورشة عمل حول البرمجة بلغة Python",
        "التفوق الأكاديمي خلال العام الدراسي",
    ]
    for i in range(len(SEED_PROFILES) + 1, TOTAL_IDS + 1):
        k = i - 11
        yield (
            i,
            f"{first[k % 7]} {father[k % 5]} {family[k % 6]}",
            roles[k % 5],
            departments[(k // 2) % 5],
            "نشط",
            achievements[k % 6],
        )


PROFILE_COLUMNS = ["iris_id", "full_name", "role", "department", "status", "achievement"]


def read_old_profiles(conn):
    """
    If an older 'profiles' table has a different structure, keep it as a backup
    and return its rows. Returns [] when no migration is needed.
    """
    info = conn.execute("PRAGMA table_info(profiles)").fetchall()
    if not info:
        return []
    names = [column[1] for column in info]
    compatible = names == PROFILE_COLUMNS and info[0][2].upper() == "INTEGER" and info[0][5] == 1
    if compatible:
        return []
    cursor = conn.execute("SELECT * FROM profiles")
    keys = [d[0] for d in cursor.description]
    rows = [dict(zip(keys, values)) for values in cursor.fetchall()]
    backup = "profiles_backup_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    conn.execute(f"ALTER TABLE profiles RENAME TO {backup}")
    return rows


def restore_profiles(conn, old_rows):
    """Copy old values over the defaults; empty or missing values are skipped."""
    for row in old_rows:
        try:
            iris_id = int(str(row.get("iris_id")).strip())
        except ValueError:
            continue
        if not 1 <= iris_id <= TOTAL_IDS:
            continue
        for column in PROFILE_COLUMNS[1:]:
            if row.get(column) not in (None, ""):
                conn.execute(f"UPDATE profiles SET {column} = ? WHERE iris_id = ?",
                             (str(row[column]), iris_id))


def init_db():
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        # One transaction: a failed migration leaves the old table unchanged
        conn.execute("BEGIN IMMEDIATE")
        old_rows = read_old_profiles(conn)
        conn.execute(
            """CREATE TABLE IF NOT EXISTS profiles (
                   iris_id INTEGER PRIMARY KEY CHECK (iris_id BETWEEN 1 AND 45),
                   full_name TEXT NOT NULL,
                   role TEXT,
                   department TEXT,
                   status TEXT,
                   achievement TEXT
               )"""
        )
        rows = [(i, *p) for i, p in enumerate(SEED_PROFILES, start=1)]
        rows += list(default_profiles())
        conn.execute(
            """CREATE TABLE IF NOT EXISTS scan_log (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   scanned_at TEXT NOT NULL,
                   source TEXT,
                   predicted_id INTEGER,
                   confidence REAL,
                   outcome TEXT
               )"""
        )
        # OR IGNORE keeps the user's edits across restarts
        conn.executemany("INSERT OR IGNORE INTO profiles VALUES (?, ?, ?, ?, ?, ?)", rows)
        restore_profiles(conn, old_rows)


def get_profile(iris_id):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM profiles WHERE iris_id = ?", (iris_id,)).fetchone()
    return dict(row) if row else None


def get_all_profiles():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM profiles ORDER BY iris_id")]


def save_profile(iris_id, full_name, role, department, status, achievement):
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute(
            """INSERT INTO profiles VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(iris_id) DO UPDATE SET
                   full_name = excluded.full_name,
                   role = excluded.role,
                   department = excluded.department,
                   status = excluded.status,
                   achievement = excluded.achievement""",
            (iris_id, full_name, role, department, status, achievement),
        )


def log_scan(source, predicted_id, confidence, outcome):
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute(
            "INSERT INTO scan_log (scanned_at, source, predicted_id, confidence, outcome) "
            "VALUES (?, ?, ?, ?, ?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), source, predicted_id,
             round(confidence, 2), outcome),
        )


def get_log():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM scan_log ORDER BY id DESC")]


# =====================================================================
# UI helpers
# =====================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Tajawal:wght@400;500;700;800&display=swap');
:root { --bg:#131314; --card:#1E1F20; --soft:#26282B; --line:#303338; --text:#E6E8EB;
        --muted:#9AA0A8; --blue:#8AB4F8; --mint:#81C995; --amber:#FDD663; --lilac:#C3A6FF; }
.stApp { color:var(--text); font-family:'Space Grotesk','Tajawal',sans-serif; background-color:var(--bg);
        background-image:linear-gradient(rgba(138,180,248,.045) 1px,transparent 1px),
        linear-gradient(90deg,rgba(138,180,248,.045) 1px,transparent 1px); background-size:44px 44px; }
header[data-testid="stHeader"] { background:transparent; }
[data-testid="stDecoration"] { display:none; }
.block-container { max-width:1220px; padding-top:3.2rem; }
h1,h2,h3,h4,p,label { color:var(--text); font-family:'Space Grotesk','Tajawal',sans-serif; }

/* hero */
.hero { display:grid; grid-template-columns:1fr 270px; gap:24px; align-items:center; padding:38px 42px;
        border-radius:34px 8px 34px 8px; background:linear-gradient(120deg,#1E1F20 45%,#1C2638);
        border:1px solid var(--line); }
.chip { display:inline-block; padding:5px 14px; border-radius:99px; background:#1F3327; color:var(--mint);
        font-size:.78rem; letter-spacing:2px; }
.hero h1 { font-size:2.5rem; line-height:1.18; margin:16px 0 10px; padding:0; color:var(--text); }
.hero h1 em { font-style:normal; background:linear-gradient(90deg,var(--blue),var(--lilac),var(--mint));
        -webkit-background-clip:text; background-clip:text; color:transparent; }
.hero p { direction:rtl; text-align:left; color:var(--muted); margin:0; font-size:1.08rem; }
.eye { width:100%; max-width:260px; justify-self:center; }
.eye .r { transform-origin:120px 120px; animation:spin 18s linear infinite; }
.eye .r2 { animation-duration:11s; animation-direction:reverse; }
.eye .pulse { transform-origin:120px 120px; animation:pulse 3.2s ease-in-out infinite; }
@keyframes spin { to { transform:rotate(360deg); } }
@keyframes pulse { 50% { transform:scale(1.18); } }
@media (max-width:760px) { .hero { grid-template-columns:1fr; padding:26px; } .hero h1 { font-size:1.7rem; } }

/* stat ribbon */
.ribbon { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:14px; margin:16px 0 22px; }
.stat { background:var(--card); border:1px solid var(--line); border-radius:22px 6px 22px 6px; padding:16px 20px; }
.stat small { color:var(--muted); display:block; direction:rtl; text-align:right; }
.stat b { display:block; font-size:2rem; color:var(--tone); text-align:right; }

/* navigation dock */
.stTabs [data-baseweb="tab-list"] { gap:6px; background:#1A1B1D; padding:7px; border-radius:99px;
        border:1px solid var(--line); overflow-x:auto; }
.stTabs [data-baseweb="tab"] { flex:1; justify-content:center; border-radius:99px; padding:9px 16px;
        white-space:nowrap; }
.stTabs [data-baseweb="tab"] p { color:var(--muted); }
.stTabs [aria-selected="true"] { background:linear-gradient(90deg,#263552,#23402F); }
.stTabs [aria-selected="true"] p { color:var(--text); font-weight:700; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { background:transparent; }

/* widgets */
.stButton button, .stDownloadButton button, .stFormSubmitButton button, [data-testid="stFileUploader"] button {
        background:linear-gradient(90deg,#27375A,#244534); color:var(--text); border:1px solid #40516F;
        border-radius:16px; min-height:46px; transition:transform .2s, box-shadow .2s; }
.stButton button:hover, .stDownloadButton button:hover, .stFormSubmitButton button:hover {
        transform:translateY(-2px); color:var(--text) !important; border-color:var(--blue) !important;
        box-shadow:0 8px 26px rgba(138,180,248,.2) !important; }
.stButton button:focus, .stButton button:active, .stDownloadButton button:focus,
.stDownloadButton button:active, .stFormSubmitButton button:focus, .stFormSubmitButton button:active,
[data-testid="stFileUploader"] button:hover { color:var(--text) !important; border-color:var(--blue) !important; }
.stButton button:disabled { opacity:.4; }
[data-testid="stFileUploader"] section { background:var(--card); border:2px dashed #40516F; border-radius:22px; }
[data-testid="stFileUploader"] section * { color:var(--muted); }
[data-testid="stForm"] { background:var(--card); border:1px solid var(--line); border-radius:24px; }
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div,
[data-baseweb="base-input"] { background:var(--soft) !important; border-color:var(--line) !important; }
[data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within,
[data-baseweb="select"] > div:focus-within { border-color:var(--blue) !important; }
input, textarea { color:var(--text) !important; direction:rtl; caret-color:var(--blue); }
[data-testid="stNumberInput"] button { background:var(--soft); color:var(--blue); }
[data-baseweb="select"] * { color:var(--text); }
[data-baseweb="popover"] ul, [data-baseweb="popover"] li { background:var(--card); color:var(--text); }
[data-testid="stImage"] img { border-radius:16px; image-rendering:pixelated; }

/* general blocks */
.panel { background:var(--card); border:1px solid var(--line); border-radius:22px; padding:20px 24px; margin:10px 0; }
.rtl { direction:rtl; text-align:right; font-family:'Tajawal',sans-serif; }
.note { border-right:4px solid var(--blue); } .warn { border-right:4px solid var(--amber); }
.ok { border-right:4px solid var(--mint); }
.title { direction:rtl; text-align:right; font-size:1.2rem; font-weight:700; margin:22px 0 10px; }
.title::before { content:"◈ "; color:var(--blue); }
.verdict { border-radius:99px; padding:14px 26px; margin:8px 0 16px; direction:rtl; text-align:right;
        font:700 1.2rem 'Tajawal',sans-serif; border:1px solid currentColor; }
.verdict.pass { background:#1D2F24; color:var(--mint); }
.verdict.hold { background:#2F2A1B; color:var(--amber); }

/* scanner viewport */
.scope { position:relative; border-radius:26px; overflow:hidden; background:var(--card); padding:12px;
        border:1px solid var(--line); }
.screen { position:relative; overflow:hidden; border-radius:16px; }
.screen img { display:block; width:100% !important; max-width:100% !important; height:auto !important;
        object-fit:contain !important; margin:0 !important; border-radius:0; }
.laser { position:absolute; left:0; right:0; height:3px; top:0; background:var(--mint);
        box-shadow:0 0 18px 6px rgba(129,201,149,.55); animation:sweep 2.4s ease-in-out 3 both; opacity:0; }
@keyframes sweep { 0% { top:0; opacity:1; } 50% { top:98%; opacity:1; } 100% { top:0; opacity:0; } }
.corner { position:absolute; width:26px; height:26px; border:3px solid var(--blue); }
.c1 { top:5px; left:5px; border-width:3px 0 0 3px; } .c2 { top:5px; right:5px; border-width:3px 3px 0 0; }
.c3 { bottom:5px; left:5px; border-width:0 0 3px 3px; } .c4 { bottom:5px; right:5px; border-width:0 3px 3px 0; }
.readout { display:flex; justify-content:space-between; color:var(--muted); font-size:.8rem; padding:10px 4px 0; }

/* holographic identity card */
.pass-card { position:relative; overflow:hidden; border-radius:28px; padding:26px 28px; direction:rtl;
        text-align:right; font-family:'Tajawal',sans-serif; border:1px solid #455779;
        background:linear-gradient(135deg,#222B40 0%,#1E1F20 48%,#1D3328 100%); }
.pass-card::after { content:""; position:absolute; top:-60%; left:-60%; width:40%; height:220%;
        transform:rotate(25deg); background:linear-gradient(90deg,transparent,rgba(195,166,255,.16),transparent);
        animation:sheen 5s ease-in-out infinite; pointer-events:none; }
@keyframes sheen { 60%,100% { left:150%; } }
.pc-top { display:flex; justify-content:space-between; align-items:center; color:var(--muted); font-size:.82rem; }
.pc-who { display:flex; align-items:center; gap:18px; margin:20px 0; }
.avatar { width:76px; height:76px; flex:none; border-radius:24px; display:grid; place-items:center;
        font-size:2.1rem; font-weight:800; color:#17212F; background:linear-gradient(135deg,var(--blue),var(--mint)); }
.pc-name { font-size:1.75rem; font-weight:800; line-height:1.4; }
.pc-role { color:var(--blue); }
.badge { background:#1F3327; color:var(--mint); border-radius:99px; padding:4px 15px; }
.badge.amber { background:#352F1D; color:var(--amber); }
.pc-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:10px; }
.field { background:rgba(19,19,20,.5); border-radius:14px; padding:10px 14px; }
.field small { display:block; color:var(--muted); }
.medal { margin-top:14px; display:flex; gap:14px; align-items:center; border-radius:18px; padding:15px 18px;
        background:rgba(129,201,149,.12); border:1px solid rgba(129,201,149,.35); }
.medal span { font-size:2.2rem; } .medal small { color:var(--mint); display:block; }
.medal b { font-size:1.15rem; }

/* bento analytics */
.bento { display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:14px; margin:8px 0; }
.box { background:var(--card); border:1px solid var(--line); border-radius:26px; padding:20px; }
.box h4 { margin:0 0 8px; padding:0; font-size:1rem; }
.gauge { width:160px; height:160px; border-radius:50%; margin:8px auto; display:grid; place-items:center;
        background:conic-gradient(var(--tone) calc(var(--p)*1%), #2D2F33 0); }
.gauge div { width:128px; height:128px; border-radius:50%; background:var(--card); display:flex;
        flex-direction:column; align-items:center; justify-content:center; }
.gauge b { font-size:1.55rem; color:var(--tone); } .gauge span { color:var(--muted); font-size:.75rem; }
.bar { margin:12px 0; }
.bar-label { display:flex; justify-content:space-between; color:var(--muted); font-size:.86rem; }
.track { height:9px; background:#2D2F33; border-radius:99px; overflow:hidden; margin-top:5px; }
.fill { height:100%; border-radius:99px; background:linear-gradient(90deg,var(--blue),var(--lilac),var(--mint)); }
.signature { display:block; width:170px; height:170px; margin:0 auto; }

/* gallery and tables */
.gallery { display:grid; grid-template-columns:repeat(auto-fill,minmax(230px,1fr)); gap:12px; direction:rtl; }
.tile { background:var(--card); border:1px solid var(--line); border-radius:22px 6px 22px 6px; padding:16px;
        text-align:right; font-family:'Tajawal',sans-serif; transition:transform .2s,border-color .2s; }
.tile:hover { transform:translateY(-4px); border-color:var(--blue); }
.tile .num { color:var(--blue); font-size:.8rem; } .tile b { display:block; font-size:1.1rem; }
.tile small { color:var(--muted); display:block; } .tile p { color:var(--mint); font-size:.9rem; margin:8px 0 0; }
table.db { width:100%; border-collapse:collapse; direction:rtl; text-align:right; }
table.db th { color:var(--blue); background:var(--soft); }
table.db th, table.db td { padding:9px 12px; border:0; border-bottom:1px solid var(--line); }
.table-wrap { max-height:420px; overflow:auto; background:var(--card); border-radius:18px; }
@media (prefers-reduced-motion:reduce) { * { animation:none !important; } }
</style>
"""


def esc(value):
    return html.escape(str(value or "—"))


def markup(content):
    st.markdown(content, unsafe_allow_html=True)


def panel(message, kind="note"):
    markup(f'<div class="panel rtl {kind}">{message}</div>')


def metric(label, value):
    markup(f'<div class="stat" style="--tone:#8AB4F8"><small>{label}</small><b>{value}</b></div>')


def title(text):
    markup(f'<div class="title">{text}</div>')


def table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in row) + "</tr>" for row in rows)
    markup(f'<div class="table-wrap"><table class="db"><thead><tr>{head}</tr></thead>'
           f"<tbody>{body}</tbody></table></div>")


def bar(label, percent, text):
    return (f'<div class="bar"><div class="bar-label"><span>{label}</span><span>{text}</span></div>'
            f'<div class="track"><div class="fill" style="width:{percent:.2f}%"></div></div></div>')


def ribbon_html(profile_count, logs, model_ready):
    verified = sum(row["outcome"] == "مؤكد" for row in logs)
    stats = [
        ("الملفات المسجلة", profile_count, "#8AB4F8"),
        ("عمليات الفحص", len(logs), "#C3A6FF"),
        ("الفحوصات المؤكدة", verified, "#81C995"),
        ("حالة النموذج", "جاهز" if model_ready else "متوقف", "#81C995" if model_ready else "#FDD663"),
    ]
    return '<div class="ribbon">' + "".join(
        f'<div class="stat" style="--tone:{tone}"><small>{label}</small><b>{value}</b></div>'
        for label, value, tone in stats
    ) + "</div>"


def signature_svg(strip):
    """Decorative radial drawing of the strip's mean intensity per angle."""
    lines = []
    for i, column in enumerate(np.array_split(strip.astype(np.float32), 64, axis=1)):
        angle = 2 * np.pi * i / 64
        length = 42 + 42 * float(column.mean()) / 255
        cos, sin = np.cos(angle), np.sin(angle)
        color = ("#8AB4F8", "#C3A6FF", "#81C995", "#8AB4F8")[i // 16]
        lines.append(f'<line x1="{90 + 34 * cos:.1f}" y1="{90 + 34 * sin:.1f}" '
                     f'x2="{90 + length * cos:.1f}" y2="{90 + length * sin:.1f}" '
                     f'stroke="{color}" stroke-width="2.4" stroke-linecap="round"/>')
    return f'<svg class="signature" viewBox="0 0 180 180">{"".join(lines)}</svg>'


def card_html(profile):
    badge = "badge" if profile["status"] in ACTIVE_STATUSES else "badge amber"
    initial = esc((profile["full_name"] or "?")[0])
    fields = [("رقم القزحية", f'{profile["iris_id"]:02d}'), ("القسم", profile["department"])]
    cells = "".join(f'<div class="field"><small>{k}</small>{esc(v)}</div>' for k, v in fields)
    return (
        '<div class="pass-card"><div class="pc-top"><span>◉ البطاقة البيومترية</span>'
        f'<span class="{badge}">{esc(profile["status"])}</span></div>'
        f'<div class="pc-who"><div class="avatar">{initial}</div><div>'
        f'<div class="pc-name">{esc(profile["full_name"])}</div>'
        f'<div class="pc-role">{esc(profile["role"])}</div></div></div>'
        f'<div class="pc-grid">{cells}</div>'
        '<div class="medal"><span>🏆</span><div><small>أبرز إنجاز</small>'
        f'<b>{esc(profile["achievement"])}</b></div></div></div>'
    )


def report_html(profile, result):
    """Printable report, clearly marked as an academic demo."""
    return (
        '<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8">'
        "<title>Iris Demo Report</title>" + CSS +
        "<style>body{background:#131314;color:#E6E8EB;font-family:Tahoma,sans-serif;"
        "max-width:680px;margin:30px auto;padding:16px}</style></head><body>"
        "<h2>تقرير فحص تجريبي: مشروع تخرج</h2>" + card_html(profile) +
        f'<p>نسبة ثقة النموذج: {result["confidence"]:.2f}%</p>'
        f'<p>وقت الفحص: {result["scanned_at"]}</p>'
        "<p>هذا تقرير لنموذج أكاديمي، وليس وثيقة هوية أو شهادة رسمية.</p></body></html>"
    )


def evaluate(result, profile, threshold):
    """Return (passed, outcome label, message)."""
    if result["true_id"] is not None and result["true_id"] != result["predicted_id"]:
        return False, "غير مطابق", f'التنبؤ لا يطابق رقم المجلد الحقيقي ({result["true_id"]})'
    if result["confidence"] < threshold:
        return False, "ثقة منخفضة", f"لم يتم تأكيد الهوية: الثقة أقل من {threshold}%"
    if profile is None:
        return False, "بلا ملف", "لا يوجد ملف شخصي مطابق لهذا التنبؤ"
    if profile["status"] not in ACTIVE_STATUSES:
        return False, "ملف غير نشط", f'تعذر التأكيد، حالة الملف: {esc(profile["status"])}'
    return True, "مؤكد", "تم التعرف على صاحب القزحية ضمن الفئات المدربة"


def show_result(result, threshold):
    predicted = result["predicted_id"]
    profile = get_profile(predicted) if predicted else None
    passed, _, message = evaluate(result, profile, threshold)
    if result["true_id"] is not None and result["true_id"] != predicted:
        st.button("🩺 افتح مختبر التشخيص لمعرفة السبب", on_click=go_to, args=("diagnosis",),
                  use_container_width=True)
    title("لحظة التحقق: شاهد المسح حتى الكشف")
    verdict = {"passed": passed, "message": html.unescape(message)}
    if passed:  # identity details are sent to the scene only when verified
        verdict.update(name=profile["full_name"], role=profile["role"],
                       achievement=profile["achievement"])
    render_scene(cinema_html(result, verdict), 500)
    markup(f'<div class="verdict {"pass" if passed else "hold"}">'
           f'{"✅" if passed else "⚠️"} {message}</div>')

    if passed:
        markup(card_html(profile))
        st.download_button("📄 تنزيل تقرير الفحص", report_html(profile, result),
                           file_name=f"iris_report_{predicted}.html", mime="text/html",
                           use_container_width=True)
    else:
        panel("🔒 <b>بطاقة الهوية محجوبة</b><br>لأن شروط عرضها لم تتحقق.", "warn")

    tone = "#81C995" if passed else "#FDD663"
    bars = "".join(bar(f'ID {i if i is not None else "—"}', c, f"{c:.2f}%") for i, c in result["top"])
    markup(
        '<div class="bento"><div class="box"><h4>Confidence</h4>'
        f'<div class="gauge" style="--p:{result["confidence"]:.2f};--tone:{tone}"><div>'
        f'<b>{result["confidence"]:.1f}%</b><span>Predicted ID {predicted or "—"}</span></div></div></div>'
        f'<div class="box"><h4>Top 3 Candidates</h4>{bars}</div>'
        f'<div class="box"><h4>Iris Signature</h4>{signature_svg(result["strip"])}'
        '<div class="rtl" style="color:#9AA0A8;font-size:.85rem">رسم توضيحي لشدة الإضاءة، '
        "ولا يُستخدم في المطابقة.</div></div></div>"
    )

    title("مختبر المعالجة: شاهد كيف يقرأ النظام العين")
    stages = {
        "1 · الصورة الرمادية": ("original", "تُقرأ الصورة بتدرج رمادي."),
        "2 · عزل البؤبؤ": ("mask", "فلتر وسيط ثم عتبة عكسية لإظهار المناطق الغامقة."),
        "3 · تحديد الدوائر": ("overlay", "الأخضر للبؤبؤ، والأزرق لحد القزحية المُقدَّر."),
        "4 · فرد القزحية": ("normalized", "تحويل الحلقة إلى شريط 64 × 128."),
        "5 · تحسين التباين": ("strip", "بعدها تُقسم القيم على 255 وتدخل إلى الشبكة."),
    }
    choice = st.selectbox("المرحلة", list(stages), key="stage")
    key, explanation = stages[choice]
    left, right = st.columns([1.5, 1])
    with left:
        st.image(result[key], use_container_width=True)
    with right:
        panel(explanation)
    st.caption(f'Source: {result["source"]}')


def analyze(model, mapping, gray, source, threshold, true_id=None):
    if gray is None:
        panel("⚠️ تعذرت قراءة الصورة. تأكد أن الملف صورة سليمة.", "warn")
        return None
    with st.spinner("جارِ مسح القزحية..."):
        result = preprocess(gray)
        if result is None:
            panel("⚠️ تعذر تحديد البؤبؤ في هذه الصورة. جرّب صورة قزحية أوضح.", "warn")
            return None
        top = predict(model, result["tensor"], mapping)
        try:
            result["xai"] = explain(model, result)
        except Exception:  # the explanation is optional; verification still works
            result["xai"] = None
    predicted_id, confidence = top[0]
    result.update(top=top, predicted_id=predicted_id, confidence=confidence, source=source,
                  true_id=true_id, scanned_at=datetime.now().strftime("%Y-%m-%d %H:%M"))
    profile = get_profile(predicted_id) if predicted_id else None
    log_scan(source, predicted_id, confidence, evaluate(result, profile, threshold)[1])
    return result


# =====================================================================
# Living eye scenes (HTML canvas, rendered in isolated frames)
# =====================================================================
SCENE_BASE = r"""<!doctype html><html lang="ar"><head><meta charset="utf-8">
<style>
*{box-sizing:border-box} html,body{margin:0;padding:0;background:#131314;color:#E6E8EB;
font-family:'Segoe UI',Tahoma,sans-serif;overflow:hidden}
canvas{display:block;width:100%}
button{font:inherit;cursor:pointer;color:#E6E8EB;background:#26282B;border:1px solid #3A3F48;
border-radius:99px;padding:8px 15px;transition:.25s}
button:hover{border-color:#8AB4F8;transform:translateY(-2px)}
button.on{background:linear-gradient(90deg,#2A3C62,#265039);border-color:#8AB4F8;
box-shadow:0 0 18px rgba(138,180,248,.3)}
</style></head><body>
<script>
const TAU = Math.PI * 2;
let seed = 7;
const rnd = (a = 0, b = 1) => { seed = (seed * 16807) % 2147483647; return a + (b - a) * seed / 2147483647; };
const lerp = (a, b, t) => a + (b - a) * t;
const clamp = v => Math.max(0, Math.min(1, v));

/* Procedural, illustrative iris texture. Outer radius = 400 units. */
function makeIris() {
  const c = document.createElement('canvas'); c.width = c.height = 820;
  const g = c.getContext('2d'); g.translate(410, 410);
  const base = g.createRadialGradient(0, 0, 80, 0, 0, 400);
  [[0,'#3b2a12'],[.2,'#b98a3c'],[.36,'#8f9a62'],[.5,'#3f8e8c'],[.76,'#356a9c'],[.93,'#243f6b'],[1,'#0d1626']]
    .forEach(s => base.addColorStop(s[0], s[1]));
  g.fillStyle = base; g.beginPath(); g.arc(0, 0, 400, 0, TAU); g.fill();
  const pt = (r, a) => [r * Math.cos(a), r * Math.sin(a)];
  g.lineCap = 'round';
  for (let i = 0; i < 1500; i++) {                       // stromal radial fibres
    const a = rnd(0, TAU), r0 = rnd(90, 250), r1 = Math.min(394, r0 + rnd(60, 220));
    const hue = r0 < 180 ? rnd(35, 65) : rnd(165, 215);
    g.strokeStyle = `hsla(${hue},${rnd(35,75)}%,${rnd(22,80)}%,${rnd(.12,.55)})`;
    g.lineWidth = rnd(.7, 3.2); g.beginPath(); g.moveTo(...pt(r0, a));
    g.bezierCurveTo(...pt(lerp(r0,r1,.33), a + rnd(-.07,.07)), ...pt(lerp(r0,r1,.66), a + rnd(-.07,.07)),
                    ...pt(r1, a + rnd(-.04,.04)));
    g.stroke();
  }
  for (let i = 0; i < 75; i++) {                          // crypts
    const a = rnd(0, TAU), r = rnd(0,1) < .7 ? rnd(200, 255) : rnd(260, 325);
    g.save(); g.rotate(a); g.translate(r, 0); g.beginPath();
    g.ellipse(0, 0, rnd(9, 27), rnd(4, 11), 0, 0, TAU);
    g.fillStyle = 'rgba(8,18,26,.66)'; g.fill();
    g.strokeStyle = 'rgba(190,225,210,.38)'; g.lineWidth = 1.6; g.stroke(); g.restore();
  }
  for (let k = 0; k < 3; k++) {                           // collarette
    g.beginPath();
    for (let i = 0; i <= 150; i++) {
      const a = i / 150 * TAU, r = 188 + k * 5 + (i % 150 === 0 ? 0 : rnd(-13, 13));
      i ? g.lineTo(...pt(r, a)) : g.moveTo(...pt(r, a));
    }
    g.strokeStyle = `rgba(240,205,130,${.55 - k * .14})`; g.lineWidth = 5 - k; g.stroke();
  }
  [305, 336, 364].forEach(r => {                          // contraction furrows
    for (let i = 0; i < 15; i++) {
      const a = rnd(0, TAU); g.beginPath(); g.arc(0, 0, r + rnd(-5, 5), a, a + rnd(.2, .65));
      g.strokeStyle = 'rgba(5,14,28,.55)'; g.lineWidth = rnd(3, 6); g.stroke();
      g.beginPath(); g.arc(0, 0, r + 7, a, a + .3);
      g.strokeStyle = 'rgba(170,210,245,.2)'; g.lineWidth = 2; g.stroke();
    }
  });
  const limb = g.createRadialGradient(0, 0, 355, 0, 0, 402);
  limb.addColorStop(0, 'rgba(0,0,0,0)'); limb.addColorStop(1, 'rgba(3,8,16,.92)');
  g.fillStyle = limb; g.beginPath(); g.arc(0, 0, 401, 0, TAU); g.fill();
  return c;
}

/* Iris + live pupil. R = outer radius on screen, p = pupil radius / R */
function drawEye(g, tex, x, y, R, p, lookX = 0, lookY = 0) {
  const s = R / 400;
  g.drawImage(tex, x - 410 * s, y - 410 * s, 820 * s, 820 * s);
  const px = x + lookX * .025 * R, py = y + lookY * .025 * R;
  const halo = g.createRadialGradient(px, py, p * R * .8, px, py, p * R * 1.25);
  halo.addColorStop(0, 'rgba(0,0,0,.9)'); halo.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = halo; g.beginPath(); g.arc(px, py, p * R * 1.25, 0, TAU); g.fill();
  g.beginPath();                                          // pupillary ruff
  for (let i = 0; i <= 120; i++) {
    const a = i / 120 * TAU, r = p * R * (1 + (i % 2 ? .035 : -.008));
    g.lineTo(px + r * Math.cos(a), py + r * Math.sin(a));
  }
  g.fillStyle = '#050608'; g.fill(); g.strokeStyle = '#5a3a18'; g.lineWidth = Math.max(1, R * .008); g.stroke();
  g.fillStyle = 'rgba(235,244,255,.85)'; g.beginPath();
  g.ellipse(x - R * .2 - lookX * R * .05, y - R * .24 - lookY * R * .05, R * .085, R * .055, -.6, 0, TAU); g.fill();
  g.fillStyle = 'rgba(190,215,255,.5)'; g.beginPath();
  g.arc(x + R * .21, y + R * .19, R * .022, 0, TAU); g.fill();
}

function setup(canvas, height) {
  const g = canvas.getContext('2d');
  const size = () => {
    const w = canvas.clientWidth, d = Math.min(2, window.devicePixelRatio || 1);
    if (!w) return 0;
    if (canvas.width !== Math.round(w * d)) { canvas.width = Math.round(w * d); canvas.height = Math.round(height * d); }
    canvas.style.height = height + 'px';
    g.setTransform(d, 0, 0, d, 0, 0); return w;
  };
  return [g, size];
}
</script>
__BODY__
</body></html>"""

LAB_BODY = r"""
<style>
.lab{direction:rtl;border:1px solid #303845;border-radius:28px;padding:14px;background:#191A1D}
.views,.parts{display:flex;gap:8px;flex-wrap:wrap}.views{margin-bottom:10px}
.main{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(220px,1fr);gap:14px}
.stage{border-radius:22px;overflow:hidden;background:#101114}
.info{background:#1E1F20;border:1px solid #303338;border-radius:22px;padding:18px;height:500px;overflow:auto}
.info h2{margin:0;color:#81C995;font-size:24px}.info .en{color:#8AB4F8;direction:ltr;text-align:right;margin:3px 0 12px}
.info p{line-height:1.9;font-size:15px;margin:8px 0}
.deep{border-right:3px solid #8AB4F8;background:#25272C;border-radius:12px;padding:10px 12px}
.parts{margin-top:12px}.parts button{font-size:13px;padding:7px 12px}
.light{display:flex;gap:12px;align-items:center;margin-top:12px;color:#B6BDC7}
.light input{flex:1;accent-color:#8AB4F8}
.small{color:#8E959E;font-size:12px;margin-top:8px}
@media(max-width:760px){.main{grid-template-columns:1fr}.info{height:250px}}
</style>
<div class="lab">
 <div class="views"><button data-v="front" class="on">👁️ نسيج القزحية</button><button data-v="side">🧬 مقطع داخل العين</button>
 <button data-v="unwrap">🌀 فرد القزحية</button><button id="tour">▶ جولة تلقائية</button><button id="pause">⏸ إيقاف الحركة</button></div>
 <div class="main"><div class="stage"><canvas id="c"></canvas></div>
 <div class="info"><h2 id="name"></h2><div class="en" id="en"></div><p id="what"></p><p class="deep" id="deep"></p></div></div>
 <div class="parts" id="parts"></div>
 <div class="light" id="lightbox"><span>🌙 ضوء خافت</span><input id="light" type="range" min="0" max="100" value="50"><span>☀️ ضوء قوي</span></div>
 <div class="small">رسم تعليمي مبسط وليس صورة طبية ولا بمقياس حقيقي. شبكة CNN في المشروع لا تسمّي هذه الأجزاء ولا تكشفها كلاً على حدة.</div>
</div>
<script>
/* [arabic, english, what, deeper, inner radius, outer radius] */
const FRONT = [
 ['القزحية كاملة','Iris','الحلقة الملونة حول البؤبؤ، وتنظم كمية الضوء الداخلة إلى العين.','نسيجها غني بالتفاصيل ويختلف حتى بين عيني الشخص نفسه، وبين التوائم المتطابقة، لذلك تُستخدم في القياسات الحيوية.',0,1],
 ['البؤبؤ','Pupil','ليس جسماً أسود، بل فتحة في وسط القزحية يمر منها الضوء.','يضيق في الضوء القوي ويتسع في الضوء الخافت. حرّك شريط الإضاءة وراقبه. لهذا تفيد عملية فرد القزحية في تقليل أثر تغير حجمه.',0,.3],
 ['حافة البؤبؤ المسننة','Pupillary Ruff','حافة داكنة رفيعة تحيط بفتحة البؤبؤ.','هي امتداد للطبقة الصباغية الخلفية للقزحية يظهر عند الحافة.',.27,.34],
 ['العضلة العاصرة','Sphincter Pupillae','عضلة دائرية قرب حافة البؤبؤ، تقع داخل نسيج القزحية.','عند انقباضها يضيق البؤبؤ، ويتحكم بها الجهاز العصبي اللاودي. موضعها هنا تقريبي لأنها لا تُرى مباشرة بهذا الشكل.',.31,.45],
 ['الطوق القزحي','Collarette','خط متعرج بارز يفصل المنطقة البؤبؤية عن المنطقة الهدبية.','من أوضح معالم القزحية، وهو من أسمك مناطقها، ويختلف شكل تعرجه من عين لأخرى.',.43,.53],
 ['خبايا القزحية','Crypts of Fuchs','فجوات صغيرة في النسيج السطحي تظهر كبقع غائرة.','تكثر قرب الطوق القزحي، ويشكل توزيعها وأشكالها جزءاً من النسيج المميز.',.49,.66],
 ['الألياف الشعاعية','Stromal Fibres','خيوط من النسيج الضام والأوعية تمتد من المركز نحو الخارج.','تقع في سدى القزحية. أما العضلة الموسعة للبؤبؤ فهي طبقة شعاعية أعمق، يتحكم بها الجهاز العصبي الودي.',.55,.8],
 ['أخاديد الانقباض','Contraction Furrows','ثنيات على شكل أقواس في الجزء الخارجي من القزحية.','ترتبط بانطواء نسيج القزحية عند تغير حجم البؤبؤ.',.74,.93],
 ['الحوف','Limbus','منطقة الانتقال بين القرنية الشفافة وبياض العين.','تمثل تقريباً الحد الخارجي الظاهر للقزحية. في هذا المشروع يُقدَّر حد القزحية بضرب نصف قطر البؤبؤ في 2.4.',.93,1.03]];
/* [arabic, english, what, deeper, label x, label y] on a 700 x 500 drawing */
const SIDE = [
 ['القرنية','Cornea','النافذة الشفافة الأمامية للعين.','توفر الجزء الأكبر من قدرة العين على كسر الضوء.',120,250],
 ['الخلط المائي','Aqueous Humour','سائل شفاف يملأ المنطقة الأمامية من العين.','يغذي القرنية والعدسة ويساهم في ضغط العين.',167,205],
 ['القزحية','Iris','حاجز ملون أمام العدسة تتوسطه فتحة البؤبؤ.','هي الجزء الذي يعتمد عليه هذا المشروع في التعرف، وليست الشبكية.',211,170],
 ['العدسة','Lens','جسم شفاف مرن خلف القزحية.','يتغير تحدبها لتركيز النظر على القريب والبعيد.',260,250],
 ['الجسم الهدبي','Ciliary Body','نسيج متصل بجذر القزحية.','يفرز الخلط المائي، وعضلته تساعد العدسة على التكيف.',233,112],
 ['الجسم الزجاجي','Vitreous Body','مادة هلامية شفافة تملأ معظم حجم العين.','تقع بين العدسة والشبكية.',405,235],
 ['الشبكية','Retina','طبقة حساسة للضوء تبطن مؤخرة العين.','تحول الضوء إلى إشارات عصبية. بصمة الشبكية تقنية مختلفة عن بصمة القزحية.',535,170],
 ['العصب البصري','Optic Nerve','ينقل الإشارات البصرية من العين إلى الدماغ.','موضع خروجه لا يحتوي مستقبلات ضوئية، ويسمى القرص البصري.',610,300],
 ['الصلبة','Sclera','الغلاف الأبيض المتين للعين.','تحافظ على شكل العين وتحمي مكوناتها الداخلية.',405,52]];
const UNWRAP = ['فرد القزحية','Daugman Rubber Sheet','تتحول الحلقة بين حافة البؤبؤ وحد القزحية من إحداثيات قطبية إلى مستطيل.','الزاوية تصبح المحور الأفقي (128 عموداً)، والمسافة من البؤبؤ نحو الخارج تصبح المحور العمودي (64 صفاً). في غرفة الفحص تشاهد ذلك على الصورة المفحوصة.'];

const cv = document.getElementById('c'), [g, size] = setup(cv, 500), tex = makeIris();
const flat = document.createElement('canvas'); flat.width = 360; flat.height = 80;
(function () {
  const src = tex.getContext('2d').getImageData(0, 0, 820, 820).data, f = flat.getContext('2d'), out = f.createImageData(360, 80);
  for (let j = 0; j < 80; j++) for (let i = 0; i < 360; i++) {
    const a = i / 359 * TAU, r = lerp(122, 396, j / 79), s = (Math.round(410 + r * Math.sin(a)) * 820 + Math.round(410 + r * Math.cos(a))) * 4;
    out.data.set(src.subarray(s, s + 4), (j * 360 + i) * 4);
  }
  f.putImageData(out, 0, 0);
})();
let view = 'front', part = 0, pupil = .29, zoom = 1, touring = false, paused = false, clock = 0, last = 0, since = 0, unwrapStart = 0;
const $ = id => document.getElementById(id);
const list = () => view === 'front' ? FRONT : view === 'side' ? SIDE : [UNWRAP];
function show(i) {
  part = i; const d = list()[i];
  $('name').textContent = d[0]; $('en').textContent = d[1]; $('what').textContent = d[2]; $('deep').textContent = '🔎 تعمّق: ' + d[3];
  [...$('parts').children].forEach((b, k) => b.classList.toggle('on', k === i));
}
function build() {
  $('parts').innerHTML = '';
  list().forEach((d, i) => { const b = document.createElement('button'); b.textContent = d[0]; b.onclick = () => { stopTour(); show(i); }; $('parts').appendChild(b); });
  $('lightbox').style.visibility = view === 'front' ? 'visible' : 'hidden';
  unwrapStart = clock; show(0);
}
function stopTour() { touring = false; $('tour').classList.remove('on'); }
document.querySelectorAll('[data-v]').forEach(b => b.onclick = () => {
  view = b.dataset.v; stopTour(); zoom = 1;
  document.querySelectorAll('[data-v]').forEach(x => x.classList.toggle('on', x === b)); build(); });
$('tour').onclick = () => { touring = !touring; since = clock; $('tour').classList.toggle('on', touring); if (touring && paused) $('pause').click(); };
$('pause').onclick = () => { paused = !paused; $('pause').textContent = paused ? '▶ تشغيل الحركة' : '⏸ إيقاف الحركة'; };

let geo = {x: 0, y: 250, R: 200};
cv.onclick = e => {
  const b = cv.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top;
  stopTour();
  if (view === 'front') {
    const r = Math.hypot(x - geo.x, y - geo.y) / geo.R;
    if (r > 1.05) return show(0);
    show(r < pupil ? 1 : r < .34 ? 2 : r < .43 ? 3 : r < .52 ? 4 : r < .63 ? 5 : r < .76 ? 6 : r < .93 ? 7 : 8);
  } else if (view === 'side') {
    let best = 0, dist = 1e9;
    SIDE.forEach((d, i) => { const k = Math.hypot(x - (geo.x + d[4] * geo.R), y - (geo.y + d[5] * geo.R)); if (k < dist) { dist = k; best = i; } });
    show(best);
  }
};

function drawFront(w) {
  zoom = lerp(zoom, [0, 3].includes(part) || part >= 7 ? 1 : part < 3 ? 1.42 : 1.2, .06);
  const R = Math.min(210, w * .43) * zoom, x = w / 2, y = 250; geo = {x, y, R};
  const light = $('light').value / 100;
  pupil = lerp(pupil, lerp(.4, .17, light) + .008 * Math.sin(clock * 3.2), .07);
  const shown = part === 2 || part === 3 ? Math.min(pupil, .3) : pupil;
  drawEye(g, tex, x, y, R, shown, Math.sin(clock * .5) * .5, Math.cos(clock * .37) * .4);
  if (part > 0) {
    let [lo, hi] = [FRONT[part][4], FRONT[part][5]];
    if (part === 1) hi = shown;
    if (part === 2) { lo = shown - .025; hi = shown + .045; }
    g.beginPath(); g.rect(0, 0, w, 500); g.arc(x, y, hi * R, 0, TAU); g.fillStyle = 'rgba(8,9,12,.68)'; g.fill('evenodd');
    if (lo > 0) { g.beginPath(); g.arc(x, y, lo * R, 0, TAU); g.fill(); }
    g.setLineDash([9, 7]); g.lineDashOffset = -clock * 28; g.strokeStyle = '#81C995'; g.lineWidth = 2.5;
    [lo, hi].forEach(r => { if (r > 0) { g.beginPath(); g.arc(x, y, r * R, 0, TAU); g.stroke(); } }); g.setLineDash([]);
    for (let i = 0; i < 18; i++) { const a = clock * .55 + i / 18 * TAU, r = (lo + hi) / 2 * R;
      g.fillStyle = '#8AB4F8'; g.beginPath(); g.arc(x + r * Math.cos(a), y + r * Math.sin(a), 2.2, 0, TAU); g.fill(); }
  }
}

function drawSide(w) {
  const k = Math.min(1, w / 700), ox = (w - 700 * k) / 2, oy = 250 - 250 * k; geo = {x: ox, y: oy, R: k};
  g.save(); g.translate(ox, oy); g.scale(k, k);
  const on = i => part === i, hot = '#81C995';
  const path = (fn, fill, stroke, width = 3) => { g.beginPath(); fn(); if (fill) { g.fillStyle = fill; g.fill(); } if (stroke) { g.strokeStyle = stroke; g.lineWidth = width; g.stroke(); } };
  path(() => g.arc(400, 250, 200, 0, TAU), on(5) ? 'rgba(129,201,149,.22)' : 'rgba(80,125,165,.13)', null);
  path(() => g.arc(400, 250, 200, -2.53, 2.53), null, on(8) ? hot : '#AEB9C9', on(8) ? 13 : 9);   // sclera opens at the cornea
  path(() => g.arc(400, 250, 187, -2.2, 2.2), null, on(6) ? hot : '#C3A6FF', on(6) ? 12 : 6);
  path(() => { g.moveTo(582, 285); g.bezierCurveTo(625, 292, 640, 320, 690, 332); }, null, on(7) ? hot : '#D8BE79', on(7) ? 30 : 22);
  path(() => { g.moveTo(236, 135); g.bezierCurveTo(70, 150, 70, 350, 236, 365); g.quadraticCurveTo(195, 250, 236, 135); },
       on(1) ? 'rgba(129,201,149,.45)' : 'rgba(110,190,220,.2)', null);
  path(() => { g.moveTo(236, 135); g.bezierCurveTo(70, 150, 70, 350, 236, 365); }, null, on(0) ? hot : '#8AB4F8', on(0) ? 12 : 6);
  path(() => g.ellipse(265, 250, 36, 76, 0, 0, TAU), on(3) ? 'rgba(129,201,149,.65)' : 'rgba(210,235,255,.34)', '#C8DCF5', 2);
  [-1, 1].forEach(s => {
    path(() => { g.moveTo(222, 250 + s * 125); g.lineTo(255, 250 + s * 150); g.lineTo(245, 250 + s * 108); g.closePath(); }, on(4) ? hot : '#A9806A', null);
    path(() => { g.moveTo(228, 250 + s * 116); g.quadraticCurveTo(205, 250 + s * 80, 220, 250 + s * 30); }, null, on(2) ? hot : '#4FA3B5', on(2) ? 20 : 13);
    path(() => { g.moveTo(246, 250 + s * 120); g.lineTo(263, 250 + s * 74); }, null, '#8F8A80', 1.5);
  });
  [-24, 0, 24].forEach((dy, n) => {                       // light rays focusing on the retina
    const pts = [[20, 250 + dy], [122, 250 + dy], [265, 250 + dy * .7], [585, 250]];
    path(() => pts.forEach((p, i) => i ? g.lineTo(...p) : g.moveTo(...p)), null, 'rgba(253,214,99,.38)', 1.5);
    for (let q = 0; q < 4; q++) {
      let f = ((clock * .28 + q / 4 + n * .06) % 1) * 3, i = Math.floor(f); f -= i;
      path(() => g.arc(lerp(pts[i][0], pts[i + 1][0], f), lerp(pts[i][1], pts[i + 1][1], f), 3.5, 0, TAU), '#FDD663', null);
    }
  });
  const m = SIDE[part], pr = 9 + 4 * Math.sin(clock * 4);
  path(() => g.arc(m[4], m[5], pr, 0, TAU), null, '#fff', 2);
  g.restore();
}

function drawUnwrap(w) {
  const phase = ((clock - unwrapStart) % 10) / 10, f = clamp(phase / .75);
  const x = w / 2, y = 158, R = Math.min(140, w * .3);
  drawEye(g, tex, x, y, R, .3);
  g.fillStyle = 'rgba(129,201,149,.18)'; g.beginPath(); g.moveTo(x, y); g.arc(x, y, R, 0, f * TAU); g.fill();
  const a = f * TAU; g.strokeStyle = '#81C995'; g.lineWidth = 2.5; g.beginPath();
  g.moveTo(x + .3 * R * Math.cos(a), y + .3 * R * Math.sin(a)); g.lineTo(x + R * Math.cos(a), y + R * Math.sin(a)); g.stroke();
  const sw = w - 50, sy = 350;
  g.strokeStyle = '#3A4658'; g.strokeRect(25, sy, sw, 105);
  if (f > 0) g.drawImage(flat, 0, 0, Math.max(1, 360 * f), 80, 25, sy, sw * f, 105);
  g.fillStyle = '#81C995'; g.fillRect(25 + sw * f, sy - 7, 2, 119);
  g.fillStyle = '#B6BDC7'; g.font = '13px sans-serif'; g.textAlign = 'center'; g.direction = 'ltr';
  g.fillText(`θ = ${Math.round(f * 360)}°`, w / 2, sy - 18);
  g.fillText('0°   ←   angle   →   360°        (top: pupil edge  ·  bottom: iris edge)', w / 2, sy + 132);
}

function frame(ms) {
  requestAnimationFrame(frame);
  const w = size(); const dt = Math.min(.05, (ms - last) / 1000 || 0); last = ms;
  if (!w) return;
  if (!paused) clock += dt;
  if (touring && clock - since > 4.5) { since = clock; show((part + 1) % list().length); }
  g.fillStyle = '#101114'; g.fillRect(0, 0, w, 500);
  g.strokeStyle = 'rgba(138,180,248,.07)'; g.lineWidth = 1;
  for (let r = 50; r < w; r += 50) { g.beginPath(); g.arc(w / 2, 250, r, 0, TAU); g.stroke(); }
  view === 'front' ? drawFront(w) : view === 'side' ? drawSide(w) : drawUnwrap(w);
}
build(); requestAnimationFrame(frame);
</script>"""

CINEMA_BODY = r"""
<style>
.box{border:1px solid #303845;border-radius:26px;overflow:hidden;background:#101114}
.hud{display:flex;justify-content:space-between;align-items:center;padding:9px 16px;gap:10px}
#msg{direction:rtl;color:#81C995;font-size:15px}
</style>
<div class="box"><canvas id="c"></canvas><div class="hud"><span><button id="again">↻ إعادة المسح</button> <button id="sound">🔇 الصوت مغلق</button></span><span id="msg"></span></div></div>
<script>
const D = __DATA__;
const cv = document.getElementById('c'), [g, size] = setup(cv, 440), eye = new Image(), strip = new Image();
eye.src = D.eye; strip.src = D.strip;
let start = null;
let audio = null, muted = true, step = -1;
document.getElementById('again').onclick = () => { start = null; step = -1; };
document.getElementById('sound').onclick = e => {      // browsers allow sound only after a click
  muted = !muted; if (!muted) { audio = audio || new AudioContext(); audio.resume(); start = null; step = -1; }
  e.target.textContent = muted ? '🔇 الصوت مغلق' : '🔊 الصوت يعمل';
};
function tone(freq, delay, length, type = 'sine') {
  if (muted || !audio) return;
  const o = audio.createOscillator(), v = audio.createGain(), at = audio.currentTime + delay;
  o.type = type; o.frequency.value = freq; v.gain.setValueAtTime(.0001, at); v.gain.exponentialRampToValueAtTime(.07, at + .02);
  v.gain.exponentialRampToValueAtTime(.0001, at + length); o.connect(v); v.connect(audio.destination); o.start(at); o.stop(at + length + .02);
}
function fit(text, x, y, max, font) {           // wraps text to at most three lines
  g.font = font; const words = String(text || '—').split(' '), lines = [''];
  words.forEach(word => { const next = (lines[lines.length - 1] + ' ' + word).trim();
    if (g.measureText(next).width > max && lines[lines.length - 1]) lines.push(word); else lines[lines.length - 1] = next; });
  lines.slice(0, 3).forEach((line, i) => g.fillText(i === 2 && lines.length > 3 ? line + '…' : line, x, y + i * 25, max));
}
function reveal(w, u) {
  const R = D.result, color = R.passed ? '#81C995' : '#FDD663', cx = w / 2, e = ease(clamp(u / .9));
  g.fillStyle = `rgba(14,15,18,${clamp(u / .5)})`; g.fillRect(0, 0, w, 440);
  for (let i = 0; i < 70; i++) { const a = i * 2.399, r = e * (120 + (i % 9) * 34) + Math.max(0, u - .9) * 8;
    g.globalAlpha = clamp(1.8 - u / 1.6) ; g.fillStyle = i % 3 ? color : '#8AB4F8'; g.fillRect(cx + Math.cos(a) * r, 190 + Math.sin(a) * r * .65, 3, 3); }
  g.globalAlpha = 1; g.strokeStyle = color; g.shadowColor = color; g.shadowBlur = 20; g.lineWidth = 4;
  g.beginPath(); g.arc(cx, 92, 52 * e, -TAU / 4, -TAU / 4 + TAU * clamp(u / 1.1)); g.stroke(); g.shadowBlur = 0;
  g.save(); g.translate(cx, 92); g.rotate(u * .5); g.setLineDash([6, 10]); g.lineWidth = 1.5; g.beginPath(); g.arc(0, 0, 68 * e, 0, TAU); g.stroke(); g.restore();
  g.textAlign = 'center'; g.direction = 'rtl'; g.fillStyle = color; g.font = '44px sans-serif';
  g.fillText(R.passed ? '✓' : '🔒', cx, 108);
  g.globalAlpha = clamp((u - .8) / .6); const rise = (1 - g.globalAlpha) * 25, max = Math.min(w - 50, 620);
  if (R.passed) {
    g.fillStyle = '#fff'; fit(R.name, cx, 205 + rise, max, 'bold 30px Tahoma');
    g.fillStyle = '#8AB4F8'; fit(R.role, cx, 280 + rise, max, '16px Tahoma');
    g.fillStyle = '#81C995'; fit('🏆 ' + R.achievement, cx, 340 + rise, max, 'bold 18px Tahoma');
  } else {
    g.fillStyle = '#FDD663'; fit('بطاقة الهوية محجوبة', cx, 215 + rise, max, 'bold 28px Tahoma');
    g.fillStyle = '#E6E8EB'; fit(R.message, cx, 285 + rise, max, '17px Tahoma');
  }
  g.globalAlpha = 1;
}
const ease = v => v * v * (3 - 2 * v);
function frame(ms) {
  requestAnimationFrame(frame);
  const w = size(); if (!w || !eye.complete || !strip.complete) return;
  if (start === null) start = ms;
  const t = (ms - start) / 1000;
  g.fillStyle = '#101114'; g.fillRect(0, 0, w, 440);
  const base = Math.min((w - 30) / D.w, 270 / D.h);
  const z = ease(clamp((t - 3) / 1.3));
  const k = lerp(base, Math.max(base, 125 / D.ri), z);
  const fx = lerp(D.w / 2, D.cx, z), fy = lerp(D.h / 2, D.cy, z);
  const ox = w / 2 - fx * k, oy = 145 - fy * k, x = ox + D.cx * k, y = oy + D.cy * k;
  g.save(); g.beginPath(); g.rect(0, 0, w, 290); g.clip();
  g.globalAlpha = clamp(t / .6); g.imageSmoothingEnabled = true; g.drawImage(eye, ox, oy, D.w * k, D.h * k); g.globalAlpha = 1;
  if (t < 1.4) { const sy = (t / 1.4) * 290, gr = g.createLinearGradient(0, sy - 60, 0, sy);
    gr.addColorStop(0, 'rgba(129,201,149,0)'); gr.addColorStop(1, 'rgba(129,201,149,.5)');
    g.fillStyle = gr; g.fillRect(0, sy - 60, w, 60); }
  const ring = (r, f, color) => { if (f <= 0) return; g.strokeStyle = color; g.lineWidth = 2.5; g.shadowColor = color; g.shadowBlur = 12;
    g.beginPath(); g.arc(x, y, r * k, 0, TAU * f); g.stroke(); g.shadowBlur = 0; };
  ring(D.rp, clamp((t - 1.3) / .8), '#81C995'); ring(D.ri, clamp((t - 2.1) / .9), '#8AB4F8');
  const f = clamp((t - 4.4) / 4.5), a = f * TAU;
  if (t > 4.4) {
    g.fillStyle = 'rgba(129,201,149,.2)'; g.beginPath(); g.arc(x, y, D.ri * k, 0, a); g.arc(x, y, D.rp * k, a, 0, true); g.fill();
    if (f < 1) { g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.beginPath();
      g.moveTo(x + D.rp * k * Math.cos(a), y + D.rp * k * Math.sin(a)); g.lineTo(x + D.ri * k * Math.cos(a), y + D.ri * k * Math.sin(a)); g.stroke(); }
  }
  g.restore();
  const sw = Math.min(w - 40, 760), sx = (w - sw) / 2, sy = 310, sh = 112;
  g.strokeStyle = '#303845'; g.strokeRect(sx, sy, sw, sh);
  if (f > 0) { g.imageSmoothingEnabled = false; g.drawImage(strip, 0, 0, Math.max(1, strip.width * f), strip.height, sx, sy, sw * f, sh);
    if (f < 1) { g.fillStyle = '#81C995'; g.fillRect(sx + sw * f, sy - 5, 2, sh + 10); } }
  const text = t < 1.3 ? 'قراءة صورة العين...' : t < 2.1 ? 'تحديد حافة البؤبؤ' : t < 3 ? 'رسم حد القزحية المقدَّر' :
    t < 4.4 ? 'تكبير منطقة القزحية' : f < 1 ? `فرد القزحية: ${Math.round(f * 360)}°` : 'اكتمل العرض: هذا شريط القزحية الداخل إلى الشبكة بعد القسمة على 255';
  const el = document.getElementById('msg'); if (el.textContent !== text) el.textContent = text;
  const now = t < 1.3 ? 0 : t < 2.1 ? 1 : t < 3 ? 2 : t < 4.4 ? 3 : t < 10.2 ? 4 : 5;
  if (now !== step) { step = now;
    if (now < 4) tone(330 + now * 110, 0, .22);
    else if (now === 4) for (let i = 0; i < 18; i++) tone(500 + i * 28, i * .25, .08, 'triangle');
    else (D.result.passed ? [523, 659, 784, 1047] : [330, 262]).forEach((n, i) => tone(n, i * .14, .5)); }
  if (t > 10.2) reveal(w, t - 10.2);
}
requestAnimationFrame(frame);
</script>"""


def scene_html(body):
    return SCENE_BASE.replace("__BODY__", body)


def png_uri(image):
    ok, buffer = cv2.imencode(".png", image)
    return "data:image/png;base64," + base64.b64encode(buffer.tobytes()).decode() if ok else ""


def cinema_html(result, verdict):
    height, width = result["original"].shape
    data = {
        "eye": png_uri(result["original"]), "strip": png_uri(result["strip"]),
        "w": width, "h": height, "cx": result["cx"], "cy": result["cy"],
        "rp": result["r_pupil"], "ri": result["r_iris"], "result": verdict,
    }
    return scene_html(CINEMA_BODY.replace("__DATA__", js_data(data)))


def render_scene(content, height):
    if hasattr(st, "iframe"):  # newer Streamlit versions
        st.iframe(content, height=height)
    else:
        components.html(content, height=height)


# =====================================================================
# Model explainability: real values taken from the loaded CNN
# =====================================================================
def occlusion_map(run_logits, tensor, class_index, patch=16, stride=8):
    """
    Hide one patch of the strip at a time and measure how much the score
    (logit) of the predicted class drops. Larger drop = more influence.
    """
    base = float(run_logits(tensor)[0, class_index])
    boxes = [(y, x) for y in range(0, RAD_RES - patch + 1, stride)
             for x in range(0, ANG_RES - patch + 1, stride)]
    batch = np.repeat(tensor, len(boxes), axis=0)
    for i, (y, x) in enumerate(boxes):
        batch[i, 0, y:y + patch, x:x + patch] = tensor.mean()
    scores = run_logits(batch)[:, class_index]
    total = np.zeros((RAD_RES, ANG_RES), np.float32)
    count = np.zeros_like(total)
    for (y, x), score in zip(boxes, scores):
        total[y:y + patch, x:x + patch] += max(0.0, base - float(score))
        count[y:y + patch, x:x + patch] += 1
    heat = total / np.maximum(count, 1)
    return heat / heat.max() if heat.max() > 0 else heat


def heat_colors(heat):
    """Blue -> mint -> amber colour scale, returned as RGB uint8."""
    stops = np.array([[35, 45, 75], [138, 180, 248], [129, 201, 149], [253, 214, 99]], np.float32)
    return np.stack([np.interp(heat, [0, .33, .66, 1], stops[:, c]) for c in range(3)], axis=-1).astype(np.uint8)


def project_on_eye(gray, heat, cx, cy, r_pupil, r_iris):
    """Wrap the strip heat map back onto the iris ring (inverse rubber sheet)."""
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)
    yy, xx = np.indices(gray.shape)
    radius = np.hypot(xx - cx, yy - cy)
    angle = np.mod(np.arctan2(yy - cy, xx - cx), 2 * np.pi)
    ring = (radius >= r_pupil) & (radius <= r_iris)
    rows = np.rint((radius[ring] - r_pupil) / max(1, r_iris - r_pupil) * (RAD_RES - 1)).astype(int)
    cols = np.rint(angle[ring] / (2 * np.pi) * (ANG_RES - 1)).astype(int)
    values = heat[rows, cols]
    alpha = (0.15 + 0.65 * values)[:, None]
    base[ring] = base[ring] * (1 - alpha) + heat_colors(values) * alpha
    return base.astype(np.uint8)


def strongest_maps(activations, count=8):
    """activations: (channels, h, w). Returns the most active maps as RGB tiles."""
    order = np.argsort(np.abs(activations).mean(axis=(1, 2)))[::-1][:count]
    tiles = []
    for channel in order:
        feature = activations[channel]
        span = float(feature.max() - feature.min())
        scaled = (feature - feature.min()) / span if span > 0 else np.zeros_like(feature)
        tiles.append((int(channel), heat_colors(scaled)))
    return tiles


def explain(model, result):
    tensor = result["tensor"]
    with torch.no_grad():
        x = torch.from_numpy(tensor)
        first = model.features[:4](x)
        second = model.features[4:](first)
        hidden = model.classifier[:3](second)[0].numpy()
        logits = model(x)[0]
        class_index = int(logits.argmax())

    def run_logits(batch):
        with torch.no_grad():
            return model(torch.from_numpy(batch)).numpy()

    heat = occlusion_map(run_logits, tensor, class_index)
    return {
        "heat": heat_colors(heat),
        "has_heat": bool(heat.max() > 0),
        "on_eye": project_on_eye(result["original"], heat, result["cx"], result["cy"],
                                 result["r_pupil"], result["r_iris"]),
        "layer1": strongest_maps(first[0].numpy()),
        "layer2": strongest_maps(second[0].numpy()),
        "hidden": hidden.tolist(),
    }


# =====================================================================
# Deep scenes: network flow, 3D iris terrain, iris layers, eye dive
# =====================================================================
BRAIN_BODY = r"""
<div style="border:1px solid #303845;border-radius:26px;overflow:hidden"><canvas id="c"></canvas></div>
<script>
const D = __DATA__;
const cv = document.getElementById('c'), [g, size] = setup(cv, 460);
const load = u => { const i = new Image(); i.src = u; return i; };
const input = load(D.strip), one = D.l1.map(load), two = D.l2.map(load);
const peak = Math.max(...D.hidden, 1e-6);
function frame(ms) {
  requestAnimationFrame(frame);
  const w = size(); if (!w) return;
  const t = ms / 1000, X = [.09, .3, .52, .72, .91].map(v => v * w), tw = Math.min(120, w * .15);
  g.fillStyle = '#101114'; g.fillRect(0, 0, w, 460);
  const col1 = i => [X[1], 52 + i * 49], col2 = i => [X[2], 52 + i * 49];
  const neuron = i => [X[3] + ((i % 8) - 3.5) * Math.min(12, w * .012), 62 + Math.floor(i / 8) * 23];
  const out = i => [X[4], 130 + i * 100];
  const link = (a, b, color, phase, power) => {
    g.strokeStyle = 'rgba(138,180,248,.12)'; g.lineWidth = 1; g.beginPath(); g.moveTo(...a);
    g.lineTo(...b); g.stroke();
    const f = (t * .45 + phase) % 1; g.globalAlpha = power; g.fillStyle = color; g.beginPath();
    g.arc(lerp(a[0], b[0], f), lerp(a[1], b[1], f), 2.3, 0, TAU); g.fill(); g.globalAlpha = 1; };
  for (let i = 0; i < 8; i++) {
    link([X[0] + tw / 2, 225], [col1(i)[0] - tw / 2, col1(i)[1]], '#8AB4F8', i / 8, .9);
    link([col1(i)[0] + tw / 2, col1(i)[1]], [col2((i * 3) % 8)[0] - tw / 2, col2((i * 3) % 8)[1]], '#C3A6FF', i / 11, .9);
    link([col2(i)[0] + tw / 2, col2(i)[1]], neuron(i * 16), '#81C995', i / 7, .9);
  }
  D.top.forEach((c, k) => { for (let i = 0; i < 12; i++) link(neuron((i * 11 + k * 5) % 128), [out(k)[0] - 34, out(k)[1]], '#FDD663', (i + k) / 12, Math.max(.12, c[1] / 100)); });
  g.imageSmoothingEnabled = false;
  if (input.complete) g.drawImage(input, X[0] - tw / 2, 225 - tw / 4, tw, tw / 2);
  [[one, col1], [two, col2]].forEach(([imgs, pos], layer) => imgs.forEach((im, i) => {
    if (!im.complete) return; const [x, y] = pos(i), pop = 1 + .07 * Math.max(0, Math.sin(t * 2.2 - i * .5 - layer * 2));
    g.drawImage(im, x - tw * pop / 2, y - 20 * pop, tw * pop, 40 * pop); }));
  D.hidden.forEach((v, i) => { const [x, y] = neuron(i), a = clamp(v / peak);
    g.fillStyle = `rgba(129,201,149,${.12 + .88 * a})`; g.beginPath(); g.arc(x, y, 2.5 + 3.5 * a * (1 + .15 * Math.sin(t * 4 + i)), 0, TAU); g.fill(); });
  g.textAlign = 'center'; g.direction = 'ltr';
  D.top.forEach((c, k) => { const [x, y] = out(k); g.beginPath(); g.arc(x, y, 32, 0, TAU); g.fillStyle = '#1E1F20'; g.fill();
    g.lineWidth = 5; g.strokeStyle = '#303338'; g.stroke(); g.beginPath(); g.arc(x, y, 32, -TAU / 4, -TAU / 4 + TAU * c[1] / 100);
    g.strokeStyle = k ? '#8AB4F8' : '#81C995'; g.stroke(); g.fillStyle = '#E6E8EB'; g.font = 'bold 13px sans-serif'; g.fillText('ID ' + c[0], x, y - 1);
    g.font = '11px sans-serif'; g.fillText(c[1].toFixed(1) + '%', x, y + 15); });
  g.fillStyle = '#B6BDC7'; g.font = (w < 600 ? 9 : 12) + 'px sans-serif';
  ['INPUT 64×128', 'LAYER 1 (8/32)', 'LAYER 2 (8/64)', '128 NEURONS', 'TOP 3'].forEach((s, i) => g.fillText(s, X[i], 20));
  g.fillStyle = '#777F89'; g.font = '11px sans-serif';
  g.fillText('Maps and neuron values are real. Moving dots and links are illustrative, not actual weights.', w / 2, 448);
}
requestAnimationFrame(frame);
</script>"""

TERRAIN_BODY = r"""
<div style="border:1px solid #303845;border-radius:26px;overflow:hidden"><canvas id="c" style="cursor:grab;touch-action:none"></canvas></div>
<script>
const D = __DATA__;                       // D.v: 24 rows x 72 columns of the real strip (0..255)
const cv = document.getElementById('c'), [g, size] = setup(cv, 480);
let spin = 0, tilt = .95, drag = null, last = 0;
cv.onpointerdown = e => { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); };
cv.onpointerup = cv.onpointercancel = () => drag = null;
cv.onpointermove = e => { if (!drag) return; spin += (e.clientX - drag[0]) * .01; tilt = Math.max(.2, Math.min(1.4, tilt + (e.clientY - drag[1]) * .006)); drag = [e.clientX, e.clientY]; };
const rows = D.v.length, cols = D.v[0].length;
function frame(ms) {
  requestAnimationFrame(frame);
  const w = size(); const dt = Math.min(.05, (ms - last) / 1000 || 0); last = ms; if (!w) return;
  if (!drag) spin += dt * .22;
  g.fillStyle = '#101114'; g.fillRect(0, 0, w, 480);
  const R = Math.min(w * .4, 230), rise = clamp(ms / 2500);
  const point = (j, i) => {
    const a = i / cols * TAU + spin, r = lerp(.38, 1, j / (rows - 1)) * R, h = D.v[j][i % cols] / 255 * R * .24 * rise;
    const x = r * Math.cos(a), y = r * Math.sin(a), yy = y * Math.cos(tilt) - h * Math.sin(tilt), z = y * Math.sin(tilt) + h * Math.cos(tilt);
    const k = 800 / (800 - z); return [w / 2 + x * k, 255 + yy * k, z];
  };
  const P = []; for (let j = 0; j < rows; j++) { P.push([]); for (let i = 0; i <= cols; i++) P[j].push(point(j, i)); }
  const quads = [];
  for (let j = 0; j < rows - 1; j++) for (let i = 0; i < cols; i++) {
    const q = [P[j][i], P[j][i + 1], P[j + 1][i + 1], P[j + 1][i]];
    quads.push([q, D.v[j][i] / 255, (q[0][2] + q[2][2]) / 2]);
  }
  quads.sort((a, b) => a[2] - b[2]);
  quads.forEach(([q, v]) => { g.beginPath(); q.forEach((p, n) => n ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])); g.closePath();
    g.fillStyle = `hsl(${225 - 150 * v},${48 + 20 * v}%,${14 + 55 * v}%)`; g.fill(); g.strokeStyle = g.fillStyle; g.stroke(); });
  g.fillStyle = '#B6BDC7'; g.textAlign = 'center'; g.font = '13px Tahoma'; g.direction = 'rtl';
  g.fillText('اسحب للتدوير. الارتفاع يمثل شدة البكسل بعد تحسين التباين، وليس عمقاً تشريحياً حقيقياً.', w / 2, 462);
}
requestAnimationFrame(frame);
</script>"""

DEPTH_BODY = r"""
<style>
.lab{direction:rtl;border:1px solid #303845;border-radius:28px;padding:14px;background:#191A1D}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
.main{display:grid;grid-template-columns:minmax(0,1.8fr) minmax(210px,1fr);gap:14px}
.info{background:#1E1F20;border:1px solid #303338;border-radius:22px;padding:18px;height:520px;overflow:auto}
.info h2{margin:0;color:#81C995;font-size:22px}.info .en{color:#8AB4F8;direction:ltr;text-align:right;margin:4px 0}
.info p{line-height:1.9;font-size:15px}
#sepbox{display:flex;gap:10px;flex:1;min-width:220px;color:#B6BDC7;align-items:center}#sep{flex:1;accent-color:#8AB4F8}
canvas{border-radius:22px;touch-action:none}
@media(max-width:760px){.main{grid-template-columns:1fr}.info{height:220px}}
</style>
<div class="lab">
 <div class="row"><button id="m0" class="on">🧅 تفكيك طبقات القزحية</button><button id="m1">🚀 رحلة الغوص داخل العين</button>
   <label id="sepbox">دمج<input id="sep" type="range" min="0" max="100" value="75">تفكيك</label></div>
 <div class="main"><div><canvas id="c"></canvas></div><div class="info"><h2 id="name"></h2><div class="en" id="en"></div><p id="text"></p></div></div>
 <div class="row" id="parts" style="margin:12px 0 0"></div>
 <div style="color:#8E959E;font-size:12px">رسم تعليمي مبسط: المسافات والسماكات والألوان ليست حقيقية، وفُصلت العضلة العاصرة للتوضيح رغم أنها مطمورة داخل السدى.</div>
</div>
<script>
const LAYERS = [
 ['الطبقة الحدودية الأمامية','Anterior Border Layer','السطح الأمامي للقزحية، ويتكون من خلايا ليفية وخلايا صبغية. كمية الصبغة فيه من العوامل المهمة في لون العين. تظهر على السطح معالم مثل الخبايا والأخاديد.'],
 ['السدى','Stroma','نسيج ضام رخو يشكل معظم سماكة القزحية، وفيه ألياف كولاجين وأوعية دموية ممتدة شعاعياً وأعصاب وخلايا صبغية.'],
 ['العضلة العاصرة','Sphincter Pupillae','حلقة عضلية حول البؤبؤ داخل الجزء العميق من السدى. تنقبض بتأثير الأعصاب اللاودية فيضيق البؤبؤ.'],
 ['العضلة الموسعة','Dilator Pupillae','طبقة رقيقة من امتدادات عضلية شعاعية تابعة للظهارة الصبغية الأمامية. تنقبض بتأثير الأعصاب الودية فيتسع البؤبؤ.'],
 ['الظهارة الصبغية الخلفية','Posterior Pigment Epithelium','طبقة خلفية غنية جداً بالصبغة، تقلل مرور الضوء عبر نسيج القزحية فيدخل أساساً من البؤبؤ. تظهر حافتها عند فتحة البؤبؤ.']];
const DIVE = [
 ['القرنية','Cornea','نبدأ الرحلة من النافذة الشفافة للعين، حيث يحدث الجزء الأكبر من انكسار الضوء.','#8AB4F8'],
 ['الغرفة الأمامية','Anterior Chamber','نعبر الخلط المائي الشفاف الواقع بين القرنية والقزحية.','#6FC3D6'],
 ['القزحية','Iris','هنا النسيج الذي يعتمد عليه المشروع. نمر من فتحة البؤبؤ في وسطه.','#81C995'],
 ['العدسة','Lens','خلف القزحية عدسة شفافة تغير تحدبها لضبط التركيز.','#C2D7FB'],
 ['الجسم الزجاجي','Vitreous Body','مادة هلامية شفافة تملأ معظم حجم العين.','#C3A6FF'],
 ['الشبكية','Retina','نهاية الرحلة: خلايا تحول الضوء إلى إشارات تنتقل عبر العصب البصري.','#FDD663']];
const cv = document.getElementById('c'), [g, size] = setup(cv, 520), tex = makeIris();
const $ = id => document.getElementById(id);
let mode = 0, pick = 0, yaw = .5, drag = null, diveAt = 0, goal = null, last = 0;
const specks = Array.from({length: 260}, () => [rnd(0, TAU), rnd(.25, 1.5), rnd(0, 6)]);

function layerArt(kind) {
  const c = document.createElement('canvas'); c.width = c.height = 820;
  const q = c.getContext('2d');
  const donut = (fill, inner, outer) => { q.beginPath(); q.arc(410, 410, outer, 0, TAU); q.arc(410, 410, inner, 0, TAU, true); q.fillStyle = fill; q.fill('evenodd'); };
  const circle = (r, color, width) => { q.beginPath(); q.arc(410, 410, r, 0, TAU); q.strokeStyle = color; q.lineWidth = width; q.stroke(); };
  const rays = (count, from, to, color, width, wiggle) => { for (let i = 0; i < count; i++) { const a = i / count * TAU; q.beginPath();
    for (let s = 0; s <= 12; s++) { const r = lerp(from, to, s / 12), b = a + Math.sin(s * 1.4 + i) * wiggle; q.lineTo(410 + r * Math.cos(b), 410 + r * Math.sin(b)); }
    q.strokeStyle = color; q.lineWidth = width; q.stroke(); } };
  if (kind === 0) { q.drawImage(tex, 0, 0); }
  if (kind === 1) { donut('rgba(55,110,135,.55)', 120, 398); rays(150, 125, 392, 'rgba(170,215,230,.65)', 2, .018); rays(28, 130, 390, 'rgba(195,166,255,.9)', 5, .05); }
  if (kind === 2) { donut('rgba(130,70,55,.35)', 118, 195); for (let r = 125; r < 192; r += 8) circle(r, 'rgba(240,160,125,.95)', 4); circle(398, 'rgba(240,160,125,.3)', 3); }
  if (kind === 3) { donut('rgba(95,75,150,.45)', 125, 398); rays(180, 175, 394, 'rgba(195,166,255,.82)', 3, .004); }
  if (kind === 4) { donut('#2a1a14', 118, 398); for (let i = 0; i < 2200; i++) { const a = rnd(0, TAU), r = rnd(126, 392); q.fillStyle = `rgba(${rnd(65,125)},${rnd(38,70)},25,.9)`;
      q.beginPath(); q.arc(410 + r * Math.cos(a), 410 + r * Math.sin(a), rnd(2, 6), 0, TAU); q.fill(); } }
  q.globalCompositeOperation = 'destination-out'; q.beginPath(); q.arc(410, 410, 116, 0, TAU); q.fill();
  return c;
}
const art = [0, 1, 2, 3, 4].map(layerArt);
const list = () => mode ? DIVE : LAYERS;
function show(i) { pick = i; const d = list()[i]; $('name').textContent = d[0]; $('en').textContent = d[1]; $('text').textContent = d[2];
  [...$('parts').children].forEach((b, k) => b.classList.toggle('on', k === i)); }
function build() { $('parts').innerHTML = ''; list().forEach((d, i) => { const b = document.createElement('button'); b.textContent = (i + 1) + ' · ' + d[0];
  b.onclick = () => { if (mode) goal = i; show(i); }; $('parts').appendChild(b); }); show(0); $('sepbox').style.visibility = mode ? 'hidden' : 'visible'; }
[0, 1].forEach(m => $('m' + m).onclick = () => { mode = m; diveAt = 0; goal = null; $('m0').classList.toggle('on', !m); $('m1').classList.toggle('on', !!m); build(); });
cv.onpointerdown = e => { drag = e.clientX; cv.setPointerCapture(e.pointerId); };
cv.onpointerup = cv.onpointercancel = () => drag = null;
cv.onpointermove = e => { if (drag !== null && !mode) { yaw = Math.max(-1.1, Math.min(1.1, yaw + (e.clientX - drag) * .008)); drag = e.clientX; } };

function drawLayers(w, t) {
  const sep = $('sep').value / 100, turn = yaw + (drag === null ? Math.sin(t * .5) * .12 : 0);
  const squeeze = Math.max(.34, Math.cos(turn) * .72), gap = Math.sin(turn) * Math.min(125, w * .15) * sep;
  const R = Math.min(190, w * .27);
  for (let i = 4; i >= 0; i--) {
    const x = w / 2 - (i - 2) * gap, y = 260 + (i - 2) * 22 * sep + Math.sin(t * 1.3 + i) * 3 * sep;
    g.save(); g.translate(x, y); g.scale(squeeze, 1);
    g.globalAlpha = sep < .06 || i === pick ? 1 : .42;
    if (i === pick) { g.shadowColor = '#81C995'; g.shadowBlur = 34; }
    g.drawImage(art[i], -R * 1.025, -R * 1.025, R * 2.05, R * 2.05); g.shadowBlur = 0; g.globalAlpha = 1;
    g.beginPath(); g.arc(0, 0, R, 0, TAU); g.strokeStyle = i === pick ? '#81C995' : 'rgba(138,180,248,.35)'; g.lineWidth = i === pick ? 3 : 1; g.stroke();
    g.restore();
    if (sep > .25) { g.fillStyle = i === pick ? '#81C995' : '#8E959E'; g.font = 'bold 15px sans-serif'; g.textAlign = 'center'; g.fillText(i + 1, x, y - R - 12); }
  }
  g.fillStyle = '#8E959E'; g.font = '13px Tahoma'; g.direction = 'rtl'; g.textAlign = 'center'; g.fillText('اسحب بالماوس لتدوير الطبقات (1 هي الأمامية)', w / 2, 505);
}

function drawDive(w, t, dt) {
  if (goal === null) diveAt = (diveAt + dt / 5) % DIVE.length;
  else diveAt = lerp(diveAt, goal + .12, .045);
  const stage = Math.min(DIVE.length - 1, Math.floor(diveAt)); if (stage !== pick) show(stage);
  const x = w / 2, y = 260, color = DIVE[stage][3];
  specks.forEach(s => { const z = ((s[2] - diveAt * 3 - t * .25) % 6 + 6) % 6 + .15, k = 105 / z, r = s[1] * k;
    g.strokeStyle = color; g.globalAlpha = clamp(1 - z / 6); g.lineWidth = Math.min(3, 1 / z);
    g.beginPath(); g.moveTo(x + Math.cos(s[0]) * r, y + Math.sin(s[0]) * r); g.lineTo(x + Math.cos(s[0]) * r * 1.07, y + Math.sin(s[0]) * r * 1.07); g.stroke(); });
  g.globalAlpha = 1;
  for (let i = DIVE.length - 1; i >= 0; i--) {
    const z = (i - diveAt) + .72; if (z <= .08 || z > 3.4) continue;
    const R = 120 / z, alpha = clamp((z - .08) * 3) * clamp((3.4 - z) / 1.2);
    g.save(); g.globalAlpha = alpha; g.translate(x, y);
    if (i === 2) g.drawImage(art[0], -R * 1.45, -R * 1.45, R * 2.9, R * 2.9);
    else if (i === 5) { g.strokeStyle = '#D98F6A'; g.lineCap = 'round'; for (let k = 0; k < 13; k++) { let px = R * .35, py = 0, a = k / 13 * TAU;
        g.beginPath(); g.moveTo(px * Math.cos(a), px * Math.sin(a)); for (let s = 1; s < 8; s++) { const r = R * (.35 + s * .22), b = a + Math.sin(s * 2.1 + k) * .14; g.lineTo(r * Math.cos(b), r * Math.sin(b)); }
        g.lineWidth = Math.max(1, R * .016); g.stroke(); }
        g.fillStyle = '#FDD663'; g.beginPath(); g.arc(0, 0, R * .3, 0, TAU); g.fill(); }
    else { g.strokeStyle = DIVE[i][3]; for (let k = 0; k < 4; k++) { g.lineWidth = Math.max(1, R * (.035 - k * .007)); g.setLineDash(k % 2 ? [R * .1, R * .07] : []);
        g.beginPath(); g.arc(0, 0, R * (1 + k * .13), t * (k % 2 ? .3 : -.2), t * (k % 2 ? .3 : -.2) + TAU); g.stroke(); } g.setLineDash([]); }
    g.restore();
  }
  g.fillStyle = 'rgba(16,17,20,.86)'; g.fillRect(x - 125, 14, 250, 40);   // keeps the title readable
  g.fillStyle = color; g.font = 'bold 22px Tahoma'; g.textAlign = 'center'; g.direction = 'rtl'; g.fillText(DIVE[stage][0], x, 40);
  g.fillStyle = '#303338'; g.fillRect(40, 495, w - 80, 5); g.fillStyle = color; g.fillRect(40, 495, (w - 80) * diveAt / DIVE.length, 5);
}
function frame(ms) {
  requestAnimationFrame(frame);
  const w = size(), dt = Math.min(.05, (ms - last) / 1000 || 0); last = ms; if (!w) return;
  g.fillStyle = '#101114'; g.fillRect(0, 0, w, 520);
  mode ? drawDive(w, ms / 1000, dt) : drawLayers(w, ms / 1000);
}
build(); requestAnimationFrame(frame);
</script>"""


def brain_html(result):
    xai = result["xai"]

    def tiles(items):
        return [png_uri(cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)) for _, tile in items]

    data = {
        "strip": png_uri(result["strip"]), "l1": tiles(xai["layer1"]), "l2": tiles(xai["layer2"]),
        "hidden": [round(v, 4) for v in xai["hidden"]],
        "top": [[i if i is not None else "—", c] for i, c in result["top"]],
    }
    return scene_html(BRAIN_BODY.replace("__DATA__", json.dumps(data)))


def terrain_html(strip):
    small = cv2.resize(strip, (72, 24), interpolation=cv2.INTER_AREA)
    return scene_html(TERRAIN_BODY.replace("__DATA__", json.dumps({"v": small.tolist()})))


def brain_tab():
    result = st.session_state.get("result")
    if not result:
        panel("🧠 <b>عقل النظام بانتظار عين.</b><br>نفّذ فحصاً من غرفة الفحص ثم ارجع إلى هنا.")
        return
    st.caption(f'Scan: {result["source"]} | Predicted ID: {result["predicted_id"]}')
    title("تضاريس القزحية المفحوصة بالأبعاد الثلاثة")
    render_scene(terrain_html(result["strip"]), 484)
    if not result.get("xai"):
        panel("⚠️ تعذر استخراج بيانات النموذج الداخلية لهذا الفحص.", "warn")
        return
    xai = result["xai"]
    title("رحلة الصورة داخل الشبكة العصبية")
    render_scene(brain_html(result), 464)
    title("أين أثّرت الصورة على قرار النموذج؟")
    if not xai["has_heat"]:
        panel("لم يؤدِّ حجب أي منطقة إلى خفض درجة الفئة المتنبأ بها، لذا لا توجد مناطق بارزة.", "warn")
    left, right = st.columns(2)
    with left:
        st.image(xai["on_eye"], caption="Influence projected on the iris ring", use_container_width=True)
    with right:
        st.image(xai["heat"], caption="Occlusion sensitivity on the strip (64 × 128)",
                 use_container_width=True)
        panel("نحجب مربعاً صغيراً من الشريط في كل مرة ونقيس انخفاض درجة الفئة المختارة. "
              "<b>الأصفر:</b> تأثير أعلى نسبياً داخل هذه الصورة. <b>الأزرق الداكن:</b> تأثير أقل. "
              "الخريطة تقريبية، ولا تثبت أن القرار صحيح ولا أن المنطقة جزء تشريحي معين.")
    for label, key in (("أقوى خرائط الطبقة الأولى", "layer1"), ("أقوى خرائط الطبقة الثانية", "layer2")):
        title(label)
        for column, (channel, tile) in zip(st.columns(4) + st.columns(4), xai[key]):
            with column:
                st.image(tile, caption=f"Filter {channel + 1}", use_container_width=True)


HOME_BODY = r"""
<style>
.world{position:relative;height:740px;border-radius:40px;overflow:hidden;background:#131314;direction:rtl}
canvas{cursor:crosshair}
.head{position:absolute;top:16px;left:0;right:0;text-align:center;pointer-events:none;direction:ltr}
.head h1{margin:0 12px;font-size:clamp(17px,2.4vw,28px);font-weight:600;letter-spacing:.3px;text-shadow:0 0 25px #000}
.head h1 b{color:#8AB4F8}.head p{margin:6px;color:#9FC9AC;direction:rtl;font-size:15px}
.card{position:absolute;right:22px;bottom:78px;width:min(330px,calc(100% - 44px));padding:16px 20px;border-radius:26px 6px 26px 6px;
background:rgba(30,31,32,.82);backdrop-filter:blur(14px);border:1px solid rgba(138,180,248,.35);transition:.4s;opacity:0;transform:translateY(20px);pointer-events:none}
.card.show{opacity:1;transform:none}.card h2{margin:0;color:#81C995;font-size:21px}.card small{display:block;color:#8AB4F8;direction:ltr;text-align:right}
.card p{margin:8px 0 0;line-height:1.85;font-size:14px}
.bar{position:absolute;bottom:18px;left:12px;right:12px;display:flex;justify-content:center;gap:8px;flex-wrap:wrap}
.bar button{backdrop-filter:blur(10px);background:rgba(38,40,43,.8);font-size:13px}
</style>
<div class="world"><canvas id="c"></canvas>
<div class="head"><h1>Smart Iris <b>Biometric Identity</b> &amp; Achievement Verification System</h1><p>عينٌ حيّة: حرّك الماوس فوقها، واضغط على تفاصيلها لتغوص فيها</p></div>
<div class="card" id="card"><h2 id="n"></h2><small id="e"></small><p id="d"></p></div>
<div class="bar" id="bar"><button id="blink">😉 ارمش</button><button id="flash">☀️ ومضة ضوء</button></div></div>
<script>
/* name, english, text, radius fraction, label angle */
const P = [
 ['البؤبؤ','Pupil','فتحة يمر منها الضوء إلى داخل العين. تضيق في الضوء القوي وتتسع في الخافت.',.12,-2.75],
 ['الطوق القزحي','Collarette','الخط المتعرج البارز الذي يفصل المنطقة البؤبؤية عن المنطقة الهدبية.',.48,-.45],
 ['خبايا القزحية','Crypts of Fuchs','فجوات صغيرة في النسيج السطحي تكثر قرب الطوق، ويختلف توزيعها من عين لأخرى.',.62,.38],
 ['الألياف الشعاعية','Stromal Fibres','خيوط من النسيج الضام والأوعية تمتد من المركز نحو الخارج داخل سدى القزحية.',.75,2.72],
 ['أخاديد الانقباض','Contraction Furrows','ثنيات قوسية في الجزء الخارجي، ترتبط بانطواء النسيج عند تغير حجم البؤبؤ.',.87,3.55],
 ['الحوف','Limbus','منطقة الانتقال بين القرنية الشفافة وبياض العين.',1,.0]];
P[5][4] = -3.55;
const cv = document.getElementById('c'), [g, size] = setup(cv, 740), $ = id => document.getElementById(id);
const fibres = Array.from({length: 620}, (_, i) => ({a: i / 620 * TAU + rnd(-.02, .02), r0: rnd(.24, .56), len: rnd(.22, .56), bend: rnd(-.1, .1),
  w: rnd(.5, 2.4), hue: rnd(0, 1), light: rnd(32, 78), ph: rnd(0, TAU)}));
const crypts = Array.from({length: 46}, () => [rnd(0, TAU), rnd(.52, .74), rnd(.025, .07), rnd(.009, .025), rnd(0, TAU)]);
const collar = Array.from({length: 121}, () => rnd(-.028, .028)); collar[120] = collar[0];
const furrows = Array.from({length: 34}, () => [rnd(0, TAU), [.8, .87, .93][Math.floor(rnd(0, 2.99))], rnd(.18, .6)]);
const lashes = Array.from({length: 150}, (_, i) => [.07 + .86 * i / 149 + rnd(-.006, .006), rnd(.65, 1.15), rnd(-.07, .07)]);
const stars = Array.from({length: 160}, () => [rnd(), rnd(), rnd(.5, 2), rnd(0, TAU)]);
let pick = -1, mx = -999, my = -999, lx = 0, ly = 0, blinkAt = -9, flashAt = -9, clock = 0, born = null, cam = {z: 1, x: 0, y: 0}, geo = {}, labels = [], pupil = .3;
function choose(i) {
  pick = i; [...$('bar').querySelectorAll('[data-i]')].forEach(b => b.classList.toggle('on', +b.dataset.i === i));
  $('card').classList.toggle('show', i >= 0); if (i >= 0) { $('n').textContent = P[i][0]; $('e').textContent = P[i][1]; $('d').textContent = P[i][2]; }
}
P.forEach((p, i) => { const b = document.createElement('button'); b.textContent = p[0]; b.dataset.i = i; b.onclick = () => choose(pick === i ? -1 : i); $('bar').appendChild(b); });
$('blink').onclick = () => blinkAt = clock; $('flash').onclick = () => flashAt = clock;
cv.onpointermove = e => { const b = cv.getBoundingClientRect(); mx = e.clientX - b.left; my = e.clientY - b.top; };
cv.onpointerleave = () => { mx = my = -999; };
cv.onclick = e => {
  const b = cv.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top;
  const hit = labels.findIndex(l => Math.abs(x - l[0]) < 62 && Math.abs(y - l[1]) < 18); if (hit >= 0) return choose(hit);
  const r = Math.hypot(x - geo.x, y - geo.y) / geo.R;
  choose(r > 1.08 ? -1 : r < pupil + .03 ? 0 : r < .53 ? 1 : r < .7 ? 2 : r < .8 ? 3 : r < .95 ? 4 : 5);
};
const at = (r, a) => [r * Math.cos(a), r * Math.sin(a)];

function iris(R, t, grow, mouseA, mouseR) {
  const base = g.createRadialGradient(0, 0, R * .2, 0, 0, R);
  [[0, '#402a0f'], [.24, '#a97c34'], [.42, '#66804f'], [.6, '#246d78'], [.84, '#264f86'], [1, '#08101f']].forEach(s => base.addColorStop(s[0], s[1]));
  g.fillStyle = base; g.beginPath(); g.arc(0, 0, R * grow, 0, TAU); g.fill();
  g.lineCap = 'round';
  fibres.forEach((f, i) => {
    let d = Math.atan2(Math.sin(mouseA - f.a), Math.cos(mouseA - f.a));
    const near = mouseR < 1.15 ? Math.exp(-d * d * 22) : 0;
    const sway = Math.sin(t * 1.4 + f.ph) * .016 + d * near * .3, r1 = Math.min(.97, f.r0 + f.len) * grow, r0 = Math.min(f.r0, r1);
    const hue = f.r0 < .4 ? 34 + f.hue * 24 : 165 + f.hue * 55;
    g.strokeStyle = `hsla(${hue},${55 + near * 35}%,${f.light + near * 20}%,${.3 + near * .55})`; g.lineWidth = f.w * R / 260;
    const a = at(R * r0, f.a), m = at(R * (r0 + r1) / 2, f.a + f.bend + sway), z = at(R * r1, f.a + sway * .5);
    g.beginPath(); g.moveTo(...a); g.quadraticCurveTo(...m, ...z); g.stroke();
    if (i % 6 === 0) { const q = (t * .23 + f.ph / TAU) % 1, u = 1 - q;
      g.fillStyle = `rgba(215,245,255,${Math.sin(q * Math.PI) * .85})`; g.beginPath();
      g.arc(u * u * a[0] + 2 * u * q * m[0] + q * q * z[0], u * u * a[1] + 2 * u * q * m[1] + q * q * z[1], R * .0055, 0, TAU); g.fill(); }
  });
  crypts.forEach(c => { if (c[1] > grow) return; g.save(); g.rotate(c[0]); g.translate(R * c[1], 0); g.beginPath();
    g.ellipse(0, 0, R * c[2] * (1 + .05 * Math.sin(t * 2 + c[4])), R * c[3], 0, 0, TAU); g.fillStyle = 'rgba(4,14,22,.7)'; g.fill();
    g.strokeStyle = 'rgba(165,230,205,.42)'; g.lineWidth = 1.2; g.stroke(); g.restore(); });
  [0, 1, 2].forEach(k => { g.beginPath(); collar.forEach((j, i) => { const q = at(R * grow * (.47 + k * .014 + j + .004 * Math.sin(t * 2 + i)), i / 120 * TAU); i ? g.lineTo(...q) : g.moveTo(...q); });
    g.strokeStyle = `rgba(246,211,134,${.65 - k * .18})`; g.lineWidth = R * (.016 - k * .004); g.stroke(); });
  furrows.forEach(f => { g.beginPath(); g.arc(0, 0, R * f[1] * grow, f[0], f[0] + f[2]); g.strokeStyle = 'rgba(2,10,24,.62)'; g.lineWidth = R * .014; g.stroke();
    g.beginPath(); g.arc(0, 0, R * (f[1] + .018) * grow, f[0], f[0] + f[2] * .7); g.strokeStyle = 'rgba(175,215,250,.22)'; g.lineWidth = 1; g.stroke(); });
  const rim = g.createRadialGradient(0, 0, R * .86, 0, 0, R * 1.02);
  rim.addColorStop(0, 'rgba(0,0,0,0)'); rim.addColorStop(1, 'rgba(2,6,14,.96)'); g.fillStyle = rim; g.beginPath(); g.arc(0, 0, R * 1.02 * grow, 0, TAU); g.fill();
}

let prev = 0;
function frame(ms) {
  requestAnimationFrame(frame);
  const w = size(), dt = Math.min(.05, (ms - prev) / 1000 || 0); prev = ms; if (!w) return;
  clock += dt; if (born === null) born = clock;
  const t = clock, age = t - born, narrow = w < 700, R = narrow ? w * .31 : 200, cx = w / 2, cy = narrow ? 300 : 385;
  g.fillStyle = '#131314'; g.fillRect(0, 0, w, 740);
  stars.forEach(s => { g.fillStyle = `rgba(138,180,248,${.1 + .35 * Math.abs(Math.sin(t * .7 + s[3]))})`; g.fillRect(s[0] * w, s[1] * 740, s[2], s[2]); });
  const aura = g.createRadialGradient(cx, cy, R * .6, cx, cy, R * 2.7);
  aura.addColorStop(0, 'rgba(70,135,170,.34)'); aura.addColorStop(.5, 'rgba(90,90,160,.09)'); aura.addColorStop(1, 'rgba(19,19,20,0)');
  g.fillStyle = aura; g.fillRect(0, 0, w, 740);

  const zoom = pick < 0 ? 1 : pick === 5 ? 1.08 : 1.65;
  const focus = pick > 0 && pick < 5 ? at(R * P[pick][3], P[pick][4]) : [0, 0];
  cam.z = lerp(cam.z, zoom, .055); cam.x = lerp(cam.x, focus[0] * .72, .055); cam.y = lerp(cam.y, focus[1] * .72, .055);
  const closeness = clamp((cam.z - 1) / .5);

  /* eyelid opening: intro, automatic blink every ~7s, manual blink */
  const pulse = x => x > 0 && x < .36 ? Math.sin(x / .36 * Math.PI) : 0;
  const open = clamp((age - .25) / 1.5) * (1 - Math.max(pulse(t - blinkAt), pick < 0 ? pulse((t % 7) - 6.4) : 0));
  const W = Math.min(w * .49, R * 2.45), H = R * 1.22 * Math.max(.015, open) * (1 + closeness * 1.6);
  const lids = () => { g.beginPath(); g.moveTo(cx - W, cy); g.bezierCurveTo(cx - W * .45, cy - H * 1.34, cx + W * .45, cy - H * 1.34, cx + W, cy);
    g.bezierCurveTo(cx + W * .45, cy + H * 1.16, cx - W * .45, cy + H * 1.16, cx - W, cy); g.closePath(); };
  g.save(); lids(); g.clip();
  const white = g.createRadialGradient(cx, cy, R * .8, cx, cy, W);
  white.addColorStop(0, '#9fabbb'); white.addColorStop(.55, '#56606f'); white.addColorStop(1, '#222630');
  g.fillStyle = white; g.fillRect(0, 0, w, 740);

  const inside = mx > -900;
  lx = lerp(lx, inside ? Math.max(-1, Math.min(1, (mx - cx) / (w / 2))) : Math.sin(t * .43) * .35, .05);
  ly = lerp(ly, inside ? Math.max(-1, Math.min(1, (my - cy) / 300)) : Math.cos(t * .31) * .2, .05);
  const gx = lx * 34 * (1 - closeness), gy = ly * 24 * (1 - closeness);
  g.translate(cx + gx - cam.x * cam.z, cy + gy - cam.y * cam.z); g.scale(cam.z, cam.z);
  geo = {x: cx + gx - cam.x * cam.z, y: cy + gy - cam.y * cam.z, R: R * cam.z};
  const mA = Math.atan2(my - geo.y, mx - geo.x), mR = inside ? Math.hypot(mx - geo.x, my - geo.y) / geo.R : 9;
  iris(R, t, ease(clamp((age - .6) / 2)), mA, mR);

  const bright = pulse((t - flashAt) / 5);
  pupil = lerp(pupil, (mR < .3 ? .36 : .27) + .028 * Math.sin(t * 1.25) + .007 * Math.sin(t * 5) - (t - flashAt < 1.6 ? .12 : 0), .09);
  const px = lx * R * .025, py = ly * R * .025;
  const halo = g.createRadialGradient(px, py, R * pupil * .75, px, py, R * pupil * 1.3);
  halo.addColorStop(0, '#000'); halo.addColorStop(1, 'rgba(0,0,0,0)'); g.fillStyle = halo; g.beginPath(); g.arc(px, py, R * pupil * 1.3, 0, TAU); g.fill();
  g.beginPath(); for (let i = 0; i <= 140; i++) { const q = at(R * pupil * (1 + (i % 2 ? .028 : -.006) + .008 * Math.sin(i * .7 + t * 2)), i / 140 * TAU); i ? g.lineTo(px + q[0], py + q[1]) : g.moveTo(px + q[0], py + q[1]); }
  g.fillStyle = '#030406'; g.fill(); g.strokeStyle = '#654019'; g.lineWidth = R * .01; g.stroke();

  if (pick >= 0) {
    const lo = [0, .43, .52, .66, .79, .94][pick], hi = [pupil + .02, .53, .74, .82, .96, 1.04][pick];
    g.beginPath(); g.rect(-w * 2, -1500, w * 4, 3000); g.arc(0, 0, R * hi, 0, TAU); g.fillStyle = 'rgba(5,6,9,.6)'; g.fill('evenodd');
    if (lo) { g.beginPath(); g.arc(0, 0, R * lo, 0, TAU); g.fill(); }
    g.setLineDash([8, 7]); g.lineDashOffset = -t * 30; g.strokeStyle = '#81C995'; g.lineWidth = 2 / cam.z;
    [lo, hi].forEach(r => { if (r) { g.beginPath(); g.arc(0, 0, R * r, 0, TAU); g.stroke(); } }); g.setLineDash([]);
  }
  /* corneal reflections */
  g.fillStyle = 'rgba(232,244,255,.82)'; g.beginPath(); g.ellipse(-R * .27 - lx * 11, -R * .3 - ly * 9, R * .105, R * .062, -.55, 0, TAU); g.fill();
  g.fillStyle = 'rgba(190,218,255,.5)'; g.beginPath(); g.arc(R * .27 - lx * 6, R * .25 - ly * 5, R * .026, 0, TAU); g.fill();
  g.setTransform(Math.min(2, devicePixelRatio || 1), 0, 0, Math.min(2, devicePixelRatio || 1), 0, 0);
  const shade = g.createLinearGradient(0, cy - H, 0, cy); shade.addColorStop(0, 'rgba(0,0,0,.72)'); shade.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = shade; g.fillRect(0, cy - H, w, H);
  g.restore();

  /* lids and lashes */
  const fade = 1 - closeness;
  g.globalAlpha = fade; lids(); g.strokeStyle = '#59657A'; g.lineWidth = 3; g.shadowColor = '#8AB4F8'; g.shadowBlur = 18; g.stroke(); g.shadowBlur = 0;
  lashes.forEach(l => { const u = l[0], v = 1 - u, bz = (a, b, c, d) => v * v * v * a + 3 * v * v * u * b + 3 * v * u * u * c + u * u * u * d;
    const x = bz(cx - W, cx - W * .45, cx + W * .45, cx + W), y = bz(cy, cy - H * 1.34, cy - H * 1.34, cy), len = 30 * l[1] * Math.sin(u * Math.PI);
    const lean = (u - .5) * 1.5 + l[2];
    g.fillStyle = 'rgba(112,130,160,.8)'; g.beginPath(); g.moveTo(x - 1.5, y);   // tapered, curled lash
    g.quadraticCurveTo(x + lean * len * .45, y - len * .72, x + lean * len * 1.7, y - len * .62);
    g.quadraticCurveTo(x + lean * len * .55, y - len * .55, x + 1.5, y); g.fill(); });
  g.globalAlpha = 1;

  /* orbit rings */
  if (age > 1.4) [[1.38, .12, '#8AB4F8', [90, 26, 4, 26]], [1.5, -.08, '#81C995', [2, 11]], [1.64, .05, '#C3A6FF', [180, 130]]].forEach(o => {
    g.save(); g.translate(cx, cy); g.rotate(t * o[1]); g.setLineDash(o[3]); g.strokeStyle = o[2]; g.globalAlpha = .55 * fade * clamp(age - 1.4);
    g.lineWidth = 1.3; g.beginPath(); g.arc(0, 0, R * o[0], 0, TAU); g.stroke(); g.restore(); });

  /* floating anatomy labels */
  labels = [];
  if (!narrow && age > 2.6) P.forEach((p, i) => {
    const side = [-1, 1, 1, -1, -1, -1][i], row = [-.82, -.72, .62, .12, .74, -.36][i];
    const x = cx + side * Math.min(w / 2 - 76, R * 2.3), y = cy + row * R * 1.28 + Math.sin(t * 1.2 + i) * 4;
    const tip = at(R * (i === 0 ? .18 : p[3]), Math.atan2(row, side * 1.5)); labels.push([x, y]);
    g.globalAlpha = fade * clamp(age - 2.6 - i * .18);
    g.strokeStyle = pick === i ? '#81C995' : 'rgba(138,180,248,.55)'; g.lineWidth = 1; g.beginPath(); g.moveTo(cx + gx + tip[0], cy + gy + tip[1]); g.lineTo(x - side * 85, y); g.lineTo(x - side * 62, y); g.stroke();
    g.fillStyle = '#81C995'; g.beginPath(); g.arc(cx + gx + tip[0], cy + gy + tip[1], 3 + Math.sin(t * 3 + i), 0, TAU); g.fill();
    g.fillStyle = 'rgba(30,31,32,.86)'; g.beginPath(); g.roundRect(x - 62, y - 17, 124, 34, 17); g.fill(); g.stroke();
    g.fillStyle = '#E6E8EB'; g.font = '13px Tahoma'; g.textAlign = 'center'; g.direction = 'rtl'; g.fillText(p[0], x, y + 5); g.globalAlpha = 1;
  });
  if (bright > 0 && t - flashAt < 1.2) { g.fillStyle = `rgba(195,220,255,${.2 * (1 - (t - flashAt) / 1.2)})`; g.fillRect(0, 0, w, 740); }
}
function ease(v) { return v * v * (3 - 2 * v); }
requestAnimationFrame(frame);
</script>"""


PAGES = [
    ("home", "👁️", "العين الحية"),
    ("real", "📸", "عيون حقيقية"),
    ("verify", "🔍", "غرفة الفحص"),
    ("brain", "🧠", "عقل النظام"),
    ("eye", "🧬", "أعماق العين"),
    ("arena", "⚡", "ساحة التحدي"),
    ("game", "🕵️", "لعبة المحقق"),
    ("galaxy", "🌌", "مجرة القزحية"),
    ("compare", "⚖️", "مقارنة عينين"),
    ("present", "🎤", "وضع العرض"),
    ("nir", "📷", "ماسح NIR"),
    ("db", "🗂️", "السجلات"),
    ("gallery", "🏆", "الإنجازات"),
    ("center", "📊", "القيادة"),
    ("diagnosis", "🩺", "التشخيص"),
]

# Whole-page "living iris" theme, layered on top of the base stylesheet
LIVING_CSS = """
<style>
.stApp { background:#131314; }
.stApp::before { content:""; position:fixed; z-index:0; pointer-events:none; width:150vmax; height:150vmax;
  left:calc(50% - 75vmax); top:calc(50% - 75vmax); border-radius:50%; opacity:.2;
  background:repeating-conic-gradient(from 0deg,#8AB4F8 0deg .25deg,transparent .6deg 2.3deg),
             repeating-conic-gradient(from 1deg,#81C995 0deg .2deg,transparent .5deg 5.7deg);
  -webkit-mask-image:radial-gradient(circle,transparent 11%,#000 19%,rgba(0,0,0,.35) 40%,transparent 66%);
  mask-image:radial-gradient(circle,transparent 11%,#000 19%,rgba(0,0,0,.35) 40%,transparent 66%);
  animation:iris-turn 160s linear infinite; }
.stApp::after { content:""; position:fixed; z-index:0; pointer-events:none; width:70vmin; height:70vmin;
  left:calc(50% - 35vmin); top:calc(50% - 35vmin); border-radius:50%;
  background:radial-gradient(circle,transparent 31%,rgba(129,201,149,.13) 35%,rgba(138,180,248,.08) 48%,transparent 68%);
  animation:iris-breathe 5s ease-in-out infinite; }
@keyframes iris-turn { to { transform:rotate(360deg); } }
@keyframes iris-breathe { 50% { transform:scale(1.25); } }
.block-container { position:relative; z-index:1; max-width:1280px; }

/* circular navigation */
[class*="st-key-nav_"] button { width:76px; height:76px; min-height:76px; border-radius:50% !important; margin:auto;
  display:flex; background:radial-gradient(circle,#131314 0 33%,#233452 36%,#1E1F20 68%) !important;
  border:2px solid #384256 !important; transition:transform .3s,box-shadow .3s; }
[class*="st-key-nav_"] button p { font-size:1.65rem; }
[class*="st-key-nav_"] button:hover { transform:scale(1.13) rotate(7deg); box-shadow:0 0 28px rgba(138,180,248,.5) !important; }
[class*="st-key-nav_"] { display:flex; justify-content:center; width:100%; }
.nav-label { text-align:center; color:#9AA0A8; font:500 .85rem 'Tajawal',sans-serif; margin-top:-6px; }
.nav-label.active { color:#81C995; font-weight:800; }

/* glass surfaces */
.panel,.box,.stat,.tile,[data-testid="stForm"],[data-testid="stFileUploader"] section {
  background:rgba(30,31,32,.68) !important; backdrop-filter:blur(16px); }
.panel,.box,[data-testid="stForm"] { border-radius:36px 10px 36px 10px; }
.page-head { display:flex; direction:rtl; align-items:center; gap:20px; margin:18px 0; padding:18px 26px;
  border-radius:99px; background:linear-gradient(90deg,rgba(35,51,78,.85),rgba(30,31,32,.6));
  border:1px solid #384256; font-family:'Tajawal',sans-serif; }
.page-head .mini { flex:none; width:64px; height:64px; border-radius:50%; animation:iris-turn 14s linear infinite;
  background:radial-gradient(circle,#0d0e11 0 27%,#81C995 29% 32%,transparent 34%),
  repeating-conic-gradient(#8AB4F8 0 3deg,#244a63 5deg 9deg); box-shadow:0 0 26px rgba(138,180,248,.45); }
.page-head b { display:block; font-size:1.7rem; } .page-head span { color:#9AA0A8; }
.st-key-upload_zone, .st-key-random_zone { background:rgba(30,31,32,.7); border:1px solid #384256;
  border-radius:48px 12px 48px 12px; padding:20px; backdrop-filter:blur(16px); }
</style>
"""

PAGE_NOTES = {
    "arena": "اضغط على النظام حتى تعرف حدوده",
    "game": "هل عينك أدق في قراءة البصمة؟",
    "real": "صور حقيقية من قاعدة البيانات تنبض بالحياة",
    "diagnosis": "ابحث عن سبب عدم تطابق النتائج",
    "galaxy": "آلاف الجزيئات تتشكل على هيئة قزحية",
    "compare": "شاهد الفرق بين نسيجين",
    "present": "قدّم مشروعك أمام لجنة المناقشة",
    "verify": "ضع عينك أمام النظام: ارفع صورة أو اسحب عينة",
    "brain": "داخل قزحيتك وداخل الشبكة العصبية",
    "eye": "من سطح القزحية إلى أعمق طبقاتها",
    "nir": "العتاد المطلوب للفحص الحي",
    "db": "إضافة وتعديل ملفات الأشخاص",
    "gallery": "قصص النجاح خلف كل رقم",
    "center": "كل عمليات الفحص في مكان واحد",
}


def go_to(page):
    st.session_state["page"] = page


def navigation():
    current = st.session_state.get("page", "home")
    cells = []
    for start in range(0, len(PAGES), 6):
        cells += list(st.columns(6))
    for column, (key, icon, label) in zip(cells, PAGES):
        with column:
            st.button(icon, key=f"nav_{key}", on_click=go_to, args=(key,), help=label)
            markup(f'<div class="nav-label {"active" if key == current else ""}">{label}</div>')
    markup(f"<style>.st-key-nav_{current} button {{ border-color:#81C995 !important; "
           "box-shadow:0 0 30px rgba(129,201,149,.55) !important; }</style>")
    return current


def page_head(page):
    label = next(name for key, _, name in PAGES if key == page)
    markup(f'<div class="page-head"><div class="mini"></div><div><b>{label}</b>'
           f"<span>{PAGE_NOTES[page]}</span></div></div>")


# =====================================================================
# Presentation mode, particle galaxy, and visual comparison
# =====================================================================
PRESENT_BODY = r"""
<style>
.deck{position:relative;height:640px;border-radius:40px;overflow:hidden;border:1px solid #303845;direction:rtl}
.slide{position:absolute;top:50%;right:6%;width:48%;transform:translateY(-50%)}
.slide>*{animation:rise .8s both}.slide h2{animation-delay:.15s}.slide ul{animation-delay:.35s}
@keyframes rise{from{opacity:0;transform:translateY(30px)}}
.num{color:#81C995;letter-spacing:3px}.slide h2{font-size:clamp(25px,4vw,46px);margin:10px 0 18px;line-height:1.35}
.slide li{font-size:clamp(14px,1.7vw,19px);line-height:2.1;color:#C9CFD8}
.nav{position:absolute;bottom:18px;left:18px;right:18px;display:flex;gap:10px;align-items:center}
.progress{flex:1;height:6px;background:#303338;border-radius:9px;overflow:hidden}.progress i{display:block;height:100%;background:linear-gradient(90deg,#8AB4F8,#81C995);transition:.6s}
@media(max-width:700px){.slide{width:88%;top:66%}}
</style>
<div class="deck" id="deck" tabindex="0"><canvas id="c"></canvas><div class="slide" id="slide"></div>
<div class="nav"><button id="prev">السابق</button><button id="next" class="on">التالي</button><button id="auto">▶ تلقائي</button>
<div class="progress"><i id="bar"></i></div><span id="count" dir="ltr"></span></div></div>
<script>
const S = [
 ['المشروع','هويتك في عينك',['نظام ذكي للتعرف على الهوية وعرض الإنجازات من صورة القزحية','Python · OpenCV · PyTorch · Streamlit · SQLite']],
 ['الفكرة','لماذا القزحية؟',['نسيجها غني بالتفاصيل','يختلف بين العينين وبين التوائم المتطابقة','عضو داخلي ظاهر يمكن تصويره دون لمس']],
 ['الخطوة 1','تحديد البؤبؤ',['فلتر وسيط لتقليل الضوضاء','عتبة عكسية لعزل المناطق الغامقة','دائرة حول أكبر منطقة، ويُقدَّر حد القزحية بمقدار 2.4 ضعف']],
 ['الخطوة 2','فرد القزحية',['تحويل الحلقة إلى شريط 64 × 128','تقليل أثر اختلاف حجم البؤبؤ','تحسين التباين ثم القسمة على 255']],
 ['الخطوة 3','الشبكة العصبية',['طبقتا التفاف: 32 ثم 64 مرشحاً','طبقة من 128 عصبوناً','طبقة مخرجات بعدد الفئات المدربة']],
 ['الخطوة 4','الهوية والإنجاز',['رقم الفئة يقود إلى ملف في SQLite','تُحجب البطاقة عند ضعف الثقة أو عدم نشاط الملف','كل فحص يُسجَّل في مركز القيادة']],
 ['بصراحة علمية','حدود المشروع',['التصنيف مغلق: يختار دائماً إحدى الفئات المدربة','الثقة العالية لا تثبت أن الشخص مسجل','ماسح NIR واجهة محاكاة، والملفات وهمية للعرض']],
 ['المستقبل','الخطوة التالية',['مقارنة البصمات (embeddings) بعتبة مُعايرة','ربط مستشعر NIR حقيقي وكشف الصور المزيفة','تقييم على بيانات اختبار مستقلة']]];
const cv = document.getElementById('c'), [g, size] = setup(cv, 640), tex = makeIris(), $ = id => document.getElementById(id);
let at = 0, auto = false, since = performance.now(), changed = since, spin = 0;
function show(i) {
  at = (i + S.length) % S.length; since = changed = performance.now(); const s = S[at];
  $('slide').innerHTML = `<div class="num">${s[0]}</div><h2>${s[1]}</h2><ul>${s[2].map(x => `<li>${x}</li>`).join('')}</ul>`;
  $('bar').style.width = (at + 1) / S.length * 100 + '%'; $('count').textContent = `${at + 1} / ${S.length}`;
}
$('next').onclick = () => show(at + 1); $('prev').onclick = () => show(at - 1);
$('auto').onclick = () => { auto = !auto; since = performance.now(); $('auto').classList.toggle('on', auto); };
$('deck').onkeydown = e => { if (e.key === 'ArrowLeft' || e.key === ' ') { e.preventDefault(); show(at + 1); } if (e.key === 'ArrowRight') show(at - 1); };
function frame(ms) {
  requestAnimationFrame(frame); const w = size(); if (!w) return; if (auto && ms - since > 7000) show(at + 1);
  const t = ms / 1000, narrow = w < 700, x = narrow ? w / 2 : w * .25, y = narrow ? 150 : 290, burst = Math.max(0, 1 - (ms - changed) / 900);
  const R = (narrow ? 90 : Math.min(180, w * .18)) * (1 + burst * .18);
  g.fillStyle = '#15171b'; g.fillRect(0, 0, w, 640);
  const gl = g.createRadialGradient(x, y, R * .4, x, y, R * 2.3); gl.addColorStop(0, 'rgba(80,145,180,.35)'); gl.addColorStop(1, 'transparent'); g.fillStyle = gl; g.fillRect(0, 0, w, 640);
  g.save(); g.translate(x, y); g.rotate(burst * .6); drawEye(g, tex, 0, 0, R, [.3,.3,.2,.34,.28,.3,.38,.24][at] + .012 * Math.sin(t * 2)); g.restore();
  g.lineWidth = 2;
  for (let k = 0; k < 3; k++) { g.save(); g.translate(x, y); g.rotate(t * (k % 2 ? -.3 : .22) + at); g.strokeStyle = ['#8AB4F8','#81C995','#C3A6FF'][k]; g.setLineDash([[90,30],[3,12],[170,110]][k]);
    g.beginPath(); g.arc(0, 0, R * (1.14 + k * .13) + burst * 40 * k, 0, TAU); g.stroke(); g.restore(); }
  if (at === 2) { g.strokeStyle = '#81C995'; g.lineWidth = 3; g.beginPath(); g.arc(x, y, R * .21, 0, TAU * clamp((ms - changed) / 1200)); g.stroke(); }
  if (at === 3) { const a = t * 1.6; g.strokeStyle = '#fff'; g.beginPath(); g.moveTo(x + .34 * R * Math.cos(a), y + .34 * R * Math.sin(a)); g.lineTo(x + R * Math.cos(a), y + R * Math.sin(a)); g.stroke(); }
}
show(0); requestAnimationFrame(frame);
</script>"""

GALAXY_BODY = r"""
<style>.box{border:1px solid #303845;border-radius:36px;overflow:hidden;background:#101114}canvas{cursor:crosshair;touch-action:none}
.nav{display:flex;gap:8px;justify-content:center;flex-wrap:wrap;padding:12px;direction:rtl}</style>
<div class="box"><canvas id="c"></canvas><div class="nav"><button data-m="0" class="on">👁️ قزحية</button><button data-m="1">📏 شريط مفرود</button>
<button data-m="2">🌀 دوامة</button><button data-m="3">🌐 كرة</button><button id="boom">💥 فجّرها</button></div></div>
<script>
const D = __DATA__;            // D.v: real strip values from the last scan, or null
const cv = document.getElementById('c'), [g, size] = setup(cv, 620);
const N = 3600, P = Array.from({length: N}, (_, i) => {
  const u = (i % 120) / 119, v = Math.floor(i / 120) / 29;
  const value = D.v ? D.v[Math.round(v * (D.v.length - 1))][Math.round(u * (D.v[0].length - 1))] / 255
                    : clamp(.5 + .3 * Math.sin(u * 190 + v * 7) + rnd(-.25, .25));
  return {u, v, value, x: rnd(-600, 600), y: rnd(-400, 400), vx: 0, vy: 0, ph: rnd(0, TAU)};
});
let mode = 0, mx = 1e5, my = 1e5;
document.querySelectorAll('[data-m]').forEach(b => b.onclick = () => { mode = +b.dataset.m; document.querySelectorAll('[data-m]').forEach(x => x.classList.toggle('on', x === b)); });
const boom = () => P.forEach(p => { const a = rnd(0, TAU), f = rnd(8, 34); p.vx += Math.cos(a) * f; p.vy += Math.sin(a) * f; });
document.getElementById('boom').onclick = boom; cv.onclick = boom;
cv.onpointermove = e => { const b = cv.getBoundingClientRect(); mx = e.clientX - b.left - b.width / 2; my = e.clientY - b.top - 300; };
cv.onpointerleave = () => mx = my = 1e5;
function target(p, t, w) {
  const R = Math.min(250, w * .42);
  if (mode === 1) return [(p.u - .5) * Math.min(w - 40, 900), (p.v - .5) * 230 + (p.value - .5) * 14 * Math.sin(t * 2 + p.u * 12)];
  if (mode === 2) { const r = R * (.12 + .95 * p.v), a = p.u * TAU + t * (.9 - p.v * .6) + p.v * 5; return [r * Math.cos(a), r * Math.sin(a) * .72]; }
  if (mode === 3) { const lat = (p.v - .5) * Math.PI, lon = p.u * TAU + t * .35, z = Math.cos(lat) * Math.cos(lon), k = 1 + z * .18;
    return [R * Math.cos(lat) * Math.sin(lon) * k, R * Math.sin(lat) * k]; }
  const r = R * (.34 + .66 * p.v) + Math.sin(t * 1.5 + p.ph) * 3, a = p.u * TAU + Math.sin(t * .6 + p.v * 5) * .025; return [r * Math.cos(a), r * Math.sin(a)];
}
function frame(ms) {
  requestAnimationFrame(frame); const w = size(); if (!w) return; const t = ms / 1000;
  g.globalCompositeOperation = 'source-over'; g.fillStyle = 'rgba(16,17,20,.34)'; g.fillRect(0, 0, w, 620);
  P.forEach(p => {
    const [tx, ty] = target(p, t, w), dx = p.x - mx, dy = p.y - my, d = Math.hypot(dx, dy);
    p.vx += (tx - p.x) * .018; p.vy += (ty - p.y) * .018;
    if (d < 90 && d > .1) { p.vx += dx / d * (90 - d) * .075; p.vy += dy / d * (90 - d) * .075; }
    p.vx *= .84; p.vy *= .84; p.x += p.vx; p.y += p.vy;
    const s = 1.2 + p.value * 2.1;
    g.fillStyle = `hsla(${265 - 175 * p.value},72%,${48 + 18 * p.value}%,.92)`; g.fillRect(w / 2 + p.x - s / 2, 300 + p.y - s / 2, s, s);
  });
  g.globalCompositeOperation = 'source-over'; g.fillStyle = '#B6BDC7'; g.font = '13px Tahoma'; g.textAlign = 'center'; g.direction = 'rtl';
  g.fillText(D.v ? 'ألوان الجزيئات من شريط قزحية آخر فحص. حرّك الماوس لتفريقها.' : 'نمط تجريبي. نفّذ فحصاً لتتلون الجزيئات من قزحية حقيقية.', w / 2, 604);
}
requestAnimationFrame(frame);
</script>"""


def js_data(data):
    # "<" is escaped so database text can never close the script tag
    return json.dumps(data).replace("<", "\\u003c")


def galaxy_html(result):
    values = None
    if result:
        values = cv2.resize(result["strip"], (120, 30), interpolation=cv2.INTER_AREA).tolist()
    return scene_html(GALAXY_BODY.replace("__DATA__", js_data({"v": values})))


def compare_strips(first, second, max_shift=12):
    """
    Align two strips by a small circular rotation and measure pixel similarity.
    For visual exploration only: this is not an identity test.
    """
    a = first.astype(np.float32) - first.mean()

    def correlation(shift):
        b = np.roll(second, shift, axis=1).astype(np.float32)
        b -= b.mean()
        scale = float(np.sqrt((a * a).sum() * (b * b).sum()))
        return float((a * b).sum()) / scale if scale else 0.0

    shift = max(range(-max_shift, max_shift + 1), key=correlation)
    aligned = np.roll(second, shift, axis=1)
    difference = np.abs(first.astype(np.float32) - aligned.astype(np.float32)) / 255
    return correlation(shift), shift, aligned, difference


def compare_tab():
    panel("🔬 <b>مختبر المقارنة البصرية.</b> يقارن بكسلات شريطين بعد محاذاة دورانية بسيطة. "
          "<b>لا يقرر إن كانت العينان لشخص واحد</b>، ولا يستخدم نموذج CNN.")
    results = []
    for column, side, label in zip(st.columns(2), ("a", "b"), ("العين الأولى", "العين الثانية")):
        with column:
            title(label)
            uploaded = st.file_uploader(label, type=["bmp", "png", "jpg", "jpeg"], key=f"cmp_up_{side}")
            if st.button("🎲 عينة عشوائية", key=f"cmp_rand_{side}", use_container_width=True):
                images = list_dataset_images()
                if images:
                    st.session_state[f"cmp_{side}"] = str(random.choice(images)[1])
                else:
                    panel("⚠️ لا توجد صور في قاعدة البيانات.", "warn")
            gray, source = None, ""
            path = st.session_state.get(f"cmp_{side}")
            if uploaded is not None:  # an uploaded file takes priority
                gray, source = decode_gray(uploaded.getvalue()), uploaded.name
            elif path and Path(path).is_file():
                gray, source = decode_gray(Path(path).read_bytes()), Path(path).name
            result = preprocess(gray) if gray is not None else None
            if result:
                st.image(result["overlay"], caption=source, use_container_width=True)
                st.image(result["strip"], use_container_width=True)
            elif source:
                panel("⚠️ تعذرت معالجة هذه الصورة.", "warn")
            results.append(result)
    if all(results):
        score, shift, aligned, difference = compare_strips(results[0]["strip"], results[1]["strip"])
        title("خريطة الاختلاف بعد المحاذاة")
        st.image(heat_colors(difference), caption="Dark blue: small difference | Amber: large difference",
                 use_container_width=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            metric("Pixel correlation (-1 to 1)", f"{score:.3f}")
        with c2:
            metric("Mean pixel difference", f"{difference.mean() * 100:.1f}%")
        with c3:
            metric("Rotation shift", f"{shift * 360 / ANG_RES:.1f}°")
        st.caption("These numbers are affected by lighting, eyelids, and segmentation. No decision threshold is applied.")


# =====================================================================
# Diagnosis lab: why does a prediction disagree with the folder number?
# =====================================================================
MAPPING_PATH = BASE_DIR / "class_mapping.json"


def evaluate_dataset(model, progress=None):
    """Run the model on every dataset image. Returns (rows, skipped_count)."""
    rows, skipped = [], 0
    images = list_dataset_images()
    for number, (subject, path) in enumerate(images, start=1):
        result = preprocess_file(path)
        if result is None:
            skipped += 1
        else:
            with torch.no_grad():
                probabilities = torch.softmax(model(torch.from_numpy(result["tensor"])), dim=1)[0].tolist()
            index = max(range(len(probabilities)), key=probabilities.__getitem__)
            rows.append({"subject": subject, "file": path.relative_to(DATASET_DIR).as_posix(),
                         "index": index, "confidence": probabilities[index] * 100})
        if progress:
            progress(number / len(images))
    return rows, skipped


def agreement(rows, mapping):
    return sum(mapping.get(r["index"]) == r["subject"] for r in rows) / len(rows) if rows else 0.0


def majority_mapping(rows):
    """
    For each class index, the folder it is predicted for most often.
    Returns (mapping, is_one_to_one).
    """
    votes = {}
    for row in rows:
        counts = votes.setdefault(row["index"], {})
        counts[row["subject"]] = counts.get(row["subject"], 0) + 1
    mapping = {i: max(c, key=c.get) for i, c in votes.items()}
    subjects = {r["subject"] for r in rows}
    one_to_one = len(set(mapping.values())) == len(mapping) == len(subjects)
    return mapping, one_to_one


def load_saved_mapping(model_stamp):
    """A saved class order is used only for the same weights file."""
    try:
        data = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
        if data["model_stamp"] != model_stamp:
            return None
        return {int(k): int(v) for k, v in data["mapping"].items()}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def diagnosis_tab(model, mapping):
    panel("🩺 <b>مختبر التشخيص.</b> يشغّل النموذج على صور قاعدة البيانات ليبحث عن سبب عدم التطابق. "
          "<b>النسب هنا تشمل صور التدريب، فليست دقة اختبار للمشروع.</b>")
    if model is None or mapping is None:
        panel("⚠️ لم يتم تحميل النموذج، راجع رسالة التحميل في أعلى الصفحة.", "warn")
        return
    stamp = MODEL_PATH.stat().st_mtime
    if MAPPING_PATH.is_file() and st.button("↩️ إلغاء الترتيب المحفوظ والعودة للكشف التلقائي"):
        MAPPING_PATH.unlink()
        for key in ("diagnosis", "result"):
            st.session_state.pop(key, None)
        st.rerun()
    if st.button("🔬 ابدأ التشخيص الكامل", use_container_width=True):
        bar_widget = st.progress(0.0)
        rows, skipped = evaluate_dataset(model, bar_widget.progress)
        st.session_state["diagnosis"] = {"rows": rows, "skipped": skipped, "stamp": stamp}
    report = st.session_state.get("diagnosis")
    if not report or report["stamp"] != stamp:
        return
    rows = report["rows"]
    if not rows:
        panel("⚠️ لم تتم معالجة أي صورة. تأكد من مجلد قاعدة البيانات.", "warn")
        return

    current = agreement(rows, mapping)
    found, one_to_one = majority_mapping(rows)
    best = agreement(rows, found)
    for column, (label, value) in zip(st.columns(3), [
        ("Current agreement", f"{current:.1%}"),
        ("Images tested", len(rows)),
        ("Segmentation failed", report["skipped"]),
    ]):
        with column:
            metric(label, value)

    if one_to_one and best >= 0.8 and best - current >= 0.1:
        panel(f"🎯 <b>الأرجح أن ترتيب الفئات هو السبب.</b> يوجد ترتيب آخر، كل فئة فيه تقابل مجلداً مختلفاً، "
              f"ويرفع التوافق من {current:.0%} إلى {best:.0%}. هذا استنتاج من البيانات، "
              "فتحقق منه بمقارنته بكود التدريب.", "ok")
        table(["Class index", "Current folder", "Suggested folder"],
              [(i, mapping.get(i), found[i]) for i in sorted(found) if mapping.get(i) != found[i]])
        if st.button("✅ اعتماد الترتيب المقترح", use_container_width=True):
            MAPPING_PATH.write_text(json.dumps({"model_stamp": stamp, "mapping": found}), encoding="utf-8")
            for key in ("diagnosis", "result"):
                st.session_state.pop(key, None)
            st.rerun()
    elif current >= 0.8:
        panel("الترتيب الحالي متوافق مع أغلب الصور، فالحالات غير المطابقة على الأرجح <b>أخطاء من النموذج "
              "في صور معينة</b>. الثقة العالية لا تعني أن الجواب صحيح. راجع القائمة أدناه.", "ok")
    else:
        panel("⚠️ <b>تغيير ترتيب الفئات وحده لا يفسر المشكلة بوضوح.</b> الاحتمالات: اختلاف معالجة الصور "
              "عن كود التدريب (خصوصاً دالة فرد القزحية)، أو ملف أوزان من تجربة أخرى، أو ضعف التدريب. "
              "قارن كود التدريب بهذا التطبيق.", "warn")

    wrong = [r for r in rows if mapping.get(r["index"]) != r["subject"]]
    if wrong:
        title(f"الصور غير المطابقة: {len(wrong)}")
        wrong.sort(key=lambda r: -r["confidence"])
        table(["File", "True folder", "Predicted", "Confidence %"],
              [(r["file"], r["subject"], mapping.get(r["index"]), f'{r["confidence"]:.1f}') for r in wrong[:100]])
        output = [{**r, "predicted": mapping.get(r["index"])} for r in wrong]
        st.download_button("⬇️ تنزيل قائمة الأخطاء CSV", log_csv(output), "mismatches.csv", "text/csv")


# =====================================================================
# Real eyes, brought to life (pixels come from real dataset images)
# =====================================================================
REAL_BODY = r"""
<style>
.lab{direction:rtl;border:1px solid #303845;border-radius:36px;padding:14px;background:#17181b}
.row{display:flex;gap:8px;flex-wrap:wrap;justify-content:center;margin-bottom:10px;align-items:center}
.stage{border-radius:26px;overflow:hidden;background:#0f1013}canvas{touch-action:none;cursor:crosshair}
.strip{display:flex;gap:9px;overflow-x:auto;padding:12px 4px 4px;direction:ltr}
.strip canvas{width:108px;height:81px;flex:none;border-radius:14px;border:2px solid #333943;cursor:pointer;transition:.25s}
.strip canvas:hover{transform:translateY(-4px)}.strip canvas.on{border-color:#81C995;box-shadow:0 0 18px rgba(129,201,149,.5)}
.note{color:#8E959E;font-size:12px;text-align:center;margin-top:7px}
input[type=range]{accent-color:#8AB4F8}
</style>
<div class="lab">
<div class="row"><button data-m="live" class="on">💓 العين تنبض</button><button data-m="ball">🔮 عين مجسمة 3D</button>
<button data-m="lens">🔬 المجهر</button><button data-m="peel">🌀 القزحية تنفرد</button><button id="tint">🎨 تلوين صناعي</button><button id="play">▶ استعراض كل العيون</button></div>
<div class="row" id="lensTools" style="display:none"><button data-f="0" class="on">الأصل</button><button data-f="1">إبراز النسيج</button>
<button data-f="2">الحواف</button><button data-f="3">خريطة لونية</button><span>التكبير</span><input id="zoom" type="range" min="2" max="9" step=".5" value="4"></div>
<div class="stage"><canvas id="c"></canvas></div>
<div class="strip" id="thumbs"></div><div class="note" id="note"></div></div>
<script>
const D = __DATA__;
const H = 540, cv = document.getElementById('c'), [g, size] = setup(cv, H), $ = id => document.getElementById(id);
const load = src => new Promise(ok => { const i = new Image(); i.onload = () => ok(i); i.src = src; });
let cur = null, at = 0, mode = 'live', filter = 0, tint = false, mx = null, my = null, play = false, changed = 0, token = 0;
const NOTES = {live: 'صورة حقيقية من قاعدة البيانات. حركة البؤبؤ محاكاة بإعادة توزيع بكسلات القزحية. اقترب بالماوس من المركز ليتسع.',
 ball: 'مجسم توضيحي: القزحية من الصورة الحقيقية، أما كرة العين وبياضها فمرسومة. حرّك الماوس لتنظر إليك.',
 lens: 'صورة حقيقية. حرّك الماوس لتكبير أي منطقة. الفلاتر للمشاهدة فقط ولا تدخل إلى النموذج.',
 peel: 'بكسلات حقيقية تنتقل من الحلقة إلى شريط مستطيل ثم تعود.'};
const canvasOf = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
const TINT = [[0, 6, 8, 14], [60, 24, 48, 76], [115, 48, 112, 120], [175, 168, 150, 90], [255, 238, 246, 255]];
function colour(v) { let i = 1; while (v > TINT[i][0]) i++; const a = TINT[i - 1], b = TINT[i], f = (v - a[0]) / (b[0] - a[0]); return [1, 2, 3].map(k => lerp(a[k], b[k], f)); }

async function select(i) {
  const mine = ++token; at = (i + D.eyes.length) % D.eyes.length; const e = D.eyes[at];
  const imgs = await Promise.all(e.layers.map(load)); if (mine !== token) return;
  const w = e.w, h = e.h, base = canvasOf(w, h), b = base.getContext('2d'); b.drawImage(imgs[0], 0, 0);
  const src = b.getImageData(0, 0, w, h).data;
  /* iris patch used for the pulse: pre-computed polar coordinates */
  const M = Math.ceil(e.ri * 1.04), n = M * 2 + 1, patch = canvasOf(n, n), pg = patch.getContext('2d'), buf = pg.createImageData(n, n);
  const rad = new Float32Array(n * n), co = new Float32Array(n * n), si = new Float32Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const dx = x - M, dy = y - M, r = Math.hypot(dx, dy), k = y * n + x; rad[k] = r; co[k] = r ? dx / r : 1; si[k] = r ? dy / r : 0; }
  const sample = (x, y) => { x = Math.max(0, Math.min(w - 1.001, x)); y = Math.max(0, Math.min(h - 1.001, y)); const X = x | 0, Y = y | 0, fx = x - X, fy = y - Y, p = (Y * w + X) * 4;
    return lerp(lerp(src[p], src[p + 4], fx), lerp(src[p + w * 4], src[p + w * 4 + 4], fx), fy); };
  cur = {e, imgs, base, M, n, patch, pg, buf, rad, co, si, sample, p: e.rp};
  changed = performance.now();
  [...$('thumbs').children].forEach((c, k) => c.classList.toggle('on', k === at));
}

/* real pupil motion: stretch the real iris ring between a new pupil radius and the fixed outer radius */
function pulsePatch(p) {
  const c = cur, e = c.e, out = c.buf.data;
  for (let k = 0; k < c.rad.length; k++) {
    const r = c.rad[k], o = k * 4; if (r > e.ri * 1.02) { out[o + 3] = 0; continue; }
    let source;
    if (r < p) source = r * (e.rp / p);
    else if (r < e.ri) source = e.rp + (r - p) / (e.ri - p) * (e.ri - e.rp);
    else source = r;
    const v = c.sample(e.cx + c.co[k] * source, e.cy + c.si[k] * source);
    const col = tint && r >= p && r < e.ri ? colour(v) : [v, v, v];
    out[o] = col[0]; out[o + 1] = col[1]; out[o + 2] = col[2]; out[o + 3] = 255 * clamp((e.ri * 1.02 - r) / (e.ri * .07));
  }
  c.pg.putImageData(c.buf, 0, 0);
}

function place(w) { const e = cur.e, k = Math.min((w - 20) / e.w, (H - 20) / e.h); return {k, x: (w - e.w * k) / 2, y: (H - e.h * k) / 2}; }

function drawLive(w, t) {
  const e = cur.e, q = place(w), X = q.x + e.cx * q.k, Y = q.y + e.cy * q.k;
  const near = mx === null ? 0 : clamp(1 - Math.hypot(mx - X, my - Y) / (e.ri * q.k * 2.2));
  const goal = e.rp * (1 + .13 * Math.sin(t * 1.5) + .025 * Math.sin(t * 6.1) + .38 * near);
  cur.p = lerp(cur.p, Math.min(goal, e.ri * .72), .12);
  g.imageSmoothingEnabled = true; g.drawImage(cur.base, q.x, q.y, e.w * q.k, e.h * q.k);
  pulsePatch(cur.p); g.drawImage(cur.patch, X - cur.M * q.k, Y - cur.M * q.k, cur.n * q.k, cur.n * q.k);
  const ring = (r, color, dash, speed) => { g.save(); g.translate(X, Y); g.rotate(t * speed); g.setLineDash(dash); g.strokeStyle = color; g.lineWidth = 1.5; g.beginPath(); g.arc(0, 0, r * q.k, 0, TAU); g.stroke(); g.restore(); };
  ring(cur.p, '#81C995', [5, 7], .6); ring(e.ri * 1.12, '#8AB4F8', [60, 22, 4, 22], -.25); ring(e.ri * 1.28, '#C3A6FF', [2, 12], .14);
  const sy = q.y + ((t * .22) % 1) * e.h * q.k, gr = g.createLinearGradient(0, sy - 45, 0, sy); gr.addColorStop(0, 'rgba(129,201,149,0)'); gr.addColorStop(1, 'rgba(129,201,149,.22)');
  g.fillStyle = gr; g.fillRect(q.x, sy - 45, e.w * q.k, 45);
  g.fillStyle = 'rgba(19,19,20,.82)'; g.fillRect(q.x + 6, q.y + 6, Math.min(440, e.w * q.k - 12), 25);
  g.fillStyle = '#81C995'; g.font = '13px monospace'; g.textAlign = 'left'; g.direction = 'ltr';
  g.fillText(`FOLDER ${e.id}   PUPIL (sim) ${cur.p.toFixed(1)} px   IRIS (est.) ${e.ri} px`, q.x + 12, q.y + 22);
}

const ball = canvasOf(360, 360), bg = ball.getContext('2d'), bbuf = bg.createImageData(360, 360);
let yaw = 0, pitch = 0;
function drawBall(w, t) {
  const e = cur.e, N = 360, out = bbuf.data;
  const gy = mx === null ? Math.sin(t * .7) * .45 : Math.max(-.7, Math.min(.7, (mx - w / 2) / 380)),
        gp = my === null ? Math.cos(t * .53) * .22 : Math.max(-.5, Math.min(.5, (my - H / 2) / 330));
  yaw = lerp(yaw, gy, .08); pitch = lerp(pitch, gp, .08);
  const cyw = Math.cos(yaw), syw = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), iris = .52;
  const p = e.rp * (1 + .12 * Math.sin(t * 1.5));
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const x = (i - 180) / 176, y = (j - 180) / 176, rr = x * x + y * y, o = (j * N + i) * 4;
    if (rr > 1) { out[o + 3] = 0; continue; }
    const z = Math.sqrt(1 - rr);
    const x1 = x * cyw - z * syw, z1 = x * syw + z * cyw, y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
    const light = clamp(.28 + .72 * (-.42 * x - .5 * y + .76 * z));
    const r = Math.hypot(x1, y2);
    let col;
    if (z2 > 0 && r < iris) {
      const radius = r / iris * e.ri, source = radius < p ? radius * e.rp / p : e.rp + (radius - p) / (e.ri - p) * (e.ri - e.rp);
      const v = cur.sample(e.cx + x1 / (r || 1) * source, e.cy + y2 / (r || 1) * source);
      col = tint && radius >= p ? colour(v) : [v, v, v];
      const edge = clamp((r / iris - .88) / .12); col = col.map(c => c * (1 - .7 * edge) * (.45 + .65 * light));
    } else {
      const vein = Math.pow(Math.max(0, Math.sin(Math.atan2(y2, x1) * 23 + Math.sin(r * 19) * 2.6)), 22) * clamp((r - .62) * 2.4);
      const edge = clamp((r - iris) / .06);
      col = [218, 224, 234].map((c, n) => (c * light - vein * [48, 30, 6][n]) * (.4 + .6 * edge));
    }
    const shine = Math.pow(clamp(1 - Math.hypot(x + .3, y + .36) / .17), 1.6) * 235;
    out[o] = col[0] + shine; out[o + 1] = col[1] + shine; out[o + 2] = col[2] + shine; out[o + 3] = 255 * clamp((1 - rr) * 60);
  }
  bg.putImageData(bbuf, 0, 0);
  const d = Math.min(480, w - 20);
  g.shadowColor = 'rgba(138,180,248,.55)'; g.shadowBlur = 55; g.drawImage(ball, w / 2 - d / 2, H / 2 - d / 2, d, d); g.shadowBlur = 0;
  [[.57, .3, '#8AB4F8'], [.62, -.2, '#81C995']].forEach(o => { g.save(); g.translate(w / 2, H / 2); g.rotate(t * o[1]); g.setLineDash([110, 40, 3, 40]); g.strokeStyle = o[2]; g.globalAlpha = .55; g.beginPath(); g.arc(0, 0, d * o[0], 0, TAU); g.stroke(); g.restore(); });
}

function drawLens(w) {
  const e = cur.e, q = place(w), img = cur.imgs[filter];
  g.imageSmoothingEnabled = true; g.drawImage(img, q.x, q.y, e.w * q.k, e.h * q.k);
  const t = performance.now() / 1000;
  const x = mx === null ? q.x + (e.cx + Math.cos(t * .7) * e.ri * .65) * q.k : mx, y = my === null ? q.y + (e.cy + Math.sin(t * .7) * e.ri * .65) * q.k : my;
  const R = Math.min(135, w * .27), z = +$('zoom').value, ix = (x - q.x) / q.k, iy = (y - q.y) / q.k;
  g.save(); g.beginPath(); g.arc(x, y, R, 0, TAU); g.clip(); g.fillStyle = '#0f1013'; g.fill();
  g.imageSmoothingEnabled = false; g.translate(x, y); g.scale(q.k * z, q.k * z); g.drawImage(img, -ix, -iy); g.restore();
  g.strokeStyle = '#81C995'; g.lineWidth = 3; g.shadowColor = '#81C995'; g.shadowBlur = 20; g.beginPath(); g.arc(x, y, R, 0, TAU); g.stroke(); g.shadowBlur = 0;
  g.lineWidth = 1; g.beginPath(); [[-1, 0], [1, 0], [0, -1], [0, 1]].forEach(v => { g.moveTo(x + v[0] * R * .82, y + v[1] * R * .82); g.lineTo(x + v[0] * R, y + v[1] * R); }); g.stroke();
  g.fillStyle = '#81C995'; g.font = '12px monospace'; g.textAlign = 'center'; g.direction = 'ltr'; g.fillText(`×${z}`, x, y + R - 18);
}

function drawPeel(w, t) {
  const e = cur.e, cycle = (t % 9) / 9, f = cycle < .45 ? clamp(cycle / .38) : clamp((.9 - cycle) / .38), m = f * f * (3 - 2 * f);
  const R = Math.min(210, w * .38), sw = Math.min(w - 40, 920), cols = 220, rows = 34;
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
    const a = i / (cols - 1) * TAU, v = j / (rows - 1), sr = lerp(e.rp, e.ri, v);
    const value = cur.sample(e.cx + sr * Math.cos(a), e.cy + sr * Math.sin(a));
    const rr = lerp(R * .36, R, v), x = lerp(w / 2 + rr * Math.cos(a), (w - sw) / 2 + i / (cols - 1) * sw, m), y = lerp(H / 2 + rr * Math.sin(a), 150 + v * 240, m);
    const col = tint ? colour(value) : [value, value, value];
    g.fillStyle = `rgb(${col[0] | 0},${col[1] | 0},${col[2] | 0})`;
    const s = lerp(Math.max(2.6, rr * TAU / cols * 1.35), sw / cols + .7, m); g.fillRect(x - s / 2, y - 4, s, lerp(R * .64 / rows + 2, 240 / rows + 1.2, m));
  }
}

function frame(ms) {
  requestAnimationFrame(frame); const w = size(); if (!w || !cur) return; const t = ms / 1000;
  if (play && ms - changed > 6000) { changed = ms; select(at + 1); }
  g.fillStyle = '#0f1013'; g.fillRect(0, 0, w, H);
  const aura = g.createRadialGradient(w / 2, H / 2, 80, w / 2, H / 2, w * .6); aura.addColorStop(0, 'rgba(70,120,170,.2)'); aura.addColorStop(1, 'transparent'); g.fillStyle = aura; g.fillRect(0, 0, w, H);
  g.globalAlpha = clamp((ms - changed) / 550);
  mode === 'live' ? drawLive(w, t) : mode === 'ball' ? drawBall(w, t) : mode === 'lens' ? drawLens(w) : drawPeel(w, t);
  g.globalAlpha = 1;
}
cv.onpointermove = e => { const b = cv.getBoundingClientRect(); mx = e.clientX - b.left; my = e.clientY - b.top; };
cv.onpointerleave = () => mx = my = null;
const setMode = m => { mode = m; document.querySelectorAll('[data-m]').forEach(x => x.classList.toggle('on', x.dataset.m === m)); $('lensTools').style.display = m === 'lens' ? 'flex' : 'none'; $('note').textContent = NOTES[m]; };
document.querySelectorAll('[data-m]').forEach(b => b.onclick = () => setMode(b.dataset.m));
document.querySelectorAll('[data-f]').forEach(b => b.onclick = () => { filter = +b.dataset.f; document.querySelectorAll('[data-f]').forEach(x => x.classList.toggle('on', x === b)); });
$('tint').onclick = () => { tint = !tint; $('tint').classList.toggle('on', tint); };
$('play').onclick = () => { play = !play; changed = performance.now(); $('play').classList.toggle('on', play); };
D.eyes.forEach(async (e, i) => { const c = canvasOf(216, 162); c.onclick = () => select(i); $('thumbs').appendChild(c); const img = await load(e.layers[0]); c.getContext('2d').drawImage(img, 0, 0, 216, 162); if (i === at) c.classList.add('on'); });
setMode('live'); select(0); requestAnimationFrame(frame);
</script>"""


def real_eye_entry(path, subject):
    """Package one real dataset image with its view filters, or None."""
    gray = decode_gray(Path(path).read_bytes())
    result = None if gray is None else preprocess(gray)
    if result is None:
        return None
    enhanced = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    edges = cv2.Canny(cv2.GaussianBlur(enhanced, (5, 5), 0), 40, 110)
    layers = [gray, enhanced, edges, cv2.applyColorMap(enhanced, cv2.COLORMAP_OCEAN)]
    height, width = gray.shape
    return {"id": subject, "w": width, "h": height, "cx": result["cx"], "cy": result["cy"],
            "rp": result["r_pupil"], "ri": result["r_iris"], "layers": [png_uri(i) for i in layers]}


def pick_real_eyes(count=10):
    """Random real eyes, one per subject."""
    by_subject = {}
    for subject, path in list_dataset_images():
        by_subject.setdefault(subject, []).append(path)
    subjects = random.sample(list(by_subject), len(by_subject))
    eyes = []
    for subject in subjects:
        entry = real_eye_entry(random.choice(by_subject[subject]), subject)
        if entry:
            eyes.append(entry)
        if len(eyes) == count:
            break
    return eyes


def real_eyes_html(eyes):
    return scene_html(REAL_BODY.replace("__DATA__", js_data({"eyes": eyes})))


def real_eyes_tab():
    if st.button("🔄 اجلب عيوناً حقيقية أخرى", use_container_width=True):
        st.session_state.pop("real_eyes", None)
    if not st.session_state.get("real_eyes"):
        with st.spinner("جارِ إيقاظ العيون..."):
            st.session_state["real_eyes"] = pick_real_eyes()
    if not st.session_state["real_eyes"]:
        panel("⚠️ لم يتم العثور على صور صالحة داخل مجلد MMU-Iris-Database.", "warn")
        return
    render_scene(real_eyes_html(st.session_state["real_eyes"]), 800)


# =====================================================================
# Stress arena: how much damage can the pipeline survive?
# =====================================================================
ATTACKS = {
    "blur": ("🌫️ تغبيش (حركة أو تركيز)", [0, .8, 1.4, 2.0, 2.8, 3.8, 5.0], "sigma"),
    "noise": ("📺 ضوضاء المستشعر", [0, 5, 10, 18, 28, 40, 55], "std"),
    "dark": ("🌙 إضاءة خافتة", [0, 10, 20, 30, 40, 50, 60], "% darker"),
    "bright": ("☀️ إضاءة زائدة", [0, 10, 20, 35, 50, 70, 90], "% brighter"),
    "lid": ("😑 جفن يغطي العين", [0, 10, 20, 30, 40, 50, 60], "% of iris height"),
    "tilt": ("🔄 ميلان الرأس", [0, 2, 4, 7, 10, 15, 22], "degrees"),
    "pixel": ("🧩 دقة منخفضة", [1, 1.3, 1.7, 2.2, 3, 4, 5.5], "x downscale"),
}


def attack_image(gray, kind, value, circles):
    """Return a damaged copy of the image. The original is never modified."""
    cx, cy, _, r_iris = circles
    height, width = gray.shape
    if kind == "blur":
        return cv2.GaussianBlur(gray, (0, 0), value) if value > 0 else gray.copy()
    if kind == "noise":
        noise = np.random.default_rng(42).normal(0, value, gray.shape)  # repeatable
        return np.clip(gray + noise, 0, 255).astype(np.uint8)
    if kind in ("dark", "bright"):
        factor = 1 - value / 100 if kind == "dark" else 1 + value / 100
        return np.clip(gray * factor, 0, 255).astype(np.uint8)
    if kind == "lid":
        damaged = gray.copy()
        if value > 0:
            edge = int(np.clip(cy - r_iris + 2 * r_iris * value / 100, 0, height))
            damaged[:edge] = int(np.percentile(gray, 70))  # skin-like flat tone
        return damaged
    if kind == "tilt":
        matrix = cv2.getRotationMatrix2D((float(cx), float(cy)), value, 1.0)
        return cv2.warpAffine(gray, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)
    small = cv2.resize(gray, (max(1, int(width / value)), max(1, int(height / value))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def stress_test(model, mapping, gray, kind, circles, expected):
    """Run every level of one attack through the complete pipeline."""
    steps = []
    for level, value in enumerate(ATTACKS[kind][1]):
        damaged = attack_image(gray, kind, value, circles)
        result = preprocess(damaged)
        step = {"level": level, "value": value, "image": damaged, "predicted": None,
                "confidence": 0.0, "held": False, "found": result is not None}
        if result is not None:
            step["predicted"], step["confidence"] = predict(model, result["tensor"], mapping)[0]
            step["held"] = step["predicted"] == expected
            step["image"] = result["overlay"]
        steps.append(step)
    return steps


def survived_levels(steps):
    """Number of consecutive damage levels survived (the clean level is excluded)."""
    count = 0
    for step in steps[1:]:
        if not step["held"]:
            break
        count += 1
    return count


ARENA_BODY = r"""
<style>.box{border:1px solid #303845;border-radius:34px;overflow:hidden;background:#101114;direction:rtl}
.ctl{display:flex;gap:10px;align-items:center;padding:12px 18px}.ctl input{flex:1;accent-color:#8AB4F8;direction:ltr}</style>
<div class="box"><canvas id="c"></canvas><div class="ctl"><button id="play" class="on">⏸ إيقاف</button><span>سليمة</span>
<input id="lv" type="range" min="0" max="6" value="0"><span>أقصى تخريب</span></div></div>
<script>
const D = __DATA__;
const cv = document.getElementById('c'), [g, size] = setup(cv, 520), $ = id => document.getElementById(id);
const pics = D.steps.map(s => { const i = new Image(); i.src = s.image; return i; });
let at = 0, playing = true, since = 0, changed = 0, shown = 0;
$('play').onclick = () => { playing = !playing; $('play').textContent = playing ? '⏸ إيقاف' : '▶ تشغيل'; $('play').classList.toggle('on', playing); };
$('lv').oninput = e => { at = +e.target.value; changed = performance.now(); if (playing) $('play').click(); };
function frame(ms) {
  requestAnimationFrame(frame); const w = size(); if (!w) return;
  if (playing && ms - since > 1900) { since = changed = ms; at = (at + 1) % D.steps.length; $('lv').value = at; }
  const s = D.steps[at], color = s.held ? '#81C995' : '#FDD663', narrow = w < 700;
  g.fillStyle = '#101114'; g.fillRect(0, 0, w, 520);
  const iw = narrow ? w - 30 : w * .56, ih = iw * .75 > 330 ? 330 : iw * .75, im = pics[at], x = narrow ? 15 : w - iw - 18;
  if (im.complete && im.width) { const k = Math.min(iw / im.width, ih / im.height), dw = im.width * k, dh = im.height * k, ix = x + (iw - dw) / 2;
    g.drawImage(im, ix, 14, dw, dh); g.strokeStyle = color; g.lineWidth = 3; g.shadowColor = color; g.shadowBlur = 22; g.strokeRect(ix, 14, dw, dh); g.shadowBlur = 0;
    const glitch = Math.max(0, 1 - (ms - changed) / 350);
    for (let i = 0; i < 9 * glitch; i++) { const sy = Math.random() * dh, sh = 3 + Math.random() * 9; g.drawImage(im, 0, sy / k, im.width, sh / k, ix + (Math.random() - .5) * 35 * glitch, 14 + sy, dw, sh); } }
  const gx = narrow ? w / 2 : (w - iw - 18) / 2, gy = narrow ? 408 : 178, R = narrow ? 50 : 92;
  shown = lerp(shown, s.confidence, .1);
  g.lineWidth = narrow ? 8 : 13; g.strokeStyle = '#2d2f33'; g.beginPath(); g.arc(gx, gy, R, 0, TAU); g.stroke();
  g.strokeStyle = color; g.beginPath(); g.arc(gx, gy, R, -TAU / 4, -TAU / 4 + TAU * shown / 100); g.stroke();
  g.textAlign = 'center'; g.direction = 'ltr'; g.fillStyle = color; g.font = `bold ${narrow ? 19 : 31}px sans-serif`; g.fillText(s.found ? shown.toFixed(1) + '%' : '—', gx, gy + 4);
  g.fillStyle = '#E6E8EB'; g.font = '13px sans-serif'; g.fillText(s.found ? 'ID ' + s.predicted : 'NO PUPIL', gx, gy + 28);
  g.direction = 'rtl'; g.fillStyle = color; g.font = `bold ${narrow ? 14 : 20}px Tahoma`;
  const verdict = !s.found ? 'ضاع البؤبؤ' : s.held ? 'النموذج صامد' : 'انخدع النموذج';
  if (!narrow) g.fillText(verdict, gx, 318); else g.fillText(verdict, w / 2, 328);
  const y0 = narrow ? 0 : 372;
  if (!narrow) { const left = 40, span = w - 80; g.fillStyle = '#8E959E'; g.font = '12px sans-serif'; g.direction = 'ltr'; g.fillText('confidence per damage level   (green: held, amber: failed)', w / 2, y0);
    D.steps.forEach((q, i) => { const bx = left + span * (i + .5) / D.steps.length, hh = Math.max(4, q.confidence * 1.0);
      g.fillStyle = q.held ? '#81C995' : '#FDD663'; g.globalAlpha = i === at ? 1 : .42; g.fillRect(bx - 23, 500 - hh, 46, hh); g.globalAlpha = 1;
      g.fillStyle = '#E6E8EB'; g.fillText(`${q.value}`, bx, 515); g.fillText(q.found ? 'ID ' + q.predicted : '—', bx, 492 - hh); }); }
}
requestAnimationFrame(frame);
</script>"""


def arena_html(steps):
    data = []
    for step in steps:
        image = step["image"]
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        data.append({**step, "image": png_uri(image), "value": float(step["value"]),
                     "predicted": step["predicted"] if step["predicted"] is not None else "—"})
    return scene_html(ARENA_BODY.replace("__DATA__", js_data({"steps": data})))


def arena_tab(model, mapping):
    panel("⚡ <b>ساحة التحدي.</b> نخرّب نسخة من صورة العين تدريجياً ونمررها بكل مراحل النظام، "
          "لنكشف <b>متى يصمد ومتى يفشل</b>. الصورة الأصلية لا تتغير.")
    if model is None:
        panel("⚠️ ساحة التحدي تحتاج نموذجاً محمّلاً.", "warn")
        return
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🎲 اختر عيناً للتحدي", use_container_width=True):
            images = list_dataset_images()
            if images:
                subject, path = random.choice(images)
                st.session_state["arena_eye"] = (subject, str(path))
                st.session_state.pop("arena_report", None)
            else:
                panel("⚠️ لا توجد صور في قاعدة البيانات.", "warn")
    eye = st.session_state.get("arena_eye")
    if not eye or not Path(eye[1]).is_file():
        panel("اختر عيناً لتبدأ المعركة.")
        return
    subject, path = eye
    gray = decode_gray(Path(path).read_bytes())
    circles = None if gray is None else detect_pupil(gray)
    clean = None if gray is None else preprocess(gray)
    if circles is None or clean is None:
        panel("⚠️ تعذرت معالجة هذه العين، اختر غيرها.", "warn")
        return
    first_guess = predict(model, clean["tensor"], mapping)[0][0]
    st.caption(f"Eye folder: {subject} | Clean prediction: {first_guess} | {Path(path).name}")
    if first_guess != subject:
        panel("⚠️ النموذج يخطئ في هذه العين <b>قبل أي تخريب</b>. اختر عيناً أخرى لقياس المتانة، "
              "أو افتح صفحة التشخيص.", "warn")
        return
    with c2:
        kind = st.selectbox("نوع الهجوم", list(ATTACKS), format_func=lambda k: ATTACKS[k][0],
                            key="attack_kind")
    steps = stress_test(model, mapping, gray, kind, circles, subject)
    render_scene(arena_html(steps), 592)
    st.caption(f"Bar labels are the damage value in: {ATTACKS[kind][2]}")

    if st.button("🏟️ المعركة الشاملة: جرّب كل الهجمات", use_container_width=True):
        with st.spinner("المعركة جارية..."):
            scores = {k: survived_levels(stress_test(model, mapping, gray, k, circles, subject))
                      for k in ATTACKS}
        st.session_state["arena_report"] = (path, scores)
    report = st.session_state.get("arena_report")
    if report and report[0] == path:
        title("تقرير الصمود لهذه العين")
        rows = "".join(bar(ATTACKS[k][0], 100 * v / 6, f"{v} / 6") for k, v in
                       sorted(report[1].items(), key=lambda item: item[1]))
        markup(f'<div class="box rtl">{rows}</div>')
        weakest = min(report[1], key=report[1].get)
        if report[1][weakest] < 6:
            panel(f"🎯 أضعف نقطة في هذه التجربة: <b>{ATTACKS[weakest][0]}</b>.", "warn")
        else:
            panel("🛡️ صمدت هذه العين أمام كل المستويات المجرّبة.", "ok")
        st.caption("One image only. Levels are not comparable across attack types, and this is not "
                   "a measure of overall accuracy or anti-spoofing security.")


# =====================================================================
# Detective game: which eye does this iris strip belong to?
# =====================================================================
GAME_BODY = r"""
<style>.game{direction:rtl;border:1px solid #303845;border-radius:36px;padding:20px;height:700px;background:radial-gradient(circle at 50% 0,#202c42,#131314 65%);position:relative;overflow:hidden}
.top{display:flex;justify-content:space-between;gap:10px;font-size:17px}.top b{color:#81C995}
h2{text-align:center;margin:14px 0 8px;font-size:22px}
.target{position:relative;max-width:720px;margin:auto;border:2px solid #8AB4F8;border-radius:16px;overflow:hidden;box-shadow:0 0 35px rgba(138,180,248,.3)}
.target img{display:block;width:100%;height:150px;image-rendering:pixelated}
.target i{position:absolute;top:0;bottom:0;width:3px;background:#81C995;box-shadow:0 0 15px 5px rgba(129,201,149,.6);animation:go 2.8s linear infinite alternate}
@keyframes go{from{left:0}to{left:99.5%}}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:20px}@media(max-width:700px){.grid{grid-template-columns:1fr 1fr}}
.opt{padding:6px;border-radius:20px;border:2px solid #333943;background:#1E1F20;cursor:pointer;transition:.3s;position:relative}
.opt:hover{transform:translateY(-6px) scale(1.03);border-color:#8AB4F8}.opt img{display:block;width:100%;border-radius:14px}
.opt.right{border-color:#81C995;box-shadow:0 0 28px rgba(129,201,149,.65)}.opt.miss{border-color:#FDD663}.opt.dim{opacity:.35}
#say{text-align:center;min-height:52px;margin:14px 0 4px;font-size:18px;line-height:1.6}
.foot{text-align:center}.spark{position:absolute;width:7px;height:7px;border-radius:50%;pointer-events:none;animation:fly 1s ease-out forwards}
@keyframes fly{to{transform:translate(var(--x),var(--y));opacity:0}}
</style>
<div class="game" id="game"><div class="top"><span>الجولة <b id="round" dir="ltr"></b></span><span>النقاط <b id="score">0</b></span><span>🔥 المتتالية <b id="streak">0</b></span></div>
<h2>🕵️ لأي عين تعود هذه البصمة المفرودة؟</h2><div class="target"><img id="strip" alt="strip"><i></i></div>
<div class="grid" id="grid"></div><div id="say"></div><div class="foot"><button id="next" class="on" style="display:none">الجولة التالية ←</button></div></div>
<script>
const D = __DATA__, $ = id => document.getElementById(id);
let at = 0, score = 0, streak = 0, right = 0, done = false;
function draw() {
  const q = D.rounds[at]; done = false; $('strip').src = q.strip; $('grid').innerHTML = ''; $('say').textContent = 'تأمل النسيج جيداً: الشريط يبدأ من يمين البؤبؤ ويدور مع عقارب الساعة.';
  $('round').textContent = `${at + 1} / ${D.rounds.length}`; $('next').style.display = 'none';
  q.options.forEach((src, i) => { const d = document.createElement('div'); d.className = 'opt'; d.innerHTML = `<img src="${src}" alt="eye">`; d.onclick = () => answer(i, d); $('grid').appendChild(d); });
}
function sparks(el) { const a = el.getBoundingClientRect(), b = $('game').getBoundingClientRect();
  for (let i = 0; i < 36; i++) { const s = document.createElement('i'), q = i / 36 * 6.283, r = 70 + Math.random() * 110; s.className = 'spark';
    s.style.cssText = `left:${a.left - b.left + a.width / 2}px;top:${a.top - b.top + a.height / 2}px;background:${i % 2 ? '#81C995' : '#8AB4F8'};--x:${Math.cos(q) * r}px;--y:${Math.sin(q) * r}px`;
    $('game').appendChild(s); setTimeout(() => s.remove(), 1100); } }
function answer(i, el) {
  if (done) return; done = true; const q = D.rounds[at], ok = i === q.answer;
  [...$('grid').children].forEach((d, k) => d.classList.add(k === q.answer ? 'right' : k === i ? 'miss' : 'dim'));
  if (ok) { right++; streak++; score += 100 + (streak - 1) * 25; sparks(el); } else streak = 0;
  $('score').textContent = score; $('streak').textContent = streak;
  const model = q.model === null ? '' : q.model ? ' · النموذج تعرّف على صاحب هذه الصورة ✓' : ' · أما النموذج فأخطأ في هذه الصورة';
  $('say').textContent = (ok ? '🎉 عين المحقق! إجابة صحيحة' : 'البصمة تعود للعين المحاطة بالأخضر') + model;
  $('next').style.display = 'inline-block'; $('next').textContent = at + 1 < D.rounds.length ? 'الجولة التالية ←' : 'النتيجة النهائية 🏁';
}
$('next').onclick = () => { if (at + 1 < D.rounds.length) { at++; draw(); return; }
  if ($('next').textContent.startsWith('↻')) { at = score = streak = right = 0; $('score').textContent = 0; $('streak').textContent = 0; draw(); return; }
  $('say').textContent = `🏆 أجبت ${right} من ${D.rounds.length} بشكل صحيح، ومجموع نقاطك ${score}. قارنت أنت بين 4 خيارات، أما النموذج فيختار من كل الفئات المدربة.`; $('next').textContent = '↻ العب من جديد'; };
draw();
</script>"""


def build_game(model, mapping, rounds=6):
    """Each round: the strip of one real image and four eyes from different people."""
    pool = []
    by_subject = {}
    for subject, path in list_dataset_images():
        by_subject.setdefault(subject, []).append(path)
    for subject in random.sample(list(by_subject), len(by_subject)):
        path = random.choice(by_subject[subject])
        gray = decode_gray(path.read_bytes())
        result = None if gray is None else preprocess(gray)
        if result:
            pool.append((subject, result, png_uri(gray)))
        if len(pool) >= max(12, rounds * 2):
            break
    if len(pool) < 4:
        return []
    game = []
    for subject, result, eye in random.sample(pool, min(rounds, len(pool))):
        others = random.sample([p for p in pool if p[0] != subject], 3)
        options = [eye] + [p[2] for p in others]
        order = random.sample(range(4), 4)
        guess = None
        if model is not None:
            guess = predict(model, result["tensor"], mapping)[0][0] == subject
        game.append({"strip": png_uri(result["strip"]), "options": [options[i] for i in order],
                     "answer": order.index(0), "model": guess})
    return game


def game_tab(model, mapping):
    if st.button("🎮 لعبة جديدة", use_container_width=True):
        st.session_state.pop("game", None)
    if not st.session_state.get("game"):
        with st.spinner("جارِ تجهيز الأدلة..."):
            st.session_state["game"] = build_game(model, mapping)
    if not st.session_state["game"]:
        panel("⚠️ تحتاج اللعبة إلى صور صالحة لأربعة أشخاص على الأقل في قاعدة البيانات.", "warn")
        return
    render_scene(scene_html(GAME_BODY.replace("__DATA__", js_data({"rounds": st.session_state["game"]}))), 706)


# =====================================================================
# Tabs
# =====================================================================
def verification_tab(model, mapping):
    if model is None:
        panel("⚠️ الفحص غير متاح لأن النموذج لم يُحمَّل.", "warn")
        return

    threshold = st.number_input("🎚️ حد الثقة المطلوب (%)", 50, 99, int(CONFIDENCE_THRESHOLD), 1)
    upload_col, random_col = st.columns(2)
    with upload_col, st.container(key="upload_zone"):
        st.markdown("#### 📤 Manual Upload")
        uploaded = st.file_uploader("ارفع صورة العين", type=["bmp", "png", "jpg", "jpeg"])
        # A new or removed file clears the old result, avoiding stale identities
        file_key = (uploaded.name, uploaded.size, getattr(uploaded, "file_id", None)) if uploaded else None
        if file_key != st.session_state.get("file_key"):
            st.session_state["file_key"] = file_key
            st.session_state.pop("result", None)
        submit = st.button("Submit / فحص الهوية", use_container_width=True, disabled=uploaded is None)
    with random_col, st.container(key="random_zone"):
        st.markdown("#### 🎲 Random Quick Test")
        panel("اختيار صورة <b>.bmp</b> عشوائية من قاعدة بيانات MMU وفحصها مباشرة.")
        draw = st.button("سحب وفحص عينة عشوائية", use_container_width=True)

    if submit and uploaded is not None:
        st.session_state.pop("result", None)
        result = analyze(model, mapping, decode_gray(uploaded.getvalue()),
                         uploaded.name, threshold)
        if result:
            st.session_state["result"] = result

    if draw:
        st.session_state.pop("result", None)
        images = list_dataset_images()
        if not images:
            panel("⚠️ لم يتم العثور على صور .bmp داخل مجلد MMU-Iris-Database.", "warn")
        else:
            true_id, path = random.choice(images)
            result = analyze(model, mapping, decode_gray(path.read_bytes()),
                             path.relative_to(BASE_DIR).as_posix(),
                             threshold, true_id)
            if result:
                st.session_state["result"] = result

    if "result" in st.session_state:
        st.divider()
        show_result(st.session_state["result"], threshold)
        st.caption("Closed-set demo: the model always picks one of its trained classes. "
                   "Softmax confidence does not prove the person is enrolled. "
                   "Random samples may include training images and do not measure test accuracy.")


def nir_tab():
    panel(
        "<h3>📷 ماسح القزحية بالأشعة تحت الحمراء القريبة</h3>"
        "<p>تم تعطيل كاميرا الحاسوب المحمول (RGB) عمداً، لأن التعرف على القزحية في هذا النظام "
        "يتطلب مستشعراً مخصصاً للأشعة تحت الحمراء القريبة <b>(NIR 700–900 nm)</b> مع إضاءة مناسبة.</p>"
        "<p>الأشعة القريبة تُظهر نسيج القزحية بوضوح، خصوصاً في العيون الداكنة، "
        "وتقلل تأثير انعكاسات الضوء المرئي.</p>"
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        metric("Spectral Range", "700–900 nm")
    with c2:
        metric("RGB Webcam", "Disabled")
    with c3:
        metric("Integration", "Pending")
    if st.button("Check NIR Sensor", use_container_width=True):
        panel("🔌 <b>محاكاة:</b> لا يوجد مستشعر NIR مربوط. هذه الواجهة مخصصة للربط المستقبلي "
              "بالعتاد، ولم يتم فحص أي جهاز فعلي.", "warn")


def database_tab():
    st.markdown("#### 🗂️ Add / Update Profile")
    if "flash" in st.session_state:
        panel(st.session_state.pop("flash"), "ok")

    iris_id = st.selectbox("Iris ID", range(1, TOTAL_IDS + 1))
    current = get_profile(iris_id) or {}
    status_value = current.get("status", STATUS_OPTIONS[0])
    options = STATUS_OPTIONS if status_value in STATUS_OPTIONS else STATUS_OPTIONS + [status_value]

    # Keys include the ID so fields refresh when another ID is selected
    with st.form(f"profile_form_{iris_id}"):
        c1, c2 = st.columns(2)
        with c1:
            full_name = st.text_input("الاسم الكامل", current.get("full_name", ""), key=f"name_{iris_id}")
            role = st.text_input("الصفة", current.get("role", ""), key=f"role_{iris_id}")
        with c2:
            department = st.text_input("القسم", current.get("department", ""), key=f"dept_{iris_id}")
            status = st.selectbox("الحالة", options, index=options.index(status_value),
                                  key=f"status_{iris_id}")
        achievement = st.text_area("الإنجاز", current.get("achievement", ""), key=f"ach_{iris_id}")
        saved = st.form_submit_button("💾 حفظ الملف الشخصي", use_container_width=True)

    if saved:
        if not full_name.strip():
            panel("⚠️ الاسم الكامل مطلوب.", "warn")
        else:
            save_profile(iris_id, full_name.strip(), role.strip(), department.strip(),
                         status, achievement.strip())
            st.session_state["flash"] = f"✅ تم حفظ الملف رقم {iris_id} بنجاح."
            st.rerun()

    st.markdown("#### 📋 Registered Profiles")
    table(["الرقم", "الاسم", "الصفة", "القسم", "الحالة", "الإنجاز"],
          [row.values() for row in get_all_profiles()])
    st.caption("البيانات الأولية وهمية لأغراض العرض فقط.")


def gallery_tab():
    title("معرض الإنجازات")
    profiles = get_all_profiles()
    c1, c2 = st.columns([2, 1])
    with c1:
        query = st.text_input("🔎 ابحث بالاسم أو الإنجاز", key="search").strip()
    with c2:
        departments = sorted({p["department"] for p in profiles if p["department"]})
        department = st.selectbox("القسم", ["كل الأقسام"] + departments, key="filter")
    matches = [
        p for p in profiles
        if query in f'{p["full_name"]} {p["achievement"]}'
        and department in ("كل الأقسام", p["department"])
    ]
    if not matches:
        panel("لا توجد نتائج مطابقة.", "warn")
        return
    st.caption(f"{len(matches)} / {len(profiles)}")
    markup('<div class="gallery">' + "".join(
        f'<div class="tile"><span class="num">IRIS #{p["iris_id"]:02d}</span><b>{esc(p["full_name"])}</b>'
        f'<small>{esc(p["role"])} · {esc(p["department"])}</small><p>🏅 {esc(p["achievement"])}</p></div>'
        for p in matches
    ) + "</div>")


def log_csv(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        # Prefix formula-like text so spreadsheet apps do not execute it
        writer.writerow({
            k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
            for k, v in row.items()
        })
    return output.getvalue().encode("utf-8-sig")


def command_center_tab():
    title("مركز القيادة: سجل وإحصائيات الفحص")
    st.button("🔄 تحديث الإحصائيات")
    logs = get_log()
    if not logs:
        panel("لا توجد عمليات فحص بعد. نفّذ فحصاً من غرفة الفحص.")
        return
    outcomes, departments = {}, {}
    for row in logs:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
    for profile in get_all_profiles():
        name = profile["department"] or "—"
        departments[name] = departments.get(name, 0) + 1

    def bars(counts, total):
        return "".join(bar(esc(k), 100 * v / total, v) for k, v in
                       sorted(counts.items(), key=lambda item: -item[1]))

    average = sum(row["confidence"] for row in logs) / len(logs)
    markup(
        f'<div class="bento"><div class="box rtl"><h4>نتائج الفحوصات</h4>{bars(outcomes, len(logs))}</div>'
        f'<div class="box rtl"><h4>توزيع الأقسام</h4>{bars(departments, sum(departments.values()))}</div>'
        '<div class="box"><h4>Average Confidence</h4>'
        f'<div class="gauge" style="--p:{average:.2f};--tone:#8AB4F8"><div><b>{average:.1f}%</b>'
        f"<span>{len(logs)} scans</span></div></div></div></div>"
    )
    title("آخر العمليات")
    table(["#", "الوقت", "المصدر", "ID", "الثقة %", "النتيجة"],
          [row.values() for row in logs[:50]])
    st.download_button("⬇️ تصدير السجل الكامل CSV", log_csv(logs), "iris_scan_log.csv",
                       "text/csv", use_container_width=True)


# =====================================================================
# Main
# =====================================================================
def main():
    st.set_page_config(page_title="Iris Biometric Portal", page_icon="👁️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(LIVING_CSS, unsafe_allow_html=True)
    page = navigation()

    try:
        init_db()
    except sqlite3.Error as error:
        panel(f"⚠️ تعذر فتح قاعدة البيانات: {esc(error)}", "warn")
        st.stop()

    model, mapping = None, None
    loaded_model = None  # kept for diagnosis even if verification is disabled
    if not MODEL_PATH.is_file():
        panel("⚠️ ملف الأوزان <b>iris_cnn_model.pth</b> غير موجود بجانب ملف التطبيق.", "warn")
    else:
        try:
            stamp = MODEL_PATH.stat().st_mtime
            model, num_classes = load_model(str(MODEL_PATH), stamp)
            loaded_model = model
            saved = load_saved_mapping(stamp)
            if saved:
                mapping = saved
                st.caption(f"Model ready · {num_classes} classes · class order saved from diagnosis")
            else:
                dataset_stamp = len(list_dataset_images())
                mapping_name, score = detect_mapping(model, num_classes, stamp, dataset_stamp)
                mapping = candidate_mappings(num_classes)[mapping_name]
                if score is None:
                    panel(f"⚠️ تعذر التحقق من ترتيب الفئات لعدم توفر عينات. المفترض: {mapping_name}.", "warn")
                elif score < 0.5:
                    panel(f"⚠️ توافق النموذج مع عينات قاعدة البيانات منخفض ({score:.0%}). "
                          "تأكد أن المعالجة وترتيب الفئات يطابقان كود التدريب. "
                          "تم إيقاف الفحص لتجنب عرض هوية خاطئة.", "warn")
                    model = None
                else:
                    st.caption(f"Model ready · {num_classes} classes · {mapping_name} · "
                               f"sample agreement {score:.0%}")
        except Exception as error:  # show a readable message in place of a traceback
            model = None
            panel(f"⚠️ تعذر تحميل النموذج أو تجهيزه: {esc(error)}", "warn")

    if page != "verify":
        # the uploader is not drawn on other pages; keep the last scan result
        st.session_state.pop("file_key", None)

    if page == "home":
        render_scene(scene_html(HOME_BODY), 746)
        st.button("⚡ ادخل غرفة الفحص", key="enter", on_click=go_to, args=("verify",),
                  use_container_width=True)
    else:
        page_head(page)

    if page == "verify":
        verification_tab(model, mapping)
    elif page == "brain":
        brain_tab()
    elif page == "eye":
        title("اضغط على أي جزء وتعمّق")
        render_scene(scene_html(LAB_BODY), 790)
        title("أعمق: طبقات القزحية ورحلة الغوص")
        render_scene(scene_html(DEPTH_BODY), 760)
    elif page == "real":
        real_eyes_tab()
    elif page == "diagnosis":
        diagnosis_tab(loaded_model, mapping)
    elif page == "arena":
        arena_tab(model, mapping)
    elif page == "game":
        game_tab(model, mapping)
    elif page == "galaxy":
        render_scene(galaxy_html(st.session_state.get("result")), 690)
    elif page == "compare":
        compare_tab()
    elif page == "present":
        render_scene(scene_html(PRESENT_BODY), 646)
        st.caption("اضغط داخل العرض ثم استخدم الأسهم أو المسافة للتنقل.")
    elif page == "nir":
        nir_tab()
    elif page == "db":
        database_tab()
    elif page == "gallery":
        gallery_tab()
    elif page == "center":
        command_center_tab()
    if page == "home":
        markup(ribbon_html(len(get_all_profiles()), get_log(), model is not None))


if __name__ == "__main__":
    main()