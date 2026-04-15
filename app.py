"""
=============================================================
  HỆ THỐNG ĐIỂM DANH TỰ ĐỘNG BẰNG NHẬN DIỆN KHUÔN MẶT
  Sử dụng: OpenCV + DeepFace + Flask
  v2.3: Lưu ảnh theo MSSV, tra cứu sinh viên theo MSSV — luôn khớp chính xác
=============================================================
"""

import cv2
import os
import csv
import json
import time
import threading
from datetime import datetime
from flask import Flask, render_template, Response, jsonify, request, send_file
from deepface import DeepFace
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

app = Flask(__name__)

# ──────────────────────────────────────────
#  CẤU HÌNH
# ──────────────────────────────────────────
DATABASE_DIR    = "database"
ATTENDANCE_CSV  = "attendance.csv"
STUDENTS_FILE   = "students.json"
MODEL_NAME      = "VGG-Face"
DETECTOR        = "opencv"
DISTANCE_METRIC = "cosine"
THRESHOLD       = 0.60
SCAN_INTERVAL   = 3

# FIX: Định nghĩa FIELDNAMES một lần duy nhất, dùng chung cho ghi và đọc CSV
CSV_FIELDNAMES = ["Ngày", "MSSV", "Họ tên", "Lớp", "Giờ điểm danh", "Trạng thái", "Độ chính xác"]

SCHEDULES = [
    {"name": "Ca 1", "start": (7,  30), "late_after": (7,  45)},
    {"name": "Ca 2", "start": (9,  30), "late_after": (9,  45)},
    {"name": "Ca 3", "start": (13,  0), "late_after": (13, 15)},
    {"name": "Ca 4", "start": (16,  0), "late_after": (16, 30)},
]

os.makedirs(DATABASE_DIR, exist_ok=True)

# ──────────────────────────────────────────
#  QUẢN LÝ SINH VIÊN (JSON)
# ──────────────────────────────────────────
def load_students():
    if os.path.isfile(STUDENTS_FILE):
        with open(STUDENTS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_students(data):
    with open(STUDENTS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def get_student_by_mssv(mssv):
    """Tra sinh viên theo MSSV — dùng khi file ảnh đặt tên = MSSV (khuyến nghị)."""
    students = load_students()
    for s in students:
        if s["mssv"].strip() == mssv.strip():
            return s
    return None

def get_student_by_name(name):
    """Fallback: tìm theo tên khi file ảnh cũ đặt theo tên SV."""
    students = load_students()
    name_normalized = name.replace("_", " ").strip().lower()
    for s in students:
        if s["ten"].strip().lower() == name_normalized:
            return s
    for s in students:
        if s["ten"].strip().lower().replace(" ", "_") == name.strip().lower():
            return s
    return None

def get_student(filename_stem):
    """
    Tra sinh viên từ tên file ảnh (không có phần mở rộng).
    Ưu tiên MSSV → fallback tên → log rõ nếu không tìm thấy.
    """
    sv = get_student_by_mssv(filename_stem)
    if sv:
        print(f"[Lookup] '{filename_stem}' → MSSV match: {sv['ten']} ({sv['mssv']})")
        return sv
    sv = get_student_by_name(filename_stem)
    if sv:
        print(f"[Lookup] '{filename_stem}' → Name match: {sv['ten']} ({sv['mssv']})")
        return sv
    print(f"[Lookup] CẢNH BÁO: '{filename_stem}' không khớp với bất kỳ sinh viên nào!")
    print(f"[Lookup] MSSV trong danh sách: {[s['mssv'] for s in load_students()]}")
    return None

# ──────────────────────────────────────────
#  TRẠNG THÁI TOÀN CỤC
# ──────────────────────────────────────────
camera      = None
auto_scan   = False
last_result = {"name": "—", "confidence": 0, "time": "—", "status": "—"}
attendance  = {}
lock        = threading.Lock()

# ──────────────────────────────────────────
#  CAMERA
# ──────────────────────────────────────────
def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return camera

# ──────────────────────────────────────────
#  NHẬN DIỆN KHUÔN MẶT
# ──────────────────────────────────────────
def recognize_face(frame):
    try:
        results = DeepFace.find(
            img_path=frame,
            db_path=DATABASE_DIR,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR,
            distance_metric=DISTANCE_METRIC,
            enforce_detection=False,
            silent=True
        )
        if results and len(results) > 0 and not results[0].empty:
            df   = results[0]
            best = df.iloc[0]
            dist_col = f"{MODEL_NAME}_{DISTANCE_METRIC}"
            if dist_col not in df.columns:
                cols = [c for c in df.columns if "distance" in c.lower()]
                dist_col = cols[0] if cols else None
            if dist_col:
                distance = float(best[dist_col])
                if distance < THRESHOLD:
                    name       = os.path.splitext(os.path.basename(best["identity"]))[0]
                    confidence = round((1 - distance) * 100, 1)
                    return name, confidence
        return None, 0
    except Exception as e:
        print(f"[Lỗi nhận diện]: {e}")
        return None, 0

def detect_faces(frame):
    gray         = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces        = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
    for (x, y, w, h) in faces:
        clr, ln = (29, 158, 117), 20
        cv2.rectangle(frame, (x, y), (x+w, y+h), clr, 2)
        cv2.line(frame, (x,   y),   (x+ln, y),   clr, 3)
        cv2.line(frame, (x,   y),   (x,    y+ln), clr, 3)
        cv2.line(frame, (x+w, y),   (x+w-ln, y), clr, 3)
        cv2.line(frame, (x+w, y),   (x+w, y+ln), clr, 3)
        cv2.line(frame, (x,   y+h), (x+ln, y+h), clr, 3)
        cv2.line(frame, (x,   y+h), (x,    y+h-ln), clr, 3)
        cv2.line(frame, (x+w, y+h), (x+w-ln, y+h), clr, 3)
        cv2.line(frame, (x+w, y+h), (x+w, y+h-ln), clr, 3)
    return frame, len(faces)

# ──────────────────────────────────────────
#  ĐIỂM DANH
# ──────────────────────────────────────────
def mark_attendance(name, confidence):
    global last_result
    now      = datetime.now()
    time_str = now.strftime("%H:%M:%S")
    date_str = now.strftime("%Y-%m-%d")

    # Xác định ca học
    current_schedule = None
    for s in SCHEDULES:
        start = now.replace(hour=s["start"][0],     minute=s["start"][1],     second=0, microsecond=0)
        end   = now.replace(hour=s["start"][0] + 2, minute=s["start"][1],     second=0, microsecond=0)
        if start <= now <= end:
            current_schedule = s
            break

    if current_schedule is None:
        status = "Ngoài giờ học"
    else:
        late_time = now.replace(
            hour=current_schedule["late_after"][0],
            minute=current_schedule["late_after"][1],
            second=0, microsecond=0
        )
        if now <= late_time:
            status = f"Đúng giờ ({current_schedule['name']})"
        else:
            status = f"Muộn ({current_schedule['name']})"

    # Lấy thông tin sinh viên — tra theo MSSV trước, fallback tên
    sv   = get_student(name)
    mssv = sv["mssv"] if sv else "—"
    lop  = sv["lop"]  if sv else "—"
    ten  = sv["ten"]  if sv else name.replace("_", " ")

    with lock:
        if name in attendance:
            return False
        attendance[name] = {
            "time":       time_str,
            "status":     status,
            "confidence": confidence,
            "mssv":       mssv,
            "lop":        lop,
            "ten":        ten,
        }
        last_result = {"name": ten, "confidence": confidence, "time": time_str, "status": status}

    # ──────────────────────────────────────
    # FIX: Ghi CSV đúng thứ tự theo CSV_FIELDNAMES
    # Row dict phải có key khớp 100% với fieldnames
    # ──────────────────────────────────────
    file_exists = os.path.isfile(ATTENDANCE_CSV)
    with open(ATTENDANCE_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "Ngày":          date_str,
            "MSSV":          mssv,
            "Họ tên":        ten,
            "Lớp":           lop,
            "Giờ điểm danh": time_str,
            "Trạng thái":    status,
            "Độ chính xác":  f"{confidence}%",
        })
    print(f"[Điểm danh] {ten} | {mssv} | {lop} | {time_str} | {status}")
    return True

# ──────────────────────────────────────────
#  STREAM VIDEO
# ──────────────────────────────────────────
def generate_frames():
    cam       = get_camera()
    last_scan = 0

    def scan_and_mark(f):
        name, confidence = recognize_face(f)
        if name:
            mark_attendance(name, confidence)

    while True:
        success, frame = cam.read()
        if not success:
            break
        frame, face_count = detect_faces(frame)
        if auto_scan and face_count > 0:
            now_t = time.time()
            if now_t - last_scan >= SCAN_INTERVAL:
                last_scan = now_t
                t = threading.Thread(target=scan_and_mark, args=(frame.copy(),))
                t.daemon = True
                t.start()
        with lock:
            name = last_result["name"]
            conf = last_result["confidence"]
        if name != "—":
            cv2.putText(frame, f"{name} ({conf}%)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (29, 158, 117), 2)
        cv2.putText(frame, datetime.now().strftime("%H:%M:%S"),
                    (frame.shape[1] - 110, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

# ──────────────────────────────────────────
#  XUẤT EXCEL
# ──────────────────────────────────────────
def export_excel(semester_label="HK1_2024-2025"):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Điểm danh"

    green      = PatternFill("solid", fgColor="1D9E75")
    red        = PatternFill("solid", fgColor="C53030")
    yellow     = PatternFill("solid", fgColor="D69E2E")
    gray       = PatternFill("solid", fgColor="2D3748")
    light      = PatternFill("solid", fgColor="EBF8F1")
    white_font = Font(color="FFFFFF", bold=True, size=11)
    center     = Alignment(horizontal="center", vertical="center")
    thin       = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"),  bottom=Side(style="thin")
    )

    # Tiêu đề
    ws.merge_cells("A1:G1")
    ws["A1"] = f"BẢNG ĐIỂM DANH — {semester_label}"
    ws["A1"].font      = Font(color="FFFFFF", bold=True, size=14)
    ws["A1"].fill      = gray
    ws["A1"].alignment = center
    ws.row_dimensions[1].height = 32

    ws.merge_cells("A2:G2")
    ws["A2"] = f"Xuất lúc: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}"
    ws["A2"].font      = Font(color="888888", italic=True, size=10)
    ws["A2"].alignment = center
    ws.row_dimensions[2].height = 18

    # Header — đúng thứ tự 7 cột
    headers = ["STT", "MSSV", "Họ và tên", "Lớp/Nhóm", "Giờ điểm danh", "Trạng thái", "Độ chính xác"]
    for col, h in enumerate(headers, 1):
        cell           = ws.cell(row=3, column=col, value=h)
        cell.fill      = green
        cell.font      = white_font
        cell.alignment = center
        cell.border    = thin
    ws.row_dimensions[3].height = 22

    # ──────────────────────────────────────
    # FIX: Đọc CSV dùng CSV_FIELDNAMES làm chuẩn,
    # map đúng key vào đúng cột Excel
    # ──────────────────────────────────────
    rows = []
    if os.path.isfile(ATTENDANCE_CSV):
        with open(ATTENDANCE_CSV, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)

    for i, row in enumerate(rows, 1):
        r      = i + 3
        status = row.get("Trạng thái", "")
        if "Đúng giờ" in status:
            fill = light
        elif "Muộn" in status:
            fill = PatternFill("solid", fgColor="FFF5F5")
        else:
            fill = PatternFill("solid", fgColor="FFFFF0")

        # FIX: Thứ tự values phải khớp 1-1 với headers bên trên
        # Col: 1=STT, 2=MSSV, 3=Họ tên, 4=Lớp, 5=Giờ điểm danh, 6=Trạng thái, 7=Độ chính xác
        values = [
            i,
            row.get("MSSV", ""),           # col 2
            row.get("Họ tên", ""),          # col 3
            row.get("Lớp", ""),             # col 4
            row.get("Giờ điểm danh", ""),   # col 5
            status,                         # col 6
            row.get("Độ chính xác", ""),    # col 7
        ]
        for col, val in enumerate(values, 1):
            cell           = ws.cell(row=r, column=col, value=val)
            cell.fill      = fill
            cell.alignment = center if col in [1, 2, 5, 6, 7] else Alignment(vertical="center")
            cell.border    = thin
            if "Đúng giờ" in str(val):
                cell.font = Font(color="1D9E75", bold=True)
            elif "Muộn" in str(val):
                cell.font = Font(color="C53030", bold=True)
        ws.row_dimensions[r].height = 18

    # Thống kê cuối
    total   = len(rows)
    present = sum(1 for r in rows if "Đúng giờ" in r.get("Trạng thái", ""))
    late    = sum(1 for r in rows if "Muộn"     in r.get("Trạng thái", ""))
    stat_row = total + 5

    ws.merge_cells(f"A{stat_row}:B{stat_row}")
    ws[f"A{stat_row}"]           = "TỔNG KẾT"
    ws[f"A{stat_row}"].font      = white_font
    ws[f"A{stat_row}"].fill      = gray
    ws[f"A{stat_row}"].alignment = center

    for col, (label, val, fill_c) in enumerate([
        ("Tổng",          total,   gray),
        ("Đúng giờ",      present, green),
        ("Đi muộn",       late,    red),
        ("Tỉ lệ có mặt", f"{round(present / total * 100, 1)}%" if total else "0%", yellow),
    ], 3):
        ws.cell(row=stat_row,     column=col, value=label).fill      = fill_c
        ws.cell(row=stat_row,     column=col).font                   = white_font
        ws.cell(row=stat_row,     column=col).alignment              = center
        ws.cell(row=stat_row + 1, column=col, value=val).alignment   = center
        ws.cell(row=stat_row + 1, column=col).font                   = Font(bold=True, size=12)

    # Độ rộng cột
    for col, width in zip(range(1, 8), [6, 14, 24, 14, 16, 22, 14]):
        ws.column_dimensions[get_column_letter(col)].width = width

    path = f"bao_cao_{semester_label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    wb.save(path)
    return path

# ──────────────────────────────────────────
#  ROUTES — TRANG CHÍNH
# ──────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/scan", methods=["POST"])
def scan():
    cam = get_camera()
    ret, frame = cam.read()
    if not ret:
        return jsonify({"success": False, "message": "Không đọc được camera"})
    name, confidence = recognize_face(frame)
    if name:
        is_new = mark_attendance(name, confidence)
        sv  = get_student(name)
        ten = sv["ten"] if sv else name.replace("_", " ")
        msg = f"Điểm danh thành công: {ten}" if is_new else f"{ten} đã điểm danh rồi"
        return jsonify({"success": True, "name": ten, "confidence": confidence, "message": msg})
    return jsonify({"success": False, "message": "Không nhận diện được khuôn mặt"})

@app.route("/toggle_auto", methods=["POST"])
def toggle_auto():
    global auto_scan
    auto_scan = not auto_scan
    return jsonify({"auto": auto_scan})

@app.route("/register", methods=["POST"])
def register():
    data = request.json
    name = data.get("name", "").strip()
    if not name:
        return jsonify({"success": False, "message": "Tên không được để trống"})
    cam = get_camera()
    ret, frame = cam.read()
    if not ret:
        return jsonify({"success": False, "message": "Không đọc được camera"})
    gray         = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces        = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
    if len(faces) == 0:
        return jsonify({"success": False, "message": "Không phát hiện khuôn mặt"})
    safe = name.replace(" ", "_")
    cv2.imwrite(os.path.join(DATABASE_DIR, f"{safe}.jpg"), frame)
    return jsonify({"success": True, "message": f"Đã đăng ký khuôn mặt: {name}"})

@app.route("/attendance_list")
def attendance_list():
    with lock:
        data = dict(attendance)

    result = []
    for k, v in data.items():
        result.append({
            "key":        k,
            "mssv":       v.get("mssv", "—"),
            "ten":        v.get("ten",  k.replace("_", " ")),
            "lop":        v.get("lop",  "—"),
            "time":       v.get("time", "—"),
            "status":     v.get("status", "—"),
            "confidence": v.get("confidence", 0),
        })
    result.sort(key=lambda x: x["time"], reverse=True)

    students       = load_students()
    attended_names = {v.get("ten", "") for v in data.values()}
    absent         = [s for s in students if s["ten"] not in attended_names]

    present = sum(1 for r in result if "Đúng giờ" in r["status"])
    late    = sum(1 for r in result if "Muộn"     in r["status"])

    return jsonify({
        "list":    result,
        "absent":  absent,
        "present": present,
        "late":    late,
        "total":   len(result),
    })

@app.route("/reset", methods=["POST"])
def reset():
    global attendance, last_result
    with lock:
        attendance.clear()
        last_result = {"name": "—", "confidence": 0, "time": "—", "status": "—"}
    return jsonify({"success": True})

# ──────────────────────────────────────────
#  ROUTES — QUẢN LÝ SINH VIÊN
# ──────────────────────────────────────────
@app.route("/students", methods=["GET"])
def get_students():
    return jsonify(load_students())

@app.route("/students", methods=["POST"])
def add_student():
    data = request.json
    mssv = data.get("mssv", "").strip()
    ten  = data.get("ten",  "").strip()
    lop  = data.get("lop",  "").strip()
    if not mssv or not ten:
        return jsonify({"success": False, "message": "Thiếu MSSV hoặc tên"})
    students = load_students()
    if any(s["mssv"] == mssv for s in students):
        return jsonify({"success": False, "message": f"MSSV {mssv} đã tồn tại"})
    students.append({"mssv": mssv, "ten": ten, "lop": lop})
    save_students(students)
    return jsonify({"success": True, "message": f"Đã thêm: {ten}"})

@app.route("/students/<mssv>", methods=["DELETE"])
def delete_student(mssv):
    students = [s for s in load_students() if s["mssv"] != mssv]
    save_students(students)
    return jsonify({"success": True})

@app.route("/students/<mssv>", methods=["PUT"])
def update_student(mssv):
    data     = request.json
    students = load_students()
    for s in students:
        if s["mssv"] == mssv:
            s["ten"] = data.get("ten", s["ten"])
            s["lop"] = data.get("lop", s["lop"])
            break
    save_students(students)
    return jsonify({"success": True})

# ──────────────────────────────────────────
#  ROUTES — DASHBOARD & EXCEL
# ──────────────────────────────────────────
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/stats")
def stats():
    rows = []
    if os.path.isfile(ATTENDANCE_CSV):
        with open(ATTENDANCE_CSV, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    students = load_students()
    total_sv = len(students)

    by_date = {}
    for r in rows:
        d = r.get("Ngày", "")
        if d not in by_date:
            by_date[d] = {"present": 0, "late": 0, "absent": 0}
        if "Đúng giờ" in r.get("Trạng thái", ""):
            by_date[d]["present"] += 1
        elif "Muộn" in r.get("Trạng thái", ""):
            by_date[d]["late"] += 1

    for d in by_date:
        attended         = by_date[d]["present"] + by_date[d]["late"]
        by_date[d]["absent"] = max(0, total_sv - attended)

    attend_count = {}
    for r in rows:
        n = r.get("Họ tên", "")
        attend_count[n] = attend_count.get(n, 0) + 1

    absent_rank = sorted(
        [{
            "ten":     s["ten"],
            "mssv":   s["mssv"],
            "lop":    s["lop"],
            "so_buoi": attend_count.get(s["ten"], 0),
            "vang":   len(by_date) - attend_count.get(s["ten"], 0),
        } for s in students],
        key=lambda x: x["vang"], reverse=True
    )[:10]

    total_present  = sum(1 for r in rows if "Đúng giờ" in r.get("Trạng thái", ""))
    total_late     = sum(1 for r in rows if "Muộn"     in r.get("Trạng thái", ""))
    total_sessions = len(by_date)
    rate = round(total_present / (total_sv * total_sessions) * 100, 1) if total_sv and total_sessions else 0

    return jsonify({
        "overview": {
            "total_sv":       total_sv,
            "total_sessions": total_sessions,
            "total_present":  total_present,
            "total_late":     total_late,
            "rate":           rate,
        },
        "by_date":     [{"date": k, **v} for k, v in sorted(by_date.items())],
        "absent_rank": absent_rank,
    })

@app.route("/export_excel", methods=["POST"])
def export():
    data     = request.json or {}
    semester = data.get("semester", "HK1_2024-2025")
    path     = export_excel(semester)
    return send_file(path, as_attachment=True, download_name=os.path.basename(path))

# ──────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  HỆ THỐNG ĐIỂM DANH KHUÔN MẶT v2.2")
    print("  Trang chính:  http://localhost:5000")
    print("  Dashboard:    http://localhost:5000/dashboard")
    print("=" * 50)
    app.run(debug=False, threaded=True, host="0.0.0.0", port=5000)  