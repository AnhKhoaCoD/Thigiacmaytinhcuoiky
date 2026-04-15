# HỆ THỐNG ĐIỂM DANH KHUÔN MẶT
## Hướng dẫn cài đặt & chạy

---

## CẤU TRÚC THƯ MỤC
```
face_attendance/
├── app.py               ← Backend chính (Flask + OpenCV + DeepFace)
├── requirements.txt     ← Danh sách thư viện
├── templates/
│   └── index.html       ← Giao diện web
├── database/            ← Thư mục chứa ảnh sinh viên (tự tạo)
└── attendance.csv       ← File điểm danh (tự tạo khi chạy)
```

---

## BƯỚC 1: CÀI PYTHON

- Tải Python 3.10 hoặc 3.11 tại: https://python.org/downloads
- Khi cài, tích chọn: ✅ Add Python to PATH

Kiểm tra:
```
python --version
```

---

## BƯỚC 2: TẠO MÔI TRƯỜNG ẢO (khuyến nghị)

Mở Terminal trong VSCode (Ctrl + `` ` ``), gõ:

```bash
# Tạo môi trường ảo
python -m venv venv

# Kích hoạt (Windows)
venv\Scripts\activate

# Kích hoạt (Mac/Linux)
source venv/bin/activate
```

Khi thành công sẽ thấy `(venv)` ở đầu dòng terminal.

---

## BƯỚC 3: CÀI THƯ VIỆN

```bash
pip install -r requirements.txt
```

> ⚠️ Lần đầu cài có thể mất 5-15 phút (DeepFace + TensorFlow khá nặng)

---

## BƯỚC 4: ĐĂNG KÝ KHUÔN MẶT SINH VIÊN

Tạo thư mục `database/` và cho ảnh sinh viên vào:

```
database/
├── Nguyen_Van_An.jpg      ← Tên file = tên sinh viên
├── Tran_Thi_Binh.jpg
└── Le_Minh_Cuong.jpg
```

**Lưu ý:**
- 1 ảnh / sinh viên
- Ảnh rõ mặt, nhìn thẳng vào camera
- Đặt tên file = tên sinh viên (dùng _ thay khoảng trắng)
- Có thể dùng nút "Đăng ký" ngay trên web thay vì copy thủ công

---

## BƯỚC 5: CHẠY ỨNG DỤNG

```bash
python app.py
```

Mở trình duyệt và truy cập:
```
http://localhost:5000
```

---

## CÁCH SỬ DỤNG

| Tính năng | Cách làm |
|-----------|----------|
| Quét thủ công | Nhấn nút **"Quét khuôn mặt"** |
| Tự động quét | Nhấn **"Tự động"** (quét mỗi 3 giây) |
| Đăng ký sinh viên mới | Nhập tên → nhấn **"Chụp & đăng ký"** |
| Xem file điểm danh | Mở file `attendance.csv` |
| Xóa danh sách | Nhấn **"Xóa danh sách hôm nay"** |

---

## LỖI THƯỜNG GẶP

**Lỗi: No module named 'cv2'**
```bash
pip install opencv-python
```

**Lỗi: Camera không mở được**
- Kiểm tra camera có đang bị ứng dụng khác dùng không
- Thử đổi `cv2.VideoCapture(0)` thành `cv2.VideoCapture(1)` trong app.py

**Lỗi: DeepFace không nhận diện được**
- Đảm bảo ảnh trong `database/` rõ ràng, đủ ánh sáng
- Thử đổi `MODEL_NAME = "VGG-Face"` trong app.py
- Tăng `THRESHOLD = 0.50` nếu bị false negative

**Lần đầu chạy chậm**
- DeepFace tự tải model (~500MB) về `~/.deepface/weights/`
- Từ lần sau sẽ nhanh hơn

---

## TÙY CHỈNH

Mở `app.py`, chỉnh các thông số ở phần CẤU HÌNH:

```python
MODEL_NAME    = "Facenet"   # Hoặc "VGG-Face", "ArcFace"
THRESHOLD     = 0.40        # Ngưỡng nhận diện (0.3 - 0.6)
SCAN_INTERVAL = 3           # Giây giữa mỗi lần tự động quét
```

---

## YÊU CẦU HỆ THỐNG

- Python 3.10 hoặc 3.11
- RAM: tối thiểu 4GB (khuyến nghị 8GB)
- Camera: webcam USB hoặc tích hợp
- Kết nối internet: chỉ cần lần đầu (tải model)
