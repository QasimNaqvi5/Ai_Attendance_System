# 🎓 AI Smart Attendance System

A full-stack AI-powered attendance management system using **Face Recognition**, **OpenCV**, **Flask**, and a polished dark-themed web UI.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🤖 Face Recognition | FaceNet/LBPH-based student identification via webcam |
| 🛡️ Anti-Spoofing | Texture analysis to reject printed photos or screens |
| 📊 Admin Dashboard | Charts, student management, real-time stats |
| 🎓 Student Portal | Personal attendance, calendar view, PDF download |
| 📨 Messaging | Admin sends individual or bulk alerts to students |
| ⚠️ Auto-Alerts | One-click warning to all students below 75% |
| 📄 PDF Reports | Styled downloadable attendance report per student |
| 🔐 Auth | Separate admin and student login sessions |

---

## 🚀 Quick Start

### Option A — Run Script (Linux/Mac)
```bash
cd attendance_system
chmod +x run.sh
./run.sh
```

### Option B — Manual Setup (Windows/Linux/Mac)
```bash
# 1. Create & activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# 2. Install core packages
pip install flask flask-sqlalchemy werkzeug opencv-python numpy Pillow reportlab

# 3. Install face recognition (needs cmake and dlib)
#    Mac: brew install cmake
#    Ubuntu: sudo apt-get install cmake build-essential
pip install face-recognition

# 4. Create folders
mkdir face_data models

# 5. Run
python app.py
```

Then open: **http://localhost:5000**

---

## 🔑 Default Credentials

| Role | Username / Roll | Password |
|---|---|---|
| Admin | `admin` | `admin123` |
| Student | `BSCS-24113` | `student123` |
| Student | `BSCS-24114` | `student123` |

---

## 📁 Project Structure

```
attendance_system/
├── app.py                  ← Main Flask app + all routes
├── requirements.txt        ← Python dependencies
├── run.sh                  ← Setup + launch script
├── face_data/              ← Stored face images (per student ID)
├── models/
│   └── face_encodings.pkl  ← Trained face recognition model
├── templates/
│   ├── index.html          ← Landing page
│   ├── admin_login.html    ← Admin login
│   ├── student_login.html  ← Student login
│   ├── admin_dashboard.html← Full admin UI
│   └── student_dashboard.html ← Student portal UI
└── utils/
    ├── face_engine.py      ← OpenCV + face_recognition logic
    └── pdf_generator.py    ← ReportLab PDF generation
```

---

## 🤖 Face Recognition Setup

1. Login as **Admin** → Go to **Register** → Add a student
2. Go to **Face Setup** → Select the student → Click **Start Capture**
3. The system captures 10 face images automatically
4. Click **Save & Train** — model is retrained immediately
5. Go to **Live Scanner** → **Start Scanner** → **Recognize Face**

> **Note:** `face_recognition` requires `dlib` which requires `cmake`.
> The system works in demo mode without it — all other features remain functional.

---

## 📄 PDF Download

- **Students** can download their own PDF from the Student Portal → top-right button or Attendance tab
- PDFs include: student info, summary stats, color-coded record table

---

## ⚠️ Low Attendance Alerts

- Admin Dashboard shows students below 75%
- One-click **"Send Alerts to All"** auto-generates warning messages
- Messages appear in each student's portal under **Messages**

---

## 🔧 Tech Stack

- **Backend:** Python, Flask, Flask-SQLAlchemy, SQLite
- **Face AI:** OpenCV (Haar Cascade + DNN), face_recognition (dlib/FaceNet)
- **Anti-Spoofing:** Laplacian variance texture analysis
- **PDF:** ReportLab
- **Frontend:** Vanilla HTML/CSS/JS + Chart.js
- **Font:** Space Grotesk + Syne (Google Fonts)

---

## 🛠 Extending the System

- **Camera Source:** Change `cv2.VideoCapture(0)` to `1` for external camera or an RTSP URL for IP camera
- **Database:** Switch SQLite to PostgreSQL by changing `SQLALCHEMY_DATABASE_URI` in `app.py`
- **Better Anti-Spoofing:** Integrate [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) model
- **Email Notifications:** Add `flask-mail` and connect to SMTP for real email alerts
