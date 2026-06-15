#!/bin/bash
# ═══════════════════════════════════════════════════════════════
#  AI Smart Attendance System — Setup & Run Script
# ═══════════════════════════════════════════════════════════════

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║      AI Smart Attendance System — Setup              ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# 1. Create virtual environment
echo "→ Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# 2. Upgrade pip
echo "→ Upgrading pip..."
pip install --upgrade pip -q

# 3. Install core dependencies first
echo "→ Installing Flask and database dependencies..."
pip install flask flask-sqlalchemy werkzeug -q

# 4. Install computer vision
echo "→ Installing OpenCV..."
pip install opencv-python numpy Pillow -q

# 5. Install PDF generator
echo "→ Installing ReportLab for PDF generation..."
pip install reportlab -q

# 6. Try to install face_recognition (requires cmake + dlib)
echo ""
echo "→ Attempting face_recognition install (requires cmake & dlib)..."
echo "  If this fails, the system will run in demo mode without live recognition."
pip install face-recognition 2>/dev/null || echo "  ⚠ face-recognition not installed — system runs without live recognition."

# 7. Create required directories
echo ""
echo "→ Creating required directories..."
mkdir -p face_data models

# 8. Start the app
echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║  ✅ Setup complete! Starting server...               ║"
echo "║                                                      ║"
echo "║  Open your browser at:                               ║"
echo "║  → http://localhost:5000                             ║"
echo "║                                                      ║"
echo "║  Admin:   username=admin  password=admin123          ║"
echo "║  Student: roll=BSCS-24113 password=student123        ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

python3 app.py
