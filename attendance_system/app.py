"""
AI Smart Attendance System - Main Application
Flask backend with face recognition, student/admin portals
"""

from flask import Flask, render_template, request, jsonify, session, redirect, url_for, send_file
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime, date, timedelta
import os
import base64
import json
import io
from functools import wraps

app = Flask(__name__)
app.secret_key = 'attendance_secret_key_2024'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///attendance.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'face_data'

db = SQLAlchemy(app)

# ─────────────────────────────────────────────
# DATABASE MODELS
# ─────────────────────────────────────────────

class Admin(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    email = db.Column(db.String(120))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class Student(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    roll_number = db.Column(db.String(50), unique=True, nullable=False)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    section = db.Column(db.String(20))
    department = db.Column(db.String(100))
    face_registered = db.Column(db.Boolean, default=False)
    registered_at = db.Column(db.DateTime, default=datetime.utcnow)
    attendance_records = db.relationship('Attendance', backref='student', lazy=True)
    messages = db.relationship('Message', backref='student', lazy=True)

class Attendance(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey('student.id'), nullable=False)
    date = db.Column(db.Date, nullable=False)
    time_in = db.Column(db.Time)
    status = db.Column(db.String(20), default='Present')  # Present, Absent, Late
    subject = db.Column(db.String(100), default='General')
    marked_by = db.Column(db.String(20), default='Face Recognition')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class Message(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey('student.id'), nullable=False)
    subject = db.Column(db.String(200), nullable=False)
    body = db.Column(db.Text, nullable=False)
    sent_by = db.Column(db.String(100), default='Admin')
    sent_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_read = db.Column(db.Boolean, default=False)
    message_type = db.Column(db.String(50), default='general')  # warning, absence, general

def send_attendance_message(student, status, date_val, marked_by):
    # Check if a message with this subject already exists for the student to avoid duplicate messages on re-marking
    subject = f"Attendance Marked for {date_val.strftime('%Y-%m-%d')}"
    existing_msg = Message.query.filter_by(student_id=student.id, subject=subject).first()
    body = f"Dear {student.name},\n\nYour attendance for today ({date_val.strftime('%B %d, %Y')}) has been marked as '{status}' by {marked_by}.\n\nBest regards,\nAIttendance System"
    if existing_msg:
        existing_msg.body = body
        existing_msg.is_read = False  # Mark as unread so they see the update
        existing_msg.sent_at = datetime.utcnow()
    else:
        msg = Message(
            student_id=student.id,
            subject=subject,
            body=body,
            message_type='general'
        )
        db.session.add(msg)

# ─────────────────────────────────────────────
# AUTH DECORATORS
# ─────────────────────────────────────────────

def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'admin_id' not in session:
            return redirect(url_for('admin_login'))
        return f(*args, **kwargs)
    return decorated

def student_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'student_id' not in session:
            return redirect(url_for('student_login'))
        return f(*args, **kwargs)
    return decorated

# ─────────────────────────────────────────────
# MAIN ROUTES
# ─────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

# ─────────────────────────────────────────────
# ADMIN ROUTES
# ─────────────────────────────────────────────

@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        data = request.get_json()
        admin = Admin.query.filter_by(username=data['username']).first()
        if admin and check_password_hash(admin.password_hash, data['password']):
            session['admin_id'] = admin.id
            session['admin_username'] = admin.username
            return jsonify({'success': True})
        return jsonify({'success': False, 'message': 'Invalid credentials'})
    return render_template('admin_login.html')

@app.route('/admin/logout')
def admin_logout():
    session.pop('admin_id', None)
    session.pop('admin_username', None)
    return redirect(url_for('index'))

@app.route('/admin/dashboard')
@admin_required
def admin_dashboard():
    return render_template('admin_dashboard.html')

@app.route('/api/admin/stats')
@admin_required
def admin_stats():
    total_students = Student.query.count()
    today = date.today()
    today_present = Attendance.query.filter_by(date=today, status='Present').count()
    today_absent = Attendance.query.filter_by(date=today, status='Absent').count()
    
    # Weekly attendance data
    weekly_data = []
    for i in range(7):
        day = today - timedelta(days=6-i)
        present = Attendance.query.filter_by(date=day, status='Present').count()
        absent = Attendance.query.filter_by(date=day, status='Absent').count()
        weekly_data.append({
            'day': day.strftime('%a'),
            'date': day.strftime('%Y-%m-%d'),
            'present': present,
            'absent': absent
        })

    # Low attendance students (below 75%)
    low_attendance = []
    students = Student.query.all()
    for s in students:
        total = Attendance.query.filter_by(student_id=s.id).count()
        if total > 0:
            present = Attendance.query.filter_by(student_id=s.id, status='Present').count()
            pct = round((present / total) * 100, 1)
            if pct < 75:
                low_attendance.append({
                    'id': s.id,
                    'name': s.name,
                    'roll': s.roll_number,
                    'percentage': pct
                })

    return jsonify({
        'total_students': total_students,
        'today_present': today_present,
        'today_absent': today_absent,
        'attendance_rate': round((today_present / max(total_students, 1)) * 100, 1),
        'weekly_data': weekly_data,
        'low_attendance': low_attendance
    })

@app.route('/api/admin/students')
@admin_required
def get_all_students():
    students = Student.query.all()
    result = []
    for s in students:
        total = Attendance.query.filter_by(student_id=s.id).count()
        present = Attendance.query.filter_by(student_id=s.id, status='Present').count()
        pct = round((present / total) * 100, 1) if total > 0 else 0
        result.append({
            'id': s.id,
            'name': s.name,
            'roll_number': s.roll_number,
            'email': s.email,
            'section': s.section,
            'department': s.department,
            'face_registered': s.face_registered,
            'attendance_percentage': pct,
            'total_classes': total,
            'classes_attended': present
        })
    return jsonify(result)

@app.route('/api/admin/register_student', methods=['POST'])
@admin_required
def register_student():
    data = request.get_json()
    if Student.query.filter_by(roll_number=data['roll_number']).first():
        return jsonify({'success': False, 'message': 'Roll number already exists'})
    if Student.query.filter_by(email=data['email']).first():
        return jsonify({'success': False, 'message': 'Email already exists'})
    
    student = Student(
        roll_number=data['roll_number'],
        name=data['name'],
        email=data['email'],
        password_hash=generate_password_hash(data['password']),
        section=data.get('section', ''),
        department=data.get('department', '')
    )
    db.session.add(student)
    db.session.commit()
    return jsonify({'success': True, 'student_id': student.id, 'message': 'Student registered successfully'})

@app.route('/api/admin/delete_student/<int:sid>', methods=['DELETE'])
@admin_required
def delete_student(sid):
    student = Student.query.get_or_404(sid)
    Attendance.query.filter_by(student_id=sid).delete()
    Message.query.filter_by(student_id=sid).delete()
    db.session.delete(student)
    db.session.commit()
    return jsonify({'success': True})

@app.route('/api/admin/send_message', methods=['POST'])
@admin_required
def send_message():
    data = request.get_json()
    student_ids = data.get('student_ids', [])
    if data.get('send_to_all'):
        students = Student.query.all()
        student_ids = [s.id for s in students]
    
    for sid in student_ids:
        msg = Message(
            student_id=sid,
            subject=data['subject'],
            body=data['body'],
            message_type=data.get('type', 'general')
        )
        db.session.add(msg)
    
    db.session.commit()
    return jsonify({'success': True, 'sent_to': len(student_ids)})

@app.route('/api/admin/send_low_attendance_alerts', methods=['POST'])
@admin_required
def send_low_attendance_alerts():
    students = Student.query.all()
    count = 0
    for s in students:
        total = Attendance.query.filter_by(student_id=s.id).count()
        if total > 0:
            present = Attendance.query.filter_by(student_id=s.id, status='Present').count()
            pct = round((present / total) * 100, 1)
            if pct < 75:
                msg = Message(
                    student_id=s.id,
                    subject='⚠️ Low Attendance Warning',
                    body=f'Dear {s.name},\n\nYour current attendance is {pct}%, which is below the required 75% threshold. Please ensure regular attendance to avoid academic penalties.\n\nBest regards,\nAdministration',
                    message_type='warning'
                )
                db.session.add(msg)
                count += 1
    db.session.commit()
    return jsonify({'success': True, 'alerts_sent': count})

@app.route('/api/admin/mark_attendance', methods=['POST'])
@admin_required
def admin_mark_attendance():
    data = request.get_json()
    student = Student.query.get(data['student_id'])
    if not student:
        return jsonify({'success': False, 'message': 'Student not found'})
    
    today = date.today()
    existing = Attendance.query.filter_by(student_id=student.id, date=today).first()
    if existing:
        existing.status = data['status']
    else:
        att = Attendance(
            student_id=student.id,
            date=today,
            time_in=datetime.now().time(),
            status=data['status'],
            subject=data.get('subject', 'General'),
            marked_by='Admin'
        )
        db.session.add(att)
    
    # Send automatic notification message to student
    send_attendance_message(student, data['status'], today, 'Admin')
    
    db.session.commit()
    return jsonify({'success': True})

@app.route('/api/admin/attendance_report')
@admin_required
def attendance_report():
    students = Student.query.all()
    report = []
    for s in students:
        records = Attendance.query.filter_by(student_id=s.id).order_by(Attendance.date.desc()).all()
        total = len(records)
        present = sum(1 for r in records if r.status == 'Present')
        report.append({
            'student': {'id': s.id, 'name': s.name, 'roll': s.roll_number, 'section': s.section},
            'total': total,
            'present': present,
            'absent': total - present,
            'percentage': round((present / total) * 100, 1) if total > 0 else 0,
            'records': [{'date': str(r.date), 'status': r.status, 'time': str(r.time_in) if r.time_in else '-', 'subject': r.subject} for r in records[:30]]
        })
    return jsonify(report)

# ─────────────────────────────────────────────
# FACE RECOGNITION ROUTES
# ─────────────────────────────────────────────

@app.route('/api/face/register', methods=['POST'])
@admin_required
def register_face():
    """Save face images for a student"""
    try:
        data = request.get_json()
        student_id = data['student_id']
        images = data['images']  # list of base64 strings
        
        student = Student.query.get(student_id)
        if not student:
            return jsonify({'success': False, 'message': 'Student not found'})
        
        face_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(student_id))
        os.makedirs(face_dir, exist_ok=True)
        
        saved = 0
        for i, img_b64 in enumerate(images):
            if ',' in img_b64:
                img_b64 = img_b64.split(',')[1]
            img_bytes = base64.b64decode(img_b64)
            img_path = os.path.join(face_dir, f'face_{i}.jpg')
            with open(img_path, 'wb') as f:
                f.write(img_bytes)
            saved += 1
        
        student.face_registered = True
        db.session.commit()
        
        # Trigger model training
        try:
            from utils.face_engine import train_model
            train_model()
        except Exception as e:
            print(f"Training note: {e}")
        
        return jsonify({'success': True, 'saved': saved})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/face/recognize', methods=['POST'])
def recognize_face():
    """Recognize a face and mark attendance"""
    try:
        data = request.get_json()
        img_b64 = data['image']
        if ',' in img_b64:
            img_b64 = img_b64.split(',')[1]
        
        try:
            from utils.face_engine import recognize_from_base64
            result = recognize_from_base64(img_b64)
        except Exception as e:
            # Print traceback to help debugging
            import traceback
            print("Error in face recognition:")
            traceback.print_exc()
            result = {'recognized': False, 'message': f'Face recognition error: {str(e)}'}
        
        if result.get('recognized'):
            student = Student.query.get(result['student_id'])
            if student:
                today = date.today()
                existing = Attendance.query.filter_by(student_id=student.id, date=today).first()
                if not existing:
                    att = Attendance(
                        student_id=student.id,
                        date=today,
                        time_in=datetime.now().time(),
                        status='Present',
                        marked_by='Face Recognition'
                    )
                    db.session.add(att)
                    
                    # Send automatic notification message to student
                    send_attendance_message(student, 'Present', today, 'Face Recognition')
                    
                    db.session.commit()
                    return jsonify({
                        'success': True,
                        'recognized': True,
                        'student_name': student.name,
                        'roll_number': student.roll_number,
                        'message': result.get('message', f'Attendance marked for {student.name}')
                    })
                else:
                    return jsonify({
                        'success': True,
                        'recognized': True,
                        'already_marked': True,
                        'student_name': student.name,
                        'message': 'Attendance already marked today'
                    })
        
        return jsonify({
            'success': False,
            'recognized': False,
            'message': result.get('message', 'Face not recognized')
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

# ─────────────────────────────────────────────
# STUDENT ROUTES
# ─────────────────────────────────────────────

@app.route('/student/login', methods=['GET', 'POST'])
def student_login():
    if request.method == 'POST':
        data = request.get_json()
        student = Student.query.filter_by(roll_number=data['roll_number']).first()
        if student and check_password_hash(student.password_hash, data['password']):
            session['student_id'] = student.id
            session['student_name'] = student.name
            return jsonify({'success': True})
        return jsonify({'success': False, 'message': 'Invalid roll number or password'})
    return render_template('student_login.html')

@app.route('/student/logout')
def student_logout():
    session.pop('student_id', None)
    session.pop('student_name', None)
    return redirect(url_for('index'))

@app.route('/student/dashboard')
@student_required
def student_dashboard():
    return render_template('student_dashboard.html')

@app.route('/api/student/profile')
@student_required
def student_profile():
    student = Student.query.get(session['student_id'])
    total = Attendance.query.filter_by(student_id=student.id).count()
    present = Attendance.query.filter_by(student_id=student.id).filter(Attendance.status.in_(['Present', 'present', 'Late', 'late'])).count()
    unread_msgs = Message.query.filter_by(student_id=student.id, is_read=False).count()
    
    return jsonify({
        'name': student.name,
        'roll_number': student.roll_number,
        'email': student.email,
        'section': student.section,
        'department': student.department,
        'total_classes': total,
        'attended': present,
        'percentage': round((present / total) * 100, 1) if total > 0 else 0,
        'unread_messages': unread_msgs
    })

@app.route('/api/student/attendance')
@student_required
def student_attendance():
    student_id = session['student_id']
    records = Attendance.query.filter_by(student_id=student_id).order_by(Attendance.date.desc()).all()
    
    # Monthly summary
    monthly = {}
    for r in records:
        key = r.date.strftime('%Y-%m')
        if key not in monthly:
            monthly[key] = {'present': 0, 'absent': 0, 'late': 0}
        
        status_str = (r.status or 'Present').lower()
        if status_str not in monthly[key]:
            monthly[key][status_str] = 0
        monthly[key][status_str] += 1
    
    # Last 30 days calendar
    calendar_data = {}
    for r in records:
        calendar_data[str(r.date)] = r.status
    
    return jsonify({
        'records': [{'date': str(r.date), 'status': r.status, 'time': str(r.time_in) if r.time_in else '-', 'subject': r.subject} for r in records],
        'monthly_summary': monthly,
        'calendar': calendar_data
    })

@app.route('/api/student/messages')
@student_required
def student_messages():
    msgs = Message.query.filter_by(student_id=session['student_id']).order_by(Message.sent_at.desc()).all()
    result = []
    for m in msgs:
        result.append({
            'id': m.id,
            'subject': m.subject,
            'body': m.body,
            'sent_at': m.sent_at.strftime('%Y-%m-%d %H:%M'),
            'is_read': m.is_read,
            'type': m.message_type
        })
    return jsonify(result)

@app.route('/api/student/messages/<int:mid>/read', methods=['POST'])
@student_required
def mark_message_read(mid):
    msg = Message.query.get_or_404(mid)
    if msg.student_id == session['student_id']:
        msg.is_read = True
        db.session.commit()
    return jsonify({'success': True})

@app.route('/api/student/attendance/pdf')
@student_required
def download_attendance_pdf():
    """Generate PDF attendance report for student"""
    try:
        from utils.pdf_generator import generate_student_pdf
        student = Student.query.get(session['student_id'])
        records = Attendance.query.filter_by(student_id=student.id).order_by(Attendance.date.desc()).all()
        pdf_bytes = generate_student_pdf(student, records)
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f'attendance_{student.roll_number}.pdf'
        )
    except ImportError:
        return jsonify({'error': 'PDF generation requires reportlab. Run: pip install reportlab'}), 500

# ─────────────────────────────────────────────
# SEED DATA
# ─────────────────────────────────────────────

def seed_data():
    """Create default admin and sample data"""
    if not Admin.query.first():
        admin = Admin(
            username='admin',
            password_hash=generate_password_hash('admin123'),
            email='admin@school.edu'
        )
        db.session.add(admin)

    if not Student.query.first():
        sample_students = [
            {'roll': 'BSCS-24113', 'name': 'Syed Qasim Raza', 'email': 'qasim@student.edu', 'section': 'A', 'dept': 'Computer Science'},
            {'roll': 'BSCS-24114', 'name': 'Ali Hassan', 'email': 'ali@student.edu', 'section': 'A', 'dept': 'Computer Science'},
            {'roll': 'BSCS-24115', 'name': 'Sara Ahmed', 'email': 'sara@student.edu', 'section': 'B', 'dept': 'Computer Science'},
            {'roll': 'BSCS-24116', 'name': 'Usman Khan', 'email': 'usman@student.edu', 'section': 'A', 'dept': 'Computer Science'},
            {'roll': 'BSCS-24117', 'name': 'Fatima Malik', 'email': 'fatima@student.edu', 'section': 'B', 'dept': 'Computer Science'},
        ]
        for sd in sample_students:
            s = Student(
                roll_number=sd['roll'], name=sd['name'], email=sd['email'],
                password_hash=generate_password_hash('student123'),
                section=sd['section'], department=sd['dept']
            )
            db.session.add(s)
        db.session.flush()

        # Generate sample attendance for last 30 days
        import random
        students = Student.query.all()
        for s in students:
            for i in range(30):
                d = date.today() - timedelta(days=i)
                if d.weekday() < 5:  # Weekdays only
                    status = random.choices(['Present', 'Absent'], weights=[80, 20])[0]
                    att = Attendance(
                        student_id=s.id, date=d,
                        time_in=datetime.strptime('08:30', '%H:%M').time() if status == 'Present' else None,
                        status=status, subject='Software Engineering'
                    )
                    db.session.add(att)
        
        # Sample messages
        db.session.flush()
        students = Student.query.all()
        if students:
            msg = Message(
                student_id=students[0].id,
                subject='Welcome to AI Attendance System',
                body='Welcome! Your attendance will be tracked using facial recognition. Please register your face in the system.',
                message_type='general'
            )
            db.session.add(msg)

    db.session.commit()

# ─────────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────────

if __name__ == '__main__':
    os.makedirs('face_data', exist_ok=True)
    with app.app_context():
        db.create_all()
        seed_data()
    app.run(debug=True, host='0.0.0.0', port=5000)
