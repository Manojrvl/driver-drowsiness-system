import cv2
import mediapipe as mp
import numpy as np
import pygame
import time
import requests
from collections import deque

# ========= CONFIGURATION (Aap yahan changes kar sakte hain) =========
TELEGRAM_TOKEN = "8251988291:AAF2qicF6NpdK-vA5GiIDW-Zv5ufKWzh5QgYOUR_BOT_TOKEN"
CHAT_ID = "6522100497"
ALARM_PATH = r"C:\Users\ASUS\Desktop\DRIVER_DROWSINESS_SYSTEM\ALARM.wav"

CALIBRATION_TIME = 6
EYE_TIME_THRESHOLD = 2.0  # Kitni der aankh band rahe to alarm baje
TILT_TIME_THRESHOLD = 2.5
TILT_THRESHOLD = 25       
MAR_THRESHOLD = 0.65      # Yawn sensitivity
YAWN_FRAMES = 40          
ALERT_COOLDOWN = 30       # Agla message 30 seconds baad hi jayega
# =====================================================================

# Initialize Mediapipe & Pygame
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)

pygame.mixer.init()
try:
    pygame.mixer.music.load(ALARM_PATH)
except:
    print("Error: Alarm file nahi mili. Path check karein!")

cap = cv2.VideoCapture(0)

# Global Variables
ear_history = deque(maxlen=10)
mar_history = deque(maxlen=10)
calibration_start = time.time()
calibrating = True
ear_values = []
EAR_THRESHOLD = 0.25
eye_closed_start = None
tilt_start = None
mar_counter = 0
alarm_on = False
last_alert_time = 0

def send_mobile_alert(msg):
    global last_alert_time
    if time.time() - last_alert_time > ALERT_COOLDOWN:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        try:
            requests.post(url, data={"chat_id": CHAT_ID, "text": f"⚠️ ALERT: {msg}"}, timeout=2)
            last_alert_time = time.time()
        except:
            print("Telegram alert failed (Network issue)")

def get_ratio(lm, pts):
    p = [np.array([lm[i].x, lm[i].y]) for i in pts]
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    h = np.linalg.norm(p[0] - p[3])
    return (v1 + v2) / (2 * h) if h != 0 else 0

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    
    # 1. NIGHT VISION ENHANCEMENT (Gamma + CLAHE)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Gamma Correction
    gamma = 1.5
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    gray_gamma = cv2.LUT(gray, table)
    
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced_gray = clahe.apply(gray_gamma)
    
    # Convert for Mediapipe
    rgb_frame = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
    results = face_mesh.process(rgb_frame)

    should_alarm = False
    status_msg = "Scanning..."

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            lm = face_landmarks.landmark

            # EAR Calculation (Left Eye)
            ear = get_ratio(lm, [33, 160, 158, 133, 153, 144])
            ear_history.append(ear)
            smooth_ear = np.mean(ear_history)

            # MAR Calculation (Mouth)
            mar = get_ratio(lm, [78, 81, 13, 308, 311, 402])
            mar_history.append(mar)
            smooth_mar = np.mean(mar_history)

            # Head Tilt (Nose to Chin ratio)
            tilt = (lm[152].y - lm[1].y) * 100

            if calibrating:
                ear_values.append(smooth_ear)
                cv2.putText(frame, "CALIBRATING... STAY STILL", (50, 250), 2, 0.8, (0,255,255), 2)
                if time.time() - calibration_start > CALIBRATION_TIME:
                    EAR_THRESHOLD = np.mean(ear_values) * 0.75
                    calibrating = False
                continue

            # --- DETECTION LOGIC ---
            # 1. Drowsiness
            if smooth_ear < EAR_THRESHOLD:
                if eye_closed_start is None: eye_closed_start = time.time()
                if time.time() - eye_closed_start > EYE_TIME_THRESHOLD:
                    should_alarm, status_msg = True, "DROWSY! WAKE UP"
            else:
                eye_closed_start = None

            # 2. Yawning
            if smooth_mar > MAR_THRESHOLD:
                mar_counter += 1
                if mar_counter > YAWN_FRAMES:
                    should_alarm, status_msg = True, "YAWNING DETECTED"
            else:
                mar_counter = 0

            # 3. Head Tilt
            if tilt > TILT_THRESHOLD:
                if tilt_start is None: tilt_start = time.time()
                if time.time() - tilt_start > TILT_TIME_THRESHOLD:
                    should_alarm, status_msg = True, "HEAD DOWN DETECTED"
            else:
                tilt_start = None

            # Alarm Control
            if should_alarm:
                if not alarm_on:
                    pygame.mixer.music.play(-1)
                    alarm_on = True
                    send_mobile_alert(status_msg)
            else:
                if alarm_on:
                    pygame.mixer.music.stop()
                    alarm_on = False
                status_msg = "DRIVER ACTIVE"

            # UI Display
            color = (0, 0, 255) if should_alarm else (0, 255, 0)
            cv2.rectangle(frame, (10, 10), (300, 150), (0,0,0), -1) # Background box for text
            cv2.putText(frame, status_msg, (20, 40), 2, 0.7, color, 2)
            cv2.putText(frame, f"EAR: {round(smooth_ear,2)} | THR: {round(EAR_THRESHOLD,2)}", (20, 80), 2, 0.5, (255,255,255), 1)
            cv2.putText(frame, f"MAR: {round(smooth_mar,2)}", (20, 110), 2, 0.5, (255,255,255), 1)

    cv2.imshow("AI Driver Safety System", frame)
    # Optional: Enhanced view dekhne ke liye is line ko uncomment karein
    # cv2.imshow("Night Vision View", enhanced_gray)

    if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()