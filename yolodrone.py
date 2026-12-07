import cv2
import time
import smtplib
from email.mime.text import MIMEText
from datetime import datetime
from ultralytics import YOLO

# ---------------- EMAIL CONFIG ----------------
SENDER_EMAIL = "kale.rutuja3303@gmail.com"
APP_PASSWORD = "abdn djrc qxqf vlit"
RECEIVER_EMAIL = "walikardamayanti6@gmail.com"

EMAIL_COOLDOWN = 60   # seconds
last_email_time = 0

# ---------------- LOAD YOLOv8 MODEL ----------------
model = YOLO("best.pt")   # your trained drone model

# ---------------- EMAIL FUNCTION ----------------
def send_email_alert():
    msg = MIMEText(
        f"🚨 DRONE ALERT!\n\nDrone detected via webcam.\nTime: {datetime.now()}"
    )
    msg["Subject"] = "Drone Detection Alert"
    msg["From"] = SENDER_EMAIL
    msg["To"] = RECEIVER_EMAIL

    server = smtplib.SMTP_SSL("smtp.gmail.com", 465)
    server.login(SENDER_EMAIL, APP_PASSWORD)
    server.send_message(msg)
    server.quit()

    print("📧 Email alert sent!")

# ---------------- WEBCAM ----------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Webcam not accessible")
    exit()

print("✅ Webcam started. Press 'q' to quit.")

# ---------------- MAIN LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(
        frame,
        conf=0.4,
        iou=0.5,
        imgsz=640,
        device="cpu"
    )

    annotated_frame = results[0].plot()

    # -------- CHECK DRONE DETECTION --------
    drone_detected = False

    if results[0].boxes is not None:
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[cls_id]

            if class_name.lower() == "drone" and confidence > 0.4:
                drone_detected = True
                break

    # -------- SEND EMAIL WITH COOLDOWN --------
    current_time = time.time()
    if drone_detected and (current_time - last_email_time > EMAIL_COOLDOWN):
        send_email_alert()
        last_email_time = current_time

    cv2.imshow("YOLOv8 Drone Detection with Email Alert", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
