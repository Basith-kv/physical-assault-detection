import os
import smtplib
import threading
from datetime import datetime
from email.message import EmailMessage


def _send(image_path, prob, camera_name):
    msg = EmailMessage()
    msg["Subject"] = f"[ALERT] Possible physical assault - {camera_name}"
    msg["From"] = os.environ["ALERT_EMAIL_USER"]
    msg["To"] = os.environ["ALERT_EMAIL_TO"]
    msg.set_content(
        f"Possible physical assault detected.\n"
        f"Camera: {camera_name}\n"
        f"Time: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
        f"Model confidence: {prob:.2f}\n\n"
        "This is an automatic alert and may be a false alarm. "
        "Please review the attached snapshot and the live feed.")
    with open(image_path, "rb") as f:
        msg.add_attachment(f.read(), maintype="image", subtype="jpeg",
                           filename="snapshot.jpg")
    with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as server:
        server.starttls()
        server.login(os.environ["ALERT_EMAIL_USER"],
                     os.environ["ALERT_EMAIL_PASS"])
        server.send_message(msg)


def send_alert(image_path, prob, camera_name="Camera 1"):
    def task():
        try:
            _send(image_path, prob, camera_name)
            print("Alert email sent")
        except Exception as error:
            print("Alert email failed:", error)

    threading.Thread(target=task, daemon=True).start()