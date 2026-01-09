import cv2
import time
import winsound

def sound_alarm():
    # Play a system beep as alarm (since alarm.wav may not be available)
    winsound.Beep(2500, 1000)

# Driver Drowsiness Detection System (OpenCV Only)
# No dlib required – Python 3.12 compatible

# ---------------- PARAMETERS ----------------
EYE_CLOSED_SECONDS = 2      # seconds to trigger alert
ALARM_ON = False
start_time = None

# ---------------- LOAD CASCADES ----------------
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier("haarcascade_eye.xml")

# ---------------- START CAMERA ----------------
cap = cv2.VideoCapture(0)
time.sleep(1)

print("[INFO] Starting Driver Drowsiness Detection...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    print("Face cascade loaded:", not face_cascade.empty())
    print("Eye cascade loaded:", not eye_cascade.empty())

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    eyes_detected = False

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5)

        if len(eyes) >= 1:
            eyes_detected = True
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

    # ---------------- DROWSINESS LOGIC ----------------
    if not eyes_detected:
        if start_time is None:
            start_time = time.time()
        elapsed = time.time() - start_time

        if elapsed >= EYE_CLOSED_SECONDS:
            cv2.putText(frame, "DROWSY ALERT!", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            if not ALARM_ON:
                ALARM_ON = True
                sound_alarm()  # Use the defined function
    else:
        start_time = None
        ALARM_ON = False
        cv2.putText(frame, "ACTIVE", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    # Print detection status to console for testing without camera
    if eyes_detected:
        print("Eyes detected - ACTIVE")
    else:
        print("No eyes detected - Checking for drowsiness...")

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ---------------- CLEANUP ----------------
cap.release()
cv2.destroyAllWindows()
