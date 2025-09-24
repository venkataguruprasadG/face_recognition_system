import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model
import mysql.connector

# Load model and labels
model = load_model("face_model.h5")
with open("labels.pickle", "rb") as f:
    labels = pickle.load(f)

# Connect to DB
conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Vasudeva9*",
    database="face_recognition"
)
cursor = conn.cursor()

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_detected = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces_detected:
        face_roi = cv2.resize(gray[y:y+h, x:x+w], (128,128))
        face_roi = face_roi.reshape(1,128,128,1)/255.0

        pred = model.predict(face_roi)
        label_id = np.argmax(pred)
        confidence = np.max(pred)*100

        # DB lookup
        cursor.execute("SELECT name FROM users WHERE label_id=%s", (int(label_id),))
        result = cursor.fetchone()

        if confidence > 50 and result:  # adjust threshold
            name = result[0]
            color = (0,255,0)
        else:
            name = "Unknown"
            color = (0,0,255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"{name} ({int(confidence)})", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
conn.close()
