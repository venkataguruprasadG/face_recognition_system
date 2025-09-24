import cv2
import pickle
import sqlite3

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trained_model.yml")

with open("labels.pickle", "rb") as f:
    labels = pickle.load(f)
labels = {v: k for k, v in labels.items()}

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        face_roi = gray[y:y+h, x:x+w]
        face_roi = cv2.resize(face_roi, (200, 200))

        label_id, confidence = recognizer.predict(face_roi)

        if confidence < 80:
            name = labels[label_id]
            color = (0, 255, 0)

            # Insert into logs
            conn = sqlite3.connect("faces.db")
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM users WHERE name=?", (name,))
            result = cursor.fetchone()
            if result:
                cursor.execute("INSERT INTO logs (user_id) VALUES (?)", (result[0],))
                conn.commit()
            conn.close()
        else:
            name = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"{name} ({int(confidence)})", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Recognition (LBPH)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
