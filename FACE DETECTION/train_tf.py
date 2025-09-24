import cv2
import numpy as np
import os
import pickle
import mysql.connector
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

# Database connection
conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Vasudeva9*",
    database="face_recognition"
)
cursor = conn.cursor()

data_dir = "data"
faces = []
labels = []
label_id = 0
label_dict = {}

for person in os.listdir(data_dir):
    person_path = os.path.join(data_dir, person)
    if not os.path.isdir(person_path):
        continue

    label_dict[label_id] = person
    # Insert/update person in DB
    cursor.execute("SELECT * FROM users WHERE name=%s", (person,))
    if cursor.fetchone() is None:
        cursor.execute("INSERT INTO users (name, label_id) VALUES (%s, %s)", (person, label_id))
        conn.commit()

    for img_name in os.listdir(person_path):
        if img_name.endswith(".jpg"):
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (128, 128))  # consistent size
            faces.append(img)
            labels.append(label_id)

    label_id += 1

# Prepare data for CNN
faces = np.array(faces).reshape(-1, 128, 128, 1)/255.0
labels = to_categorical(labels, num_classes=len(label_dict))

# CNN Model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(len(label_dict), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(faces, labels, epochs=15, batch_size=16)

# Save model and labels
model.save("face_model.h5")
with open("labels.pickle", "wb") as f:
    pickle.dump(label_dict, f)

print("[INFO] Model trained and saved as 'face_model.h5'")
conn.close()
