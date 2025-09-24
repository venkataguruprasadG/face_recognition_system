import mysql.connector

conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="yourpassword",
    database="face_recognition"
)
cursor = conn.cursor()
cursor.execute("SHOW TABLES")
print(cursor.fetchall())
conn.close()
