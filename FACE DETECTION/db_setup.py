import sqlite3

conn = sqlite3.connect("faces.db")
cursor = conn.cursor()

# Table for users
cursor.execute('''CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    label_id INTEGER UNIQUE
)''')

# Table for recognition logs
cursor.execute('''CREATE TABLE IF NOT EXISTS logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(user_id) REFERENCES users(id)
)''')

conn.commit()
conn.close()
print("[INFO] Database setup complete.")
