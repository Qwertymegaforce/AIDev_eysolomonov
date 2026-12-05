import sqlite3

conn = sqlite3.connect("./data/shop.db")
cursor = conn.cursor()

cursor.execute("PRAGMA table_info(courses)")

for column in cursor.fetchall():
    print(column)

conn.close()