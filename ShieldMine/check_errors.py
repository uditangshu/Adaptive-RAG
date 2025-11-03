import sqlite3

conn = sqlite3.connect('data/error_tracking.db')
cursor = conn.cursor()
cursor.execute('SELECT * FROM errors ORDER BY timestamp DESC LIMIT 5')
rows = cursor.fetchall()

print('\n[ERROR LOG - Last 5 Errors]\n')
for row in rows:
    print(f'ID: {row[0]}')
    print(f'Student: {row[1]}')
    print(f'Job: {row[2]}')
    print(f'Node: {row[3]}')
    print(f'Type: {row[4]}')
    print(f'Message: {row[5]}')
    print(f'Timestamp: {row[6]}')
    print('---\n')

conn.close()
