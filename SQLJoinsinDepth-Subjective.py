import sqlite3

conn = sqlite3.connect(":memory:")
cursor = conn.cursor()

cursor.execute("CREATE TABLE clinics (clinic_id INTEGER PRIMARY KEY, name TEXT, speciality TEXT)")
cursor.execute("CREATE TABLE appointments (appointment_id INTEGER PRIMARY KEY, patient_code TEXT, clinic TEXT)")

clinic_rows = [
    (1, "City Care", "Dental"),
    (2, "Green Leaf", "Skin"),
    (3, "Bone Well", "Ortho"),
    (4, "Heart Point", "Cardio"),
]
appointment_rows = [
    (201, "P01", "City Care"),
    (202, "P02", "Bone Well"),
    (203, "P03", "Sun Clinic"),
    (204, "P04", "Green Leaf"),
    (205, "P05", "City Care"),
    (206, "P06", "Lake View"),
    (207, "P07", "Bone Well"),
]
for row in clinic_rows:
    cursor.execute("INSERT INTO clinics VALUES (?, ?, ?)", row)
for row in appointment_rows:
    cursor.execute("INSERT INTO appointments VALUES (?, ?, ?)", row)

query = """
select a.appointment_id ,a.patient_code,a.clinic from appointments a left join clinics c on c.name 
= a.clinic where c.name is null
order by a.appointment_id asc
"""

for row in cursor.execute(query):
    print(row)
