VISITS = [
    ("C01", "Spice Route", 520),
    ("C02", "Dosa Corner", 180),
    ("C03", "Biryani House", 640),
    ("C01", "Dosa Corner", 250),
    ("C04", "Biryani House", 310),
    ("C03", "Spice Route", 150),
    ("C05", "Spice Route", 90),
    ("C04", "Dosa Corner", 420),
    ("C06", "Biryani House", 275),
    ("C02", "Spice Route", 330),
]


def build_segments(visits, min_amount):
    spice = set()
    dosa = set()
    for customer,restautant,amount in VISITS:
        if restautant == "Spice Route" and amount>=min_amount:
            spice.add(customer)
        if restautant == "Dosa Corner" and amount>=min_amount:
            dosa.add(customer)
    both= sorted(spice & dosa)
    either=sorted(spice | dosa)
    spice_only=sorted(spice - dosa)
    return {"both": both, "either": either, "spice_only": spice_only}


if __name__ == "__main__":
    segments = build_segments(VISITS, 200)
    for name, customers in segments.items():
        print(f"{name}: {customers}")
        
import csv

VISITS = []

with open("visits.csv", "r", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        customer = row["customer"]
        restaurant = row["restaurant"]
        amount = int(row["amount"])
        VISITS.append((customer, restaurant, amount))
        segments = build_segments(VISITS, 200)

for name, customers in segments.items():
    print(f"{name}: {customers}")
        