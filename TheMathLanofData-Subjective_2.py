import csv

VISITS = []

with open("visits.csv", "r", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        customer = row["customer"]
        restaurant = row["restaurant"]
        amount = int(row["amount"])
        VISITS.append((customer, restaurant, amount))
        