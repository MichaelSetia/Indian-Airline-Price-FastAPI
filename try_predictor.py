from App.predictor import InvalidErrorInput, Predictor

predictor = Predictor()

sample = {
    "airline": "Vistara", "source_city": "Delhi", "destination_city": "Mumbai",
    "departure_time": "Morning", "arrival_time": "Afternoon", "stops": "zero",
    "class": "Economy", "duration": 2.17, "days_left": 20,
}
print(f"Valid: {predictor.predict(sample):.2f}")

try:
    predictor.predict({**sample, "class": "economy"})
except InvalidErrorInput as error:
    print(f"Rejected: {error}")