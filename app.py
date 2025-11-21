from flask import Flask, request, jsonify, render_template
import joblib

app = Flask(__name__)

# load your trained model
model = joblib.load("solar_model.pkl")

region_map = {
    "Kolkata": 0,
    "Delhi": 1,
    "Mumbai": 2,
    "Chennai": 3
}


@app.route("/")
def home():
    # this looks for templates/index.html
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    region = data.get("Region")
    intensity = float(data.get("Intensity", 0))
    duration = float(data.get("Duration", 0))

    # convert region string → encoded number
    region_value = region_map.get(region, 0)

    X = [[region_value, intensity, duration]]
    predicted = model.predict(X)[0]

    return jsonify({"predicted_supply": float(predicted)})


if __name__ == "__main__":
    # for local testing only
    app.run(debug=True)
