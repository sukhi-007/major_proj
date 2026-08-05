from flask import Flask, render_template, request, session

from pathlib import Path

from client import Client
from server import FederatedServer
from fedavg import aggregate_predictions
from wco import (
    load_model_summary,
    compute_metric_scores,
    compute_weighted_prediction
)

app = Flask(__name__)
app.secret_key = "flwco-secret"

BASE_DIR = Path(__file__).resolve().parent
CLIENT_DIR = BASE_DIR / "Federated_Clients"
MODEL_DIR = BASE_DIR / "trained_models"

clients = [
    Client("Client_1", CLIENT_DIR / "Client_1.csv", MODEL_DIR),
    Client("Client_2", CLIENT_DIR / "Client_2.csv", MODEL_DIR),
    Client("Client_3", CLIENT_DIR / "Client_3.csv", MODEL_DIR),
    Client("Client_4", CLIENT_DIR / "Client_4.csv", MODEL_DIR),
]

server = FederatedServer(clients)

summary = load_model_summary(BASE_DIR / "model_summary.csv")
performance_scores = compute_metric_scores(summary)


# =====================================================
# Heart Disease Risk Assessment
# =====================================================
def calculate_heart_risk(diabetes_probability, age, bmi, hypertension):

    # Age Factor
    if age < 40:
        age_factor = 20
    elif age < 60:
        age_factor = 60
    else:
        age_factor = 100

    # BMI Factor
    if bmi < 25:
        bmi_factor = 20
    elif bmi < 30:
        bmi_factor = 60
    else:
        bmi_factor = 100

    # Hypertension Factor
    hypertension_factor = 100 if hypertension == 1 else 0

    # Heart Risk Score
    heart_score = (
        0.6 * diabetes_probability +
        0.2 * age_factor +
        0.1 * bmi_factor +
        0.1 * hypertension_factor
    )

    heart_score = max(0, min(heart_score, 100))

    if heart_score < 40:
        heart_risk = "Low"
    elif heart_score < 70:
        heart_risk = "Moderate"
    else:
        heart_risk = "High"

    return round(heart_score, 2), heart_risk


@app.route("/")
def home():

    return render_template("index.html")


@app.route("/simulate", methods=["POST"])
def simulate():

    patient = {

        "gender": int(request.form["gender"]),
        "age": float(request.form["age"]),
        "hypertension": int(request.form["hypertension"]),
        "heart_disease": int(request.form["heart_disease"]),
        "smoking_history": float(request.form["smoking_history"]),
        "bmi": float(request.form["bmi"]),
        "HbA1c_level": float(request.form["HbA1c_level"]),
        "blood_glucose_level": float(request.form["blood_glucose_level"])

    }

    session["patient"] = patient

    return render_template("simulation.html")


@app.route("/result")
def result():

    patient = session["patient"]

    feature_vector = [

        patient["gender"],
        patient["age"],
        patient["hypertension"],
        patient["heart_disease"],
        patient["smoking_history"],
        patient["bmi"],
        patient["HbA1c_level"],
        patient["blood_glucose_level"]

    ]

    NUM_ROUNDS = 10

    for i in range(NUM_ROUNDS):

        server.run_round(
            rounds=i + 1,
            sample_index=i % len(clients[0].features)
        )

    final_weights = server.current_weights

    client_outputs = []

    for client in clients:

        client_outputs.append(

            client.predict_single(feature_vector)["probabilities"]

        )

    global_models = aggregate_predictions(

        [{"probabilities": p} for p in client_outputs]

    )["global_models"]

    probabilities = {

        model: global_models[model]["probability"]

        for model in global_models

    }

    probability, prediction = compute_weighted_prediction(

        probabilities,
        final_weights

    )

    # =====================================================
    # Heart Disease Risk Calculation
    # =====================================================
    diabetes_probability = probability * 100

    heart_score, heart_risk = calculate_heart_risk(
        diabetes_probability,
        patient["age"],
        patient["bmi"],
        patient["hypertension"]
    )

    return render_template(

        "result.html",

        prediction=prediction,

        probability=round(diabetes_probability, 2),

        weights=final_weights,

        models=global_models,

        heart_score=heart_score,

        heart_risk=heart_risk

    )


if __name__ == "__main__":

    app.run(debug=True)