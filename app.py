from flask import Flask, render_template, request
from ml_model import train_model, predict_price

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    message = ""
    prediction = None

    if request.method == "POST":

        # Train model
        if "dataset" in request.files:
            file = request.files["dataset"]
            train_model(file)
            message = "✅ Model trained successfully!"

        # Predict
        if "area" in request.form:
            area = float(request.form["area"])
            bedrooms = float(request.form["bedrooms"])
            prediction = predict_price(area, bedrooms)

    return render_template(
        "index.html",
        message=message,
        prediction=prediction
    )

if __name__ == "__main__":
    app.run(debug=True)
