from flask import Flask, render_template, request
import pickle

# Flask app
app = Flask(
    __name__,
    static_folder="static",
    template_folder="templates"
)

# Load trained model
model = pickle.load(open("model/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction route
@app.route("/predict", methods=["POST"])
def predict():

    message = request.form["message"]

    # Convert text into numerical features
    message_vector = vectorizer.transform([message])

    # Predict
    prediction = model.predict(message_vector)[0]

    if prediction == 1:
        result = "Spam Email ❌"
    else:
        result = "Not Spam Email ✅"

    return render_template(
        "index.html",
        prediction=result
    )


# Run application
if __name__ == "__main__":
    app.run(debug=True)