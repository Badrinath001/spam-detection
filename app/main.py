from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# ----------------------------
# Load trained model
# ----------------------------
model = joblib.load("models/spam_classifier.pkl")

# ----------------------------
# Create FastAPI app
# ----------------------------
app = FastAPI()
# ----------------------------
# Input format (request body)
# ----------------------------
class Message(BaseModel):
    text: str

# ----------------------------
# Prediction route
# ----------------------------
@app.post("/predict")
def predict(message: Message):
    prediction = model.predict([message.text])

    result = "spam" if prediction[0] == 1 else "not spam"

    return {
        "input": message.text,
        "prediction": result
    }