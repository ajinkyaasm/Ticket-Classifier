from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import joblib

BASE_PATH = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_PATH / "ticket_classifier_model.pkl"
VECTOR_PATH = BASE_PATH / "ticket_classifier_vectorizer.pkl"

model = None
vectorizer = None
if MODEL_PATH.exists() and VECTOR_PATH.exists():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTOR_PATH)


class InputIn(BaseModel):
    ticket_text: str


class Response(BaseModel):
    category: str


app = FastAPI()


@app.post("/predict", response_model=Response)
def predict(text: InputIn):
    if not text.ticket_text:
        raise HTTPException(status_code=400, detail="Ticket filed should not be empty.")

    if model is None or vectorizer is None:
        raise HTTPException(status_code=503, detail="Classifier model is not loaded.")

    # Model code here
    new_vec = vectorizer.transform([text.ticket_text])
    predict_category = model.predict(new_vec)[0]
    return Response(category=predict_category)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
