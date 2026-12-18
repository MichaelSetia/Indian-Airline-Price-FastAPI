from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.predictor import Predictor
from fastapi import FastAPI, HTTPException, Request

from app.predictor import InvalidErrorInput
from app.schema import PredictRequest, PredictResponse
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor =  Predictor()
    yield
    
    
app = FastAPI(title="Indian Airline Price Prediction API", lifespan=lifespan)

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request)-> PredictResponse:
    try:
        price = request.app.state.predictor.predict(payload.model_dump(by_alias=True))
    except InvalidErrorInput as error :
        raise HTTPException(status_code=422, detail=str(error))
    return PredictResponse(predicted_price=round(price, 2), currency="INR")