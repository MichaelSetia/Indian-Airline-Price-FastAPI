from contextlib import asynccontextmanager
from fastapi import FastAPI
from App.predictor import Predictor

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor =  Predictor()
    yield
    
    
app = FastAPI(title="Indian Airline Price Prediction API", lifespan=lifespan)

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}