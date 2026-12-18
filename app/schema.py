from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

Airline = Literal["AirAsia", "Air_India", "GO_FIRST", "Indigo", "SpiceJet", "Vistara"]
City = Literal["Bangalore", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai"]
TimeSlot = Literal["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]

class PredictRequest(BaseModel) :
    model_config = ConfigDict(extra="forbid")
    
    airline: Airline
    source_city: City
    destination_city: City
    departure_time: TimeSlot
    arrival_time: TimeSlot
    stops: Literal["zero", "one", "two_or_more"]
    class_: Literal["Economy", "Business"] = Field(alias="class")
    duration: float = Field(ge=0.83, le=49.83)
    days_left: int = Field(ge=1, le=49)

    
class PredictResponse(BaseModel):
    predicted_price: float
    currency: str