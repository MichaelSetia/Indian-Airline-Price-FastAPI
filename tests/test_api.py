import pytest
from fastapi.testclient import TestClient

from app.main import app

VALID = {
    "airline": "Vistara", "source_city": "Delhi", "destination_city": "Mumbai",
    "departure_time": "Morning", "arrival_time": "Afternoon", "stops": "zero",
    "class": "Economy", "duration": 2.17, "days_left": 20,
}

@pytest.fixture(scope="module")
def client() :
    with TestClient(app) as test_client :
        yield test_client
        
        
def test_health(client) :
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {'status':'ok'}
    
    
def test_predict_golden_value(client) :
    response = client.post('/predict', json=VALID)
    body = response.json()
    assert response.status_code == 200
    assert body["predicted_price"] == pytest.approx(2688.2, abs=0.01)
    assert body["currency"] == "INR"
    
    
    
INVALID_VALUES = [
    ("class", "economy"),
    ("airline", "Garuda"),
    ("stops", "three"),
    ("duration", -5),
    ("duration", 100),
    ("days_left", 0),
    ("days_left", 50),
    ("days_left", "abc"),
]


@pytest.mark.parametrize("field, value", INVALID_VALUES)
def test_predict_reject_invalid_value(client, field, value):
    response =client.post('/predict', json={**VALID, field:value})
    assert response.status_code == 422


def test_predict_reject_missing_value(client) :
    payload = {key: val for key, val in VALID.items() if key != "airline"}
    assert client.post('/predict',json=payload).status_code == 422
    
def test_predict_reject_extra_field(client):
    assert client.post('/predict',json={**VALID,"price":1000}).status_code == 422

def test_predict_reject_same_city(client):
    response = client.post('/predict', json={**VALID, "destination_city":"Delhi"})
    assert response.status_code == 422
    assert "must differ" in response.json()["detail"]
