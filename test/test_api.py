from fastapi.testclient import TestClient
from src.app import app

client = TestClient(app)


def test_health_Check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() =={"status":"Healthy"}

def test_input_check():
    payload ={
        "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.9841,
                "AveBedrms": 1.0238,
                "Population": 322.0,
                "AveOccup": 2.5556,
                "Latitude": 37.88,
                "Longitude": -122.23,
                
    }
    response = client.post("/predict",json = payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_value_100k" in data
    assert isinstance(data["predicted_value_100k"],float) 
    assert data["predicted_value_100k"]>0


def test_invalid_input():
    bad_payload={
        "MedInc": -5.0,
                "HouseAge": 41.0,
                "AveRooms": 6.9841,
                "AveBedrms": 1.0238,
                "Population": 322.0,
                "AveOccup": 2.5556,
                "Latitude": 37.88,
                "Longitude": -122.23,
    }
    response = client.post("/predict",json = bad_payload)
    assert response.status_code ==422
    
           
