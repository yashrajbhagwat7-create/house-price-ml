from fastapi import FastAPI ,HTTPException
from pydantic import BaseModel, Field
from src.predict import predict_price


app = FastAPI(title = "Fast API House predictor",version="1.0.0")

class HouseFeatures(BaseModel):
    MedInc: float = Field(..., gt=0,description="Median income in block group")   
    HouseAge: float = Field(..., ge=0, description="Median house age in block group")
    AveRooms: float = Field(..., gt=0)
    AveBedrms: float = Field(..., gt=0)
    Population: float = Field(..., gt=0)
    AveOccup: float = Field(..., gt=0)
    Latitude: float = Field(..., ge=-90, le=90)
    Longitude: float = Field(..., ge=-180, le=180)

class Predictionresponse(BaseModel):
    predicted_value_100k:float    
#health check endpoint

@app.get("/health")    
def health_check():
    return {"status": "Healthy"}
#prediction end point

@app.post("/predict",response_model = Predictionresponse)
def predict(features:HouseFeatures):
    try:
       price = predict_price(features.model_dump())
       return Predictionresponse(predicted_value_100k=price)
    except Exception as e:
       raise HTTPException(status_code =500,detail=str(e))
       
               
