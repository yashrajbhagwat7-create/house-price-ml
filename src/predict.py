import joblib
import pandas as pd

model_path = 'models/house_price_model.joblib'

def predict_price(house_features:dict) ->float:
    pipeline = joblib.load(model_path)


    input_df = pd.DataFrame([house_features])

    predictions = pipeline.predict(input_df)[0]
    

    return round(float(predictions),4)

if __name__ == "__main__":
    sample_house = {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.9841,
        "AveBedrms": 1.0238,
        "Population": 322.0,
        "AveOccup": 2.5556,
        "Latitude": 37.88,
        "Longitude": -122.23,
    }

    price = predict_price(sample_house)
    print(f"Predicted House Value (in $100k): ${price}")    
