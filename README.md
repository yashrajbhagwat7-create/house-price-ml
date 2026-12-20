# California House Price Prediction API

An end-to-end, production-style Machine Learning service that predicts California median house values using a `scikit-learn` pipeline served via **FastAPI** and verified with **pytest**.

## Project Structure

```text
house-price-ml/
├── models/                  # Saved model artifacts (ignored in Git)
├── src/
│   ├── __init__.py
│   ├── train.py             # Trains preprocessing + Random Forest pipeline
│   ├── predict.py           # Loads serialized model for inference
│   └── app.py               # FastAPI web service with Pydantic validation
├── tests/
│   └── test_api.py          # Automated endpoint and schema validation tests
├── Dockerfile               # Container configuration for deployment
├── requirements.txt         # Pinned Python dependencies
└── README.md
```

## Quickstart

### 1. Clone & Set Up Environment
```bash
git clone https://github.com<your-username>/house-price-ml.git
cd house-price-ml
python -m venv venv

# Activate virtual environment:
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Train the Model
Fetches the California Housing dataset, trains the `SimpleImputer` + `StandardScaler` + `RandomForestRegressor` pipeline, logs validation MAE, and saves the artifact to `models/`:
```bash
python src/train.py
```

### 3. Run the Prediction API
Start the local FastAPI server:
```bash
python -m uvicorn src.app:app --reload
```
Open your browser to **`http://127.0.0`** to test the interactive Swagger UI.

#### Sample Request (`POST /predict`)
```json
{
  "MedInc": 8.3252,
  "HouseAge": 41.0,
  "AveRooms": 6.9841,
  "AveBedrms": 1.0238,
  "Population": 322.0,
  "AveOccup": 2.5556,
  "Latitude": 37.88,
  "Longitude": -122.23
}
```

#### Sample Response
```json
{
  "predicted_value_100k": 4.2862
}
```
*(Note: Target values are in units of $100,000, so `4.2862` represents **$428,620**.)*

### 4. Run Automated Tests
```bash
python -m pytest -v
```
