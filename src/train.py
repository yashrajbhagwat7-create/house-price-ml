import logging
from pathlib import Path
import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split 
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

#setup clean logging
logging.basicConfig(
    level=logging.INFO , format = "%(asctime)s - %(levelname)s - %(message)s"
    
) 
logger = logging.getLogger(__name__)



def train_model():
    logger.info("Fetching California Housing dataset...")
    data = fetch_california_housing(as_frame=True)
    X,y = data.data , data.target

    X_train,X_test,y_train,y_test = train_test_split(
        X, y , test_size =0.2 , random_state =42
    )
    pipeline = Pipeline(
        steps = [
            ("simpleimputer", SimpleImputer(strategy="median")),
            ("scalar",StandardScaler()),
            ("model", RandomForestRegressor(n_estimators=50,random_state=42))
        ]
    ) 

    logger.info("Training model pipeline")
    pipeline.fit(X_train,y_train)

    predictions = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test,predictions)
    logger.info(f"Validation MEan absolute error: {mae:.4f}")

    model_path =Path("models/house_price_model.joblib")
    model_path.parent.mkdir(parents=True,exist_ok = True)
    joblib.dump(pipeline,model_path)
    logger.info(f"Model saved{model_path}")

if __name__ == "__main__":
    train_model()    
