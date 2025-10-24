# Import necessary libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import numpy as np
from typing import List

# FastAPI app instance
app = FastAPI(
    title="Iris Flower Prediction API",
    description="API for predicting iris flower species using Random Forest",
    version="1.0.0"
)

# Input model for prediction
class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Response model
class PredictionResponse(BaseModel):
    predicted_class: int
    predicted_species: str
    confidence: float

# Global variable to store the model
model = None
species_names = ['setosa', 'versicolor', 'virginica']

def train_model():
    """Train and save the iris classification model"""
    print("Starting model training...")
    
    # Load the Iris dataset
    iris = load_iris()
    X, y = iris.data, iris.target

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train a Random Forest classifier
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    # Save the model to a file
    joblib.dump(clf, 'iris_model.pkl')
    
    accuracy = clf.score(X_test, y_test)
    print(f"Model training was successful! Test accuracy: {accuracy:.4f}")
    
    return clf

@app.on_event("startup")
async def startup_event():
    """Load or train the model on startup"""
    global model
    try:
        model = joblib.load('iris_model.pkl')
        print("Loaded existing model")
    except:
        model = train_model()

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Iris Flower Prediction API",
        "endpoints": {
            "prediction": "/predict",
            "documentation": "/docs",
            "openapi": "/openapi.json"
        }
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(features: IrisFeatures):
    """
    Predict the iris flower species based on input features
    
    - **sepal_length**: Length of sepal in cm
    - **sepal_width**: Width of sepal in cm
    - **petal_length**: Length of petal in cm
    - **petal_width**: Width of petal in cm
    """
    # Prepare input data
    input_data = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]])
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    confidence = float(probabilities[prediction])
    
    return PredictionResponse(
        predicted_class=int(prediction),
        predicted_species=species_names[prediction],
        confidence=confidence
    )

if __name__ == '__main__':
    # Train the model first
    train_model()
    
    # Start FastAPI server
    print("\nStarting FastAPI server...")
    print("Swagger UI available at: http://0.0.0.0:8000/docs")
    print("Prediction API available at: http://0.0.0.0:8000/predict")
    uvicorn.run(app, host="0.0.0.0", port=8000)
