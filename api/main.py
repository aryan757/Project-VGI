"""
FastAPI application for NASA Asteroids Classification
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, List
import sys
import os

# Add parent directory to path to import from src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.predictor import Predictor
import config

# Initialize FastAPI app
app = FastAPI(
    title=config.API_TITLE,
    version=config.API_VERSION,
    description="API for predicting whether an asteroid is hazardous or not"
)

# Initialize predictor (will load model on startup)
predictor = None


class AsteroidFeatures(BaseModel):
    """
    Pydantic model for asteroid features input
    Note: The actual features will depend on the dataset
    This is a template - update with actual feature names
    """
    features: Dict[str, float] = Field(
        ...,
        description="Dictionary of asteroid features (feature_name: value)",
        example={
            "Est Dia in KM(min)": 0.5,
            "Est Dia in KM(max)": 1.2,
            "Relative Velocity km per sec": 15.3,
            "Miss Dist.(kilometers)": 50000000.0,
            # Add more features as needed
        }
    )
    
    class Config:
        schema_extra = {
            "example": {
                "features": {
                    "Est Dia in KM(min)": 0.5,
                    "Est Dia in KM(max)": 1.2,
                    "Relative Velocity km per sec": 15.3,
                    "Miss Dist.(kilometers)": 50000000.0
                }
            }
        }


class PredictionResponse(BaseModel):
    """Response model for predictions"""
    hazardous: int = Field(..., description="0 = Not Hazardous, 1 = Hazardous")
    probability: float = Field(..., description="Probability of being hazardous (0-1)")
    confidence: float = Field(..., description="Confidence in the prediction (0-1)")
    
    class Config:
        schema_extra = {
            "example": {
                "hazardous": 1,
                "probability": 0.87,
                "confidence": 0.87
            }
        }


@app.on_event("startup")
async def startup_event():
    """
    Load the model and scaler when the API starts
    """
    global predictor
    
    try:
        predictor = Predictor()
        predictor.load_all()
        print("✓ Model and scaler loaded successfully")
    except Exception as e:
        print(f"✗ Error loading model: {str(e)}")
        print("  Make sure to train the model first by running: python run.py")


@app.get("/")
async def root():
    """
    Root endpoint - API information
    """
    return {
        "message": "NASA Asteroids Classification API",
        "version": config.API_VERSION,
        "endpoints": {
            "/predict": "POST - Make a prediction for a single asteroid",
            "/health": "GET - Check API health status",
            "/docs": "GET - Interactive API documentation"
        }
    }


@app.get("/health")
async def health_check():
    """
    Health check endpoint
    """
    model_loaded = predictor is not None and predictor.model is not None
    scaler_loaded = predictor is not None and predictor.scaler is not None
    
    return {
        "status": "healthy" if (model_loaded and scaler_loaded) else "unhealthy",
        "model_loaded": model_loaded,
        "scaler_loaded": scaler_loaded
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(asteroid: AsteroidFeatures):
    """
    Make a prediction for a single asteroid
    
    Args:
        asteroid: AsteroidFeatures object with feature values
        
    Returns:
        PredictionResponse with prediction results
    """
    if predictor is None or predictor.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first."
        )
    
    try:
        # Make prediction
        result = predictor.predict_single(asteroid.features)
        
        return PredictionResponse(
            hazardous=result['hazardous'],
            probability=result['probability'],
            confidence=result['confidence']
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )


@app.post("/predict/batch")
async def predict_batch(asteroids: List[AsteroidFeatures]):
    """
    Make predictions for multiple asteroids
    
    Args:
        asteroids: List of AsteroidFeatures objects
        
    Returns:
        List of prediction results
    """
    if predictor is None or predictor.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first."
        )
    
    try:
        # Extract features from all asteroids
        features_list = [asteroid.features for asteroid in asteroids]
        
        # Make predictions
        results = predictor.predict_batch(features_list)
        
        return {
            "count": len(results),
            "predictions": results
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    
    # Run the API
    uvicorn.run(
        app,
        host=config.API_HOST,
        port=config.API_PORT,
        log_level="info"
    )
