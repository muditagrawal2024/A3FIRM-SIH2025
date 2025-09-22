from fastapi import FastAPI, HTTPException
from app.models.schemas import RiskRequest, RiskResponse
from app.models.risk_engine import GPSRiskEngine
from datetime import datetime
from app.utils.geo_utils import GeofenceEngine

app = FastAPI(title="GPS Risk Engine", version="2.0.0")

# Initialize the risk engine (we'll create this next)
risk_engine = GPSRiskEngine()

@app.post("/predict_risk", response_model=dict)
async def predict_risk(request: RiskRequest):
    """Main endpoint for GPS anomaly detection"""
    try:
        result = risk_engine.evaluate_risk(request)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "ok", "timestamp": datetime.utcnow()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

# Add after existing routes
@app.post("/admin/hazards")
async def update_hazards(hazards: dict):
    """Admin endpoint to update dynamic hazard overlays"""
    try:
        hazard_features = hazards.get('features', [])
        risk_engine.geofence_engine.update_hazard_overlays(hazard_features)
        return {
            "status": "success",
            "hazards_updated": len(hazard_features),
            "timestamp": datetime.utcnow()
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/admin/status")
async def get_system_status():
    """Get system status and loaded geofences"""
    return {
        "model_version": risk_engine.model_version,
        "geofence_version": risk_engine.geofence_version,
        "loaded_geofences": {
            "restricted_zones": len(risk_engine.geofence_engine.restricted_zones),
            "safe_corridors": len(risk_engine.geofence_engine.safe_corridors),
            "active_hazards": len(risk_engine.geofence_engine.hazard_overlays)
        },
        "thresholds": risk_engine.thresholds
    }

@app.post("/admin/train_model")
async def train_ml_model(contamination: float = 0.1):
    """Admin endpoint to retrain the ML model"""
    try:
        metrics = risk_engine.ml_detector.train(contamination=contamination)
        return {
            "status": "success",
            "metrics": metrics,
            "timestamp": datetime.utcnow()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
