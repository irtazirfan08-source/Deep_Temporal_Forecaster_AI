"""
Deep Temporal Forecaster AI - FastAPI REST Gateway & Test Suite
"""

import sys
import asyncio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any
import uvicorn
from forecaster_engine import DeepForecasterEngine

# Windows subprocess compatibility
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

app = FastAPI(
    title="Deep Temporal Forecaster AI API",
    description="PatchTST Transformer Time-Series Forecasting & Anomaly Detection Engine",
    version="1.0.0"
)

# Global engine instance
engine = DeepForecasterEngine()
# Pre-train baseline on startup
engine.train_baseline_model(epochs=3)


class InferenceRequest(BaseModel):
    sequence: List[List[float]] = Field(
        ...,
        description="96 timesteps of 3 features: [temperature_c, power_kw, pressure_kpa]"
    )
    anomaly_threshold: float = Field(default=2.5, ge=1.0, le=5.0)


@app.get("/")
def root():
    return {
        "service": "Deep Temporal Forecaster AI",
        "status": "Online",
        "architecture": "PatchTST Transformer",
        "input_sequence_length": engine.seq_len,
        "forecast_horizon_steps": engine.pred_len,
        "monitored_channels": engine.feature_names
    }


@app.post("/api/v1/forecast")
def run_forecast_and_anomaly_detection(payload: InferenceRequest):
    try:
        results = engine.predict_and_detect_anomalies(
            recent_sequence=payload.sequence,
            anomaly_threshold_std=payload.anomaly_threshold
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/v1/train")
def retrain_model(epochs: int = 5):
    try:
        train_result = engine.train_baseline_model(epochs=epochs)
        return train_result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    if "--test" in sys.argv:
        print("🚀 Launching Deep Temporal Forecaster Test Flight...")
        # Generate sample test sequence
        df_sample = engine.processor.generate_synthetic_telemetry(total_timesteps=96)
        sample_sequence = df_sample[engine.feature_names].values.tolist()

        result = engine.predict_and_detect_anomalies(sample_sequence)
        print("✅ Inference Successful!")
        print(f"   • Anomaly Detected: {result['is_anomaly_detected']}")
        print(f"   • Anomaly Score: {result['overall_anomaly_score']}")
        print(f"   • Forecast Summary: {result['forecast_summary']}")
    else:
        uvicorn.run(app, host="127.0.0.1", port=8000)