"""
Forecaster & Anomaly Scoring Execution Engine
Coordinates training, multi-step forecasting, and residual anomaly scoring.
"""

from typing import Dict, Any, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from model_patch_transformer import PatchTemporalTransformer
from data_processor import TimeSeriesDataProcessor


class DeepForecasterEngine:
    def __init__(self, seq_len: int = 96, pred_len: int = 24, num_features: int = 3):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.feature_names = ["temperature_c", "power_kw", "pressure_kpa"]

        self.processor = TimeSeriesDataProcessor(seq_len=seq_len, pred_len=pred_len)
        self.model = PatchTemporalTransformer(
            seq_len=seq_len,
            pred_len=pred_len,
            num_features=num_features,
            patch_len=16,
            stride=8,
            d_model=64,
            n_heads=4,
            num_layers=2
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def train_baseline_model(self, epochs: int = 5, batch_size: int = 32) -> Dict[str, Any]:
        """Trains the Patch Transformer on synthetic multivariate sensor series."""
        df = self.processor.generate_synthetic_telemetry(total_timesteps=1200)
        norm_data = self.processor.fit_transform(df, self.feature_names)
        
        x_train, y_train = self.processor.create_sliding_windows(norm_data)
        dataset = TensorDataset(x_train, y_train)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.MSELoss()

        self.model.train()
        epoch_losses = []

        for epoch in range(epochs):
            batch_loss = 0.0
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()

                forecast, recon = self.model(bx)
                loss_forecast = criterion(forecast, by)
                loss_recon = criterion(recon, bx)
                
                total_loss = loss_forecast + 0.5 * loss_recon
                total_loss.backward()
                optimizer.step()
                batch_loss += total_loss.item()

            avg_loss = batch_loss / len(loader)
            epoch_losses.append(round(avg_loss, 5))

        return {
            "status": "Trained",
            "epochs_completed": epochs,
            "final_loss": epoch_losses[-1],
            "loss_history": epoch_losses
        }

    def predict_and_detect_anomalies(self, recent_sequence: List[List[float]], anomaly_threshold_std: float = 2.5) -> Dict[str, Any]:
        """
        Executes future forecasting horizon prediction and computes reconstruction anomaly metrics.
        """
        self.model.eval()
        raw_input = np.array(recent_sequence, dtype=np.float32)

        if raw_input.shape[0] != self.seq_len or raw_input.shape[1] != self.num_features:
            raise ValueError(f"Expected input shape [{self.seq_len}, {self.num_features}], received {raw_input.shape}")

        # Normalize input
        norm_input = (raw_input - self.processor.mean) / self.processor.std
        tensor_input = torch.tensor(norm_input, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            forecast_norm, recon_norm = self.model(tensor_input)

        # Denormalize outputs
        forecast_raw = self.processor.inverse_transform(forecast_norm.squeeze(0).cpu().numpy())
        recon_raw = self.processor.inverse_transform(recon_norm.squeeze(0).cpu().numpy())

        # Anomaly scoring: Residual error between input sequence and reconstruction
        residual = np.abs(raw_input - recon_raw)
        channel_anomaly_scores = np.mean(residual, axis=0).tolist()
        overall_anomaly_score = float(np.mean(residual))

        is_anomaly = overall_anomaly_score > (np.mean(self.processor.std) * anomaly_threshold_std * 0.3)

        return {
            "is_anomaly_detected": bool(is_anomaly),
            "overall_anomaly_score": round(overall_anomaly_score, 4),
            "channel_anomaly_scores": {
                name: round(score, 4) for name, score in zip(self.feature_names, channel_anomaly_scores)
            },
            "forecast_horizon_steps": self.pred_len,
            "forecast_summary": {
                name: {
                    "next_step_val": round(float(forecast_raw[0, idx]), 2),
                    "horizon_mean": round(float(np.mean(forecast_raw[:, idx])), 2),
                    "horizon_min": round(float(np.min(forecast_raw[:, idx])), 2),
                    "horizon_max": round(float(np.max(forecast_raw[:, idx])), 2)
                }
                for idx, name in enumerate(self.feature_names)
            }
        }