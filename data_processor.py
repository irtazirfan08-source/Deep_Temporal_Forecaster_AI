"""
Time-Series Data Processor & Synthetic Telemetry Generator
Generates realistic non-linear multivariate streams and prepares rolling tensor windows.
"""

from typing import Tuple, List, Dict, Any
import numpy as np
import pandas as pd
import torch


class TimeSeriesDataProcessor:
    def __init__(self, seq_len: int = 96, pred_len: int = 24):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.mean: np.ndarray = np.array([])
        self.std: np.ndarray = np.array([])

    def generate_synthetic_telemetry(self, total_timesteps: int = 1500) -> pd.DataFrame:
        """
        Generates 3 multivariate sensor streams:
        - Sensor_A: Temperature cycle + diurnal drift
        - Sensor_B: Power load with cyclic steps
        - Sensor_C: Pressure with stochastic Gaussian variance
        """
        t = np.linspace(0, 50, total_timesteps)

        # Stream 1: Temperature pattern
        temp = 25.0 + 8.0 * np.sin(t * 1.5) + np.random.normal(0, 0.4, total_timesteps)
        
        # Stream 2: Energy load pattern
        power = 150.0 + 40.0 * np.cos(t * 0.8) + 15.0 * np.sin(t * 3.0) + np.random.normal(0, 1.2, total_timesteps)

        # Stream 3: Pressure pattern
        pressure = 101.3 + 5.0 * np.sin(t * 0.4) + np.random.normal(0, 0.2, total_timesteps)

        # Inject intentional anomaly spikes for evaluation
        temp[350:358] += 18.0   # Extreme heat anomaly
        power[820:830] -= 90.0  # Sudden brownout power drop
        pressure[1200:1206] += 12.0  # Pressure blowout

        df = pd.DataFrame({
            "timestamp": pd.date_range(start="2026-01-01", periods=total_timesteps, freq="15min"),
            "temperature_c": temp,
            "power_kw": power,
            "pressure_kpa": pressure
        })
        return df

    def fit_transform(self, df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        """Standardizes features using Z-score normalization."""
        data = df[feature_cols].values
        self.mean = np.mean(data, axis=0)
        self.std = np.std(data, axis=0) + 1e-8
        return (data - self.mean) / self.std

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Restores normalized predictions back to real-world engineering units."""
        return (data * self.std) + self.mean

    def create_sliding_windows(self, normalized_data: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """Creates [Input_Window, Target_Window] pairs for supervised transformer training."""
        x_windows, y_windows = [], []
        total_len = len(normalized_data)

        for i in range(total_len - self.seq_len - self.pred_len + 1):
            x_windows.append(normalized_data[i : i + self.seq_len])
            y_windows.append(normalized_data[i + self.seq_len : i + self.seq_len + self.pred_len])

        return torch.tensor(np.array(x_windows), dtype=torch.float32), torch.tensor(np.array(y_windows), dtype=torch.float32)