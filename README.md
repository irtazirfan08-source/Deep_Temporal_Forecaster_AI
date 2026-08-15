# 📈 Deep_Temporal_Forecaster_AI

A Deep Learning Time-Series Forecasting and Anomaly Detection Engine built with PyTorch, implementing **PatchTST-style Temporal Patch Tokenization** and **Channel-Independent Multi-Head Self-Attention**.

---

## 🌟 Architecture & Capabilities

- **Temporal Patching**: Converts raw multi-channel continuous sequence windows into sub-series patch tokens.
- **Channel Independence**: Shares attention weights across univariate channels while isolating distinct feature dynamics.
- **Dual Head Architecture**:
  - **Multi-Step Horizon Forecaster**: Generates multi-step ahead continuous trajectories.
  - **Reconstruction Anomaly Detector**: Computes residual reconstruction loss to identify anomalous spikes (e.g., sudden power dropouts, thermal runaways).
- **FastAPI Deployment**: High-throughput REST API with automated validation schemas.

---

## 🚀 Quickstart

### 1. Installation

```bash
git clone [https://github.com/irtazirfan08-source/Deep_Temporal_Forecaster_AI.git](https://github.com/irtazirfan08-source/Deep_Temporal_Forecaster_AI.git)
cd Deep_Temporal_Forecaster_AI
pip install -r requirements.txt