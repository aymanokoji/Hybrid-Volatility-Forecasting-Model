# Hybrid Volatility Forecasting Model 

**Chimera** is a quantitative research project designed to forecast the realized volatility of the Nasdaq-100 (QQQ). It implements a hybrid architecture combining **Econometrics (EGARCH)** for baseline estimation and **Machine Learning (XGBoost)** for residual correction.

> **Objective:** Outperform traditional GARCH models by capturing non-linear market regimes and structural breaks using contextual data (VIX, RSI, Panic spread).

## 🏗 Architecture

The model operates in a two-stage "Base + Correction" framework:

### 1. The Physics Engine (PyTorch)
A custom implementation of **EGARCH(1,1)** (Exponential Generalized Autoregressive Conditional Heteroskedasticity).
* **Why EGARCH?** Unlike standard GARCH, it models the asymmetry of volatility (leverage effect) : market reacts differently to positive and negative shocks
* **Implementation:** Fully differentiable variance loop using `torch.autograd` for Maximum Likelihood Estimation (MLE).
* **Inputs:** Garman-Klass volatility (using high, low, open and close for intraday behavior), VIX Macro, and Return Sign.

### 2. The Corrector (XGBoost)
A Gradient Boosting Regressor trained on the **residuals** (errors) of the EGARCH model.
* **Goal:** Identify market regimes where the EGARCH model is structurally biased (under/over-estimation).
* **Features:** Lagged RSI, VIX Panic Spread (High-Close), and Volatility Moving Averages.

$$\text{Prediction}_{final} = \text{EGARCH}_{base} + \text{XGBoost}_{correction}$$

## 📂 Project Structure


```bash
Chimera_Project/
│
├── data_loader.py      # ETL Pipeline: Data ingestion, Garman-Klass calculation, Feature Engineering
├── egarch_model.py     # Core Physics: Custom PyTorch Module for the EGARCH logic
├── chimera_model.py    # ML Logic: XGBoost wrapper for residual learning
├── main.py             # Orchestrator: Training loop, Evaluation, and Live Prediction
├── requirements.txt    # Dependencies
└── adjusted_data/      # Folder containing QQQ.csv and ^VIX.csv