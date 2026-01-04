import torch
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error

# local
from data_loader import load_and_preprocess_data
from egarch_model import EgarchModel
from xgboost_model import ChimeraCorrector

# --- CONFIGURATION ---
PATH_STOCK = r"..\market_data_downloader\DATABASE\adjusted_data\QQQ.csv"   
PATH_VIX = r"..\market_data_downloader\DATABASE\adjusted_data\VIX.csv"   
TEST_DAYS = 252  # last year
EPOCHS = 400     # number of learning steps
LR = 0.01        # learning rate

def main():
    # 1. Load Data
    df = load_and_preprocess_data(PATH_STOCK, PATH_VIX)

    # 2. Prepare Tensors for EGARCH
    gk_tensor = torch.tensor(df['GK_Log'].values, dtype=torch.float32)
    vix_tensor = torch.tensor(df['VIX_Log'].values, dtype=torch.float32)
    sign_tensor = torch.tensor(df['Sign'].values, dtype=torch.float32)
    returns_tensor = torch.tensor(df['Return'].values, dtype=torch.float32)

    # 3. Train EGARCH
    egarch = EgarchModel(lr=LR, epochs=EPOCHS)
    egarch.fit(gk_tensor, vix_tensor, sign_tensor, returns_tensor)
    
    # 4. Generate Base Prediction
    df['Pred_Base'] = egarch.predict(gk_tensor, vix_tensor, sign_tensor)

    # 5. Prepare XGBoost Target & Split
    # XGBOOST target = what happened minus what GARCH predicted
    df['Residual'] = df['Realized_Vol'] - df['Pred_Base']

    split_index = len(df) - TEST_DAYS
    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:].copy()

    # 6. Train XGBoost Corrector
    corrector = ChimeraCorrector()
    X_train = corrector.prepare_features(train_df)
    y_train = train_df['Residual']
    corrector.fit(X_train, y_train)

    # 7. Predictions & Evaluation
    X_test = corrector.prepare_features(test_df)
    correction = corrector.predict(X_test)
    
    print("\n=== 4. RESULTS ===")
    test_df['Correction'] = correction
    test_df['Pred_Final'] = test_df['Pred_Base'] + test_df['Correction']

    # in the case where XGboost correction is higher or equal to the base_pred of garch...
    test_df['Pred_Final'] = test_df['Pred_Final'].clip(lower=0.1)

    # performance (MAE rather than MSE because MSE can skew the results with days where volatility spikes)
    mae_base = mean_absolute_error(test_df['Realized_Vol'], test_df['Pred_Base'])
    mae_final = mean_absolute_error(test_df['Realized_Vol'], test_df['Pred_Final'])
    gain = (mae_base - mae_final) / mae_base * 100

    print(f"Testing period :{TEST_DAYS}")
    print("-" * 40)
    print(f"Mean error (GARCH alone) : {mae_base:.5f}")
    print(f"Mean error (Chimera)     : {mae_final:.5f}")
    print("-" * 40)
    print(f"accuracy gain : +{gain:.2f}%")

    test_df.to_csv("chimera_results.csv")
    print("\nFichier 'chimera_results.csv' généré.")

    # 8. Next Day Prediction Logic
    print("\n=== 5. predicting following day ===")
    
    # Get last PyTorch state for GARCH
    with torch.no_grad():
        log_vars = egarch.calculate_variance(gk_tensor, vix_tensor, sign_tensor)
        last_log_var = log_vars[-1]

    next_pred_base = egarch.predict_next_day(
        last_gk=gk_tensor[-1], 
        last_vix=vix_tensor[-1], 
        last_sign=sign_tensor[-1], 
        last_log_var=last_log_var
    )

    # Get last features for XGBoost
    last_features = pd.DataFrame([{
        'XGB_RSI': df['RSI'].iloc[-1],      
        'XGB_VIX': df['VIX'].iloc[-1],      
        'XGB_Vol_MA': df['Vol_MA_20'].iloc[-1], 
        'XGB_VIX_Panic': df['VIX_Panic'].iloc[-1], 
        'Pred_Base': next_pred_base         
    }])
    
    next_correction = corrector.predict(last_features)[0]
    next_pred_final = max(0.1, next_pred_base + next_correction)

    print(f"--- NEXT DAY PREDICTION ---")
    print(f"Base GARCH   : {next_pred_base:.4f}%")
    print(f"Adjustment   : {next_correction:.4f}%")
    print(f"Estimated Volatility: {next_pred_final:.4f}%")
    print(f"Likelihood zone (1 sigma) : +/- {next_pred_final:.2f}%")

if __name__ == "__main__":
    main()