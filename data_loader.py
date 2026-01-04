import pandas as pd
import numpy as np

def load_and_preprocess_data(path_stock, path_vix):
    print("=== 1. PREPARING DATA ===")

    # 1. Loading data and merging
    df_s = pd.read_csv(path_stock, parse_dates=['Date'], index_col='Date')
    df_v = pd.read_csv(path_vix, parse_dates=['Date'], index_col='Date')
    df_v = df_v[['Close', 'High']] 
    df_v = df_v.rename(columns={'Close': 'VIX', 'High': 'VIX_High'})
    df = df_s.join(df_v, how='inner')

    # 2. Target
    df['Return'] = 100.0 * np.log(df['Close'] / df['Close'].shift(1))
    df['Realized_Vol'] = np.abs(df['Return'])

    # 3. Inputs for EGARCH (PyTorch)
    # A. Garman-Klass : Intraday volatility + gaps
    log_hl = np.log(df['High'] / df['Low'])
    log_co = np.log(df['Close'] / df['Open'])
    gk = 0.5 * log_hl**2 - (2*np.log(2)-1) * log_co**2
    df['GK_Log'] = np.log(gk * 10000 + 1e-6)

    # B. VIX Macro
    # we need to normalize, so that the algo doesn't need to manage too large spreads 
    # (daily volatility with annualized volatility)
    df['VIX_Log'] = np.log(df['VIX']**2 / 252 + 1e-6) 

    # C. sign of the return
    df['Sign'] = np.sign(df['Return'])

    # 4. XGBoosst inputs
    # RSI (relative strength index) calculation
    df['RSI'] = 100 - (100 / (1 + df['Return'].rolling(14).apply(lambda x: x[x>0].sum()/abs(x[x<0].sum()) if abs(x[x<0].sum()) > 0 else 1)))
    df['Vol_MA_20'] = df['Realized_Vol'].rolling(20).mean()

    # --- lookahead bias management---
    # XGboost can only have access to yesterday data, so we need to create lagged columns
    df['XGB_RSI'] = df['RSI'].shift(1)
    df['XGB_VIX'] = df['VIX'].shift(1)
    df['XGB_Vol_MA'] = df['Vol_MA_20'].shift(1)
    df['VIX_Panic'] = (df['VIX_High'] - df['VIX']) / df['VIX']
    df['XGB_VIX_Panic'] = df['VIX_Panic'].shift(1)
    
    df.dropna(inplace=True)
    
    print(f"Loaded data : {len(df)} days.")
    return df