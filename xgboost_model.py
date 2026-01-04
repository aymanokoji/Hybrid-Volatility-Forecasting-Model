from xgboost import XGBRegressor
import pandas as pd

class XGBoostCorrector:
    def __init__(self):
        # 4. booster training, depth=3 to avoid overfitting 
        self.model = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05)
        self.features = ['XGB_RSI', 'XGB_VIX', 'XGB_Vol_MA', 'XGB_VIX_Panic', 'Pred_Base']
        self.target = 'Residual'

    def fit(self, X_train, y_train):
        print("\n=== Step 2 : Training XGBoost corrector ===")
        self.model.fit(X_train, y_train)
        
        print("\n--- IMPORTANCE DES VARIABLES ---")
        importance = pd.DataFrame({
            'Feature': self.features,
            'Importance': self.model.feature_importances_
        }).sort_values(by='Importance', ascending=False)
        print(importance)
        print("--------------------------------\n")

    def predict(self, X_test):
        return self.model.predict(X_test)

    def prepare_features(self, df):
        return df[self.features]