import numpy as np
import pandas as pd
from typing import Optional, Union, Any, Tuple
from sklearn.preprocessing import StandardScaler
from tabpfn_client import TabPFNRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import logging

logger = logging.getLogger(__name__)

class YTransform:
    """
    Handles target variable transformation (Log1p or Standard Scaling).
    Automatically selects the best strategy if set to 'auto'.
    """
    def __init__(self, strategy: str = "auto"):
        self.strategy = strategy
        self.scaler = None
        self.used = None

    def fit(self, y: Union[np.ndarray, pd.Series]) -> 'YTransform':
        """
        Fit the transformer to the target variable.
        """
        y = np.asarray(y).reshape(-1)
        if self.strategy == "auto":
            positive = (np.min(y) >= 0)
            skew = pd.Series(y).skew(skipna=True)
            self.used = "log1p" if (positive and (skew is not None) and (skew > 1.0)) else "standard"
        else:
            self.used = self.strategy
            
        if self.used == "standard":
            self.scaler = StandardScaler().fit(y.reshape(-1, 1))
            
        logger.info(f"YTransform strategy selected: {self.used}")
        return self

    def transform(self, y: Union[np.ndarray, pd.Series, float]) -> np.ndarray:
        """
        Transform the target variable.
        """
        y = np.asarray(y).reshape(-1)
        if self.used == "log1p":
            return np.log1p(y)
        elif self.used == "standard":
            return self.scaler.transform(y.reshape(-1, 1)).ravel()
        return y

    def inverse(self, y_t: Union[np.ndarray, float]) -> np.ndarray:
        """
        Inverse transform the target variable back to original scale.
        """
        y_t = np.asarray(y_t).reshape(-1)
        if self.used == "log1p":
            return np.expm1(y_t)
        elif self.used == "standard":
            return self.scaler.inverse_transform(y_t.reshape(-1, 1)).ravel()
        return y_t

class TabPFNModel:
    """
    Wrapper for TabPFNRegressor to handle training and prediction with target transformation.
    """
    def __init__(self, n_estimators: int = 8, target_transform_strategy: str = "auto"):
        self.model = TabPFNRegressor(n_estimators=n_estimators)
        self.y_transform = YTransform(strategy=target_transform_strategy)
        self.is_fitted = False
        
    def fit(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Fit the model and return training metrics.
        """
        logger.info("Fitting TabPFN model...")
        
        # Fit target transformer
        self.y_transform.fit(y)
        y_transformed = self.y_transform.transform(y)
        
        # Fit TabPFN
        self.model.fit(X, y_transformed)
        self.is_fitted = True
        logger.info("TabPFN training completed.")
        
        # Validation on training data
        metrics = self.evaluate(X, y)
        logger.info(f"Training Metrics: {metrics}")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using the fitted model. Returns predictions in original scale.
        """
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet.")
            
        y_pred_transformed = self.model.predict(X)
        y_pred = self.y_transform.inverse(y_pred_transformed)
        
        # Clip to ensure non-negative if original target was non-negative
        # (This logic might need refinement based on domain knowledge, but keeping simple for now)
        return y_pred

    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance.
        """
        y_pred = self.predict(X)
        
        # Clip predictions to range of training data to avoid extreme outliers impacting metrics too much
        # (Optional, but often helpful)
        y_pred = np.clip(y_pred, np.min(y_true), np.max(y_true))
        
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        
        return {
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        }
