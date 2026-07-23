"""
Automated Proprietary Index Rebalancing Engine with Volatility Control & Turnovers Constraints
"""

import numpy as np
import pandas as pd

class IndexRebalanceEngine:
    """Orchestrates periodic index weight rebalancing and volatility targeting."""
    
    def __init__(self, target_vol: float = 0.10, max_weight: float = 0.25):
        self.target_vol = target_vol
        self.max_weight = max_weight

    def optimize_weights(self, covariance_matrix: np.ndarray, expected_returns: np.ndarray) -> np.ndarray:
        """Inverse Variance / Minimum Variance allocation with capping."""
        inv_diag = 1.0 / np.diag(covariance_matrix)
        weights = inv_diag / np.sum(inv_diag)
        
        # Apply capping constraint
        weights = np.minimum(weights, self.max_weight)
        weights = weights / np.sum(weights)
        return weights

    def apply_volatility_control(self, raw_weights: np.ndarray, asset_returns: pd.DataFrame, window: int = 63) -> pd.DataFrame:
        """Apply volatility targeting multiplier to maintain index vol around target_vol."""
        portfolio_returns = (asset_returns * raw_weights).sum(axis=1)
        rolling_vol = portfolio_returns.rolling(window=window).std() * np.sqrt(252)
        
        # Volatility leverage factor (capped at 150%)
        leverage_factor = np.minimum(self.target_vol / rolling_vol.fillna(self.target_vol), 1.50)
        
        rebalanced_returns = portfolio_returns * leverage_factor.shift(1)
        return pd.DataFrame({
            "unscaled_return": portfolio_returns,
            "rolling_vol": rolling_vol,
            "leverage_factor": leverage_factor,
            "rebalanced_return": rebalanced_returns
        }).dropna()
