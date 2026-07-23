import numpy as np
import pandas as pd
from src.pricers import BlackScholesPricer
from src.rebalancer import IndexRebalanceEngine

def run_demo():
    print("=== Societe Generale CIB - Exotic Equity Derivatives Pricing & Rebalancing ===")
    
    # 1. Autocallable Phoenix Structuring & Pricing Demo
    S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.03, 0.22
    pricer = BlackScholesPricer(S0=S0, K=K, T=T, r=r, sigma=sigma)
    
    vanilla = pricer.vanilla_call()
    print(f"Vanilla Call Price (BS): {vanilla:.4f}")
    
    autocall_res = pricer.monte_carlo_autocall(barrier=1.0, coupon=0.08, n_sims=30000)
    print(f"Autocallable Note Price: {autocall_res['autocall_price']:.4f} (+/- {autocall_res['std_error']:.4f})")
    print(f"Autocall Probability: {autocall_res['autocall_prob']*100:.2f}% | Avg Duration: {autocall_res['avg_redemption_time_years']:.2f} yrs")
    
    # 2. Proprietary Index Rebalancing Demo
    print("\n=== Proprietary Index Vol-Control Rebalancing ===")
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=252, freq="B")
    returns_df = pd.DataFrame(
        np.random.multivariate_normal([0.0005]*4, np.array([
            [0.0004, 0.0001, 0.0001, 0.0001],
            [0.0001, 0.0005, 0.0002, 0.0001],
            [0.0001, 0.0002, 0.0006, 0.0002],
            [0.0001, 0.0001, 0.0002, 0.0004]
        ]), size=252),
        index=dates, columns=["EQ_US", "EQ_EU", "EQ_EM", "GOLD"]
    )
    
    engine = IndexRebalanceEngine(target_vol=0.10)
    cov = returns_df.cov().values * 252
    w = engine.optimize_weights(cov, returns_df.mean().values)
    print("Optimal Index Component Weights:", dict(zip(returns_df.columns, np.round(w, 4))))
    
    vol_ctrl = engine.apply_volatility_control(w, returns_df)
    print(f"Annualized Index Return: {vol_ctrl['rebalanced_return'].mean()*252*100:.2f}%")
    print(f"Realized Index Volatility: {vol_ctrl['rebalanced_return'].std()*np.sqrt(252)*100:.2f}%")

if __name__ == "__main__":
    run_demo()
