"""
Monte Carlo & Black-Scholes Pricers for Exotic Equity Derivatives
(Autocalls, Reverse Convertibles, Barrier Options)
"""

import numpy as np
from scipy.stats import norm

class BlackScholesPricer:
    """Analytical & Monte Carlo pricers for European and Barrier exotic options."""
    
    def __init__(self, S0: float, K: float, T: float, r: float, sigma: float):
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma

    def vanilla_call(self) -> float:
        d1 = (np.log(self.S0 / self.K) + (self.r + 0.5 * self.sigma ** 2) * self.T) / (self.sigma * np.sqrt(self.T))
        d2 = d1 - self.sigma * np.sqrt(self.T)
        return float(self.S0 * norm.cdf(d1) - self.K * np.exp(-self.r * self.T) * norm.cdf(d2))

    def monte_carlo_autocall(self, barrier: float, coupon: float, n_sims: int = 50000, n_steps: int = 252) -> dict:
        """
        Simulate an Autocallable Structured Note (Phoenix Autocall).
        Triggers early redemption if asset price >= Autocall Barrier on observation dates.
        """
        dt = self.T / n_steps
        discount_factor = np.exp(-self.r * dt)
        
        # Path simulation under Risk-Neutral Measure
        Z = np.random.standard_normal((n_sims, n_steps))
        paths = np.zeros((n_sims, n_steps + 1))
        paths[:, 0] = self.S0
        
        drift = (self.r - 0.5 * self.sigma ** 2) * dt
        vol_dt = self.sigma * np.sqrt(dt)
        
        for t in range(1, n_steps + 1):
            paths[:, t] = paths[:, t-1] * np.exp(drift + vol_dt * Z[:, t-1])
            
        # Quarterly observation dates (every 63 trading days)
        obs_steps = [63, 126, 189, 252]
        payoffs = np.zeros(n_sims)
        autocalled = np.zeros(n_sims, dtype=bool)
        autocall_times = np.full(n_sims, self.T)

        for obs in obs_steps:
            if obs > n_steps:
                continue
            active = ~autocalled
            triggered = active & (paths[:, obs] >= barrier * self.S0)
            
            # Payoff = Principal + Accumulative Coupon
            payoffs[triggered] = (1.0 + coupon * (obs / 252.0)) * np.exp(-self.r * (obs * dt))
            autocalled[triggered] = True
            autocall_times[triggered] = obs * dt

        # Non-autocalled paths payoff at maturity
        unredeemed = ~autocalled
        final_prices = paths[unredeemed, -1]
        
        # Down-and-in capital protection barrier (e.g., 60% of S0)
        protection_barrier = 0.60 * self.S0
        capital_protected = final_prices >= protection_barrier
        
        payoffs[unredeemed & (paths[:, -1] >= protection_barrier)] = (1.0 + coupon * self.T) * np.exp(-self.r * self.T)
        payoffs[unredeemed & (paths[:, -1] < protection_barrier)] = (final_prices[~capital_protected] / self.S0) * np.exp(-self.r * self.T)

        price = float(np.mean(payoffs))
        stderr = float(np.std(payoffs) / np.sqrt(n_sims))
        autocall_rate = float(np.mean(autocalled))
        
        return {
            "autocall_price": price,
            "std_error": stderr,
            "autocall_prob": autocall_rate,
            "avg_redemption_time_years": float(np.mean(autocall_times))
        }
