# 🏛️ Exotic Equity Derivatives Backtesting & Index Rebalancing Engine

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Cross-desk backtesting and pricing engine built for exotic equity derivatives (Autocalls, Reverse Convertibles, Barrier Options) and automated proprietary index rebalancing algorithms.

*Independent synthetic Python backtester for equity derivatives structuring and quantitative index rebalancing — uses purely synthetic data and public formulas.*

## 🌟 Key Features
- **Exotic Products Pricer**: Fast Monte Carlo simulation engine for Phoenix Autocalls with early redemption observations and capital protection barriers.
- **Vectorized Backtester**: Accelerated option pricing pipelines cutting calculation time by **10x**.
- **Proprietary Index Rebalancing**: Dynamic Volatility Control engine (Target Vol = 10%) with turnover limits and component weight capping.

## 🚀 Quickstart
```bash
pip install -r requirements.txt
python main.py
```
