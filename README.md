A modular Python-based analytical toolkit for equity analysis, risk management, and derivative pricing. This project automates financial data retrieval and applies quantitative models to assess market risk and forecast asset performance.

📊 Key FeaturesCAPM Analysis: 

Evaluates market sensitivity (Beta), risk-adjusted excess return (Alpha), and goodness-of-fit ($R^2$) using OLS regression against the S&P 500 benchmark.Monte Carlo Simulations: Forecasts future stock price paths over a 252-day trading horizon using Geometric Brownian Motion (GBM).Risk Metrics (VaR & CVaR): Quantifies potential downside risk using simulated returns to calculate 95% Value at Risk and Conditional Value at Risk (Expected Shortfall).Black-Scholes Model: Implements the classic European option pricing formula to determine theoretical Call and Put values based on real-time annualized volatility.Automated Data Pipeline: Integrates with yfinance for seamless retrieval of historical adjusted closing prices.

Tech StackLanguage: Python 3.xData Analysis: Pandas, 
NumPyStatistics & Modeling: Statsmodels, 
SciPyVisualization: MatplotlibFinancial 
Data: yfinance  
Installation & UsageClone the repository:Bashgit clone https://github.com/yourusername/quant-finance-terminal.git cd quant-finance-terminal Install dependencies:Bashpip install yfinance pandas numpy statsmodels scipy matplotlib 
Run the Terminal:Bashpython main.py 

📈 Example OutputTicker: 
AAPL (Apple Inc.)
Beta: 1.23 (High sensitivity to market movements)95% 
VaR: -4.52% (Statistical maximum loss in 95% of cases)
Option Pricing: Calculated fair value for Call options based on 5-year historical volatility.
