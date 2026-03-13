import yfinance as yf
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy.stats import norm
import matplotlib.pyplot as plt


class QuantTerminal:
    def __init__(self, ticker):
        self.ticker = ticker.upper().strip()
        self.data = None
        self.market_data = None
        self.simulation_results = None
        self.load_data()

    def load_data(self):
        print(f"\n--- Initializing Data: {self.ticker} ---")
        # auto_adjust=False ensures we get 'Adj Close' specifically
        raw_data = yf.download(self.ticker, period="5y", auto_adjust=False)
        raw_market = yf.download("^GSPC", period="5y", auto_adjust=False)

        if raw_data.empty:
            raise ValueError(f"No data found for {self.ticker}.")

        self.data = raw_data['Adj Close'].squeeze()
        self.market_data = raw_market['Adj Close'].squeeze()

    def run_capm(self):
        print(f"\n[1] CAPM ANALYSIS ({self.ticker} vs S&P 500)")
        stock_ret = self.data.pct_change().dropna()
        mkt_ret = self.market_data.pct_change().dropna()

        returns = pd.concat([stock_ret, mkt_ret], axis=1).dropna()
        returns.columns = [self.ticker, 'Market']

        Y = returns[self.ticker]
        X = sm.add_constant(returns['Market'])
        model = sm.OLS(Y, X).fit()

        print(f">> Alpha (Intercept): {model.params.iloc[0]:.6f}")
        print(f">> Beta (Market Risk): {model.params.iloc[1]:.4f}")
        print(f">> R-Squared: {model.rsquared:.4f}")

    def run_monte_carlo(self, days=252, iters=1000):
        print(f"\n[2] MONTE CARLO SIMULATION ({days} Day Forecast)")
        returns = self.data.pct_change().dropna()
        mu = returns.mean()
        sigma = returns.std()
        S0 = self.data.iloc[-1].item()

        price_paths = np.zeros((days, iters))
        price_paths[0] = S0

        for t in range(1, days):
            z = np.random.standard_normal(iters)
            price_paths[t] = price_paths[t - 1] * np.exp((mu - 0.5 * sigma ** 2) + sigma * z)

        self.simulation_results = price_paths

        plt.figure(figsize=(10, 5))
        plt.plot(price_paths[:, :50], alpha=0.6)
        plt.title(f"Monte Carlo Simulation: {self.ticker}")
        plt.xlabel("Days")
        plt.ylabel("Price ($)")
        plt.grid(True, alpha=0.2)
        plt.show()
        print(">> Simulation complete. Paths stored for Risk Analysis.")

    def run_risk_metrics(self):
        if self.simulation_results is None:
            print("!! Error: Run Monte Carlo (Option 2) first.")
            return

        print(f"\n[3] RISK METRICS (Based on Simulation)")
        ending_prices = self.simulation_results[-1]
        starting_price = self.simulation_results[0, 0]
        simulated_returns = (ending_prices - starting_price) / starting_price

        var_95 = np.percentile(simulated_returns, 5)
        cvar_95 = simulated_returns[simulated_returns <= var_95].mean()

        print(f">> 95% Value at Risk (VaR): {var_95 * 100:.2f}%")
        print(f">> 95% Conditional VaR (CVaR): {cvar_95 * 100:.2f}%")

    def run_black_scholes(self):
        print(f"\n[4] BLACK-SCHOLES OPTION PRICING")
        S = self.data.iloc[-1].item()
        try:
            K = float(input(f"Enter Strike Price (Current: {S:.2f}): "))
            T = float(input("Years to Maturity (e.g., 1): "))
            r = 0.045
            sigma = self.data.pct_change().std() * np.sqrt(252)

            d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
            d2 = d1 - sigma * np.sqrt(T)

            call = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
            put = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

            print(f">> Call Option Price: ${call:.2f}")
            print(f">> Put Option Price: ${put:.2f}")
            print(f">> Annualized Volatility: {sigma * 100:.2f}%")
        except ValueError:
            print("!! Error: Please enter numeric values.")


def main():
    print("========================================")
    print("   QUANTITATIVE ANALYSIS TERMINAL       ")
    print("========================================")
    symbol = input("Enter Ticker Symbol (e.g., AAPL): ")

    try:
        app = QuantTerminal(symbol)
        while True:
            print("\n--- MENU ---")
            print("1. CAPM Analysis")
            print("2. Monte Carlo Simulation")
            print("3. Risk Metrics (VaR/CVaR)")
            print("4. Black-Scholes Pricing")
            print("5. Exit")

            choice = input("Select Option: ")
            if choice == '1':
                app.run_capm()
            elif choice == '2':
                app.run_monte_carlo()
            elif choice == '3':
                app.run_risk_metrics()
            elif choice == '4':
                app.run_black_scholes()
            elif choice == '5':
                break
            else:
                print("Invalid entry.")
    except Exception as e:
        print(f"Global Error: {e}")


if __name__ == "__main__":
    main()