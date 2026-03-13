import customtkinter as ctk
import yfinance as yf
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy.stats import norm
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# GUI Styling
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class QuantApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("QuantEngine Pro - Desktop Terminal")
        self.geometry("1200x800")

        # Application State
        self.ticker_name = ""
        self.data = None
        self.market_data = None
        self.sim_results = None

        # Grid Configuration
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- SIDEBAR FRONT END ---
        self.sidebar = ctk.CTkFrame(self, width=240, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")

        self.lbl_logo = ctk.CTkLabel(self.sidebar, text="QUANT ENGINE", font=ctk.CTkFont(size=22, weight="bold"))
        self.lbl_logo.grid(row=0, column=0, padx=20, pady=30)

        self.entry_ticker = ctk.CTkEntry(self.sidebar, placeholder_text="Stock Ticker (e.g. TSLA)")
        self.entry_ticker.grid(row=1, column=0, padx=20, pady=10)

        self.btn_load = ctk.CTkButton(self.sidebar, text="1. Load Market Data", command=self.load_data)
        self.btn_load.grid(row=2, column=0, padx=20, pady=10)

        self.btn_capm = ctk.CTkButton(self.sidebar, text="2. CAPM Analysis", command=self.run_capm)
        self.btn_capm.grid(row=3, column=0, padx=20, pady=10)

        self.btn_monte = ctk.CTkButton(self.sidebar, text="3. Monte Carlo", command=self.run_monte)
        self.btn_monte.grid(row=4, column=0, padx=20, pady=10)

        self.btn_risk = ctk.CTkButton(self.sidebar, text="4. Risk Metrics", command=self.run_risk)
        self.btn_risk.grid(row=5, column=0, padx=20, pady=10)

        self.btn_bs = ctk.CTkButton(self.sidebar, text="5. Black-Scholes", command=self.run_bs)
        self.btn_bs.grid(row=6, column=0, padx=20, pady=10)

        self.btn_export = ctk.CTkButton(self.sidebar, text="6. Export CSV", command=self.export_csv, fg_color="green",
                                        hover_color="darkgreen")
        self.btn_export.grid(row=7, column=0, padx=20, pady=40)

        # --- MAIN DISPLAY FRONT END ---
        self.main_container = ctk.CTkFrame(self, fg_color="transparent")
        self.main_container.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")

        self.console = ctk.CTkTextbox(self.main_container, height=250, font=("Consolas", 13))
        self.console.pack(fill="x", padx=10, pady=10)

        self.plot_frame = ctk.CTkFrame(self.main_container, fg_color="#1a1a1a")
        self.plot_frame.pack(fill="both", expand=True, padx=10, pady=10)
        self.canvas = None

    def log(self, text):
        self.console.insert("end", f"> {text}\n")
        self.console.see("end")

    def load_data(self):
        ticker = self.entry_ticker.get().upper().strip()
        if not ticker: return self.log("Error: Enter a ticker.")
        try:
            self.log(f"Syncing with APIs for {ticker}...")
            raw = yf.download(ticker, period="5y", auto_adjust=False)
            mkt = yf.download("^GSPC", period="5y", auto_adjust=False)
            self.data = raw['Adj Close'].squeeze()
            self.market_data = mkt['Adj Close'].squeeze()
            self.ticker_name = ticker
            self.log(f"Success: {ticker} loaded.")
        except Exception as e:
            self.log(f"API Error: {e}")

    def run_capm(self):
        if self.data is None: return self.log("Load data first.")
        stock_ret = self.data.pct_change().dropna()
        mkt_ret = self.market_data.pct_change().dropna()
        df = pd.concat([stock_ret, mkt_ret], axis=1).dropna()
        df.columns = ['S', 'M']
        model = sm.OLS(df['S'], sm.add_constant(df['M'])).fit()
        self.log(f"\n[CAPM] Beta: {model.params.iloc[1]:.4f} | R2: {model.rsquared:.4f}")

    def run_monte(self):
        if self.data is None: return self.log("Load data first.")
        returns = self.data.pct_change().dropna()
        mu, sigma, S0 = returns.mean(), returns.std(), self.data.iloc[-1].item()
        days, iters = 252, 100
        paths = np.zeros((days, iters))
        paths[0] = S0
        for t in range(1, days):
            paths[t] = paths[t - 1] * np.exp((mu - 0.5 * sigma ** 2) + sigma * np.random.standard_normal(iters))
        self.sim_results = paths
        self.show_plot(paths, f"Price Projection: {self.ticker_name}")
        self.log("Simulation Finished.")

    def run_risk(self):
        if self.sim_results is None: return self.log("Run Monte Carlo first.")
        returns = (self.sim_results[-1] - self.sim_results[0, 0]) / self.sim_results[0, 0]
        var = np.percentile(returns, 5)
        self.log(f"\n[RISK] 95% VaR: {var * 100:.2f}%")

    def run_bs(self):
        if self.data is None: return self.log("Load data first.")
        k_val = ctk.CTkInputDialog(text="Strike Price:", title="Options").get_input()
        if not k_val: return
        S, K, T, r = self.data.iloc[-1].item(), float(k_val), 1, 0.045
        sigma = self.data.pct_change().std() * np.sqrt(252)
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        call = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - sigma * np.sqrt(T))
        self.log(f"[BS] Call Price: ${call:.2f}")

    def export_csv(self):
        if self.sim_results is None: return self.log("No data to export.")
        pd.DataFrame(self.sim_results).to_csv(f"{self.ticker_name}_results.csv")
        self.log(f"Saved to {self.ticker_name}_results.csv")

    def show_plot(self, data, title):
        if self.canvas: self.canvas.get_tk_widget().destroy()
        fig, ax = plt.subplots(figsize=(6, 4), facecolor="#1a1a1a")
        ax.set_facecolor("#1a1a1a")
        ax.plot(data[:, :25], alpha=0.6)
        ax.set_title(title, color="white")
        ax.tick_params(colors="white")
        self.canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)


if __name__ == "__main__":
    app = QuantApp()
    app.mainloop()