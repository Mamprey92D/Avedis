import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.regression.linear_model import OLS

# 1. Récupération des données
def get_data(tickers, start, end):
    return yf.download(tickers, start=start, end=end)['Close']

# 2. Test de cointégration sur paires candidates
def find_cointegrated_pairs(data, p_threshold=0.05):
    n = data.shape[1]
    pairs = []
    keys = data.columns
    for i in range(n):
        for j in range(i+1, n):
            s1, s2 = data[keys[i]], data[keys[j]]
            _, pvalue, _ = coint(s1, s2)
            if pvalue < p_threshold:
                pairs.append((keys[i], keys[j], pvalue))
    return sorted(pairs, key=lambda x: x[2])

# 3. Calcul du hedge ratio et du spread (z-score)
def compute_spread(s1, s2):
    # Régression OLS : s1 = α + β·s2 + ε
    model = OLS(s1, pd.concat([pd.Series(1, index=s2.index), s2], axis=1)).fit()
    beta = model.params.iloc[1]
    spread = s1 - beta * s2
    return spread, beta

def zscore(spread, window=30):
    return (spread - spread.rolling(window).mean()) / spread.rolling(window).std()

# 4. Génération des signaux
def generate_signals(z, entry=2.0, exit=0.5):
    signal = pd.Series(0, index=z.index)
    position = 0
    for i in range(len(z)):
        if pd.isna(z.iloc[i]):
            continue
        if position == 0:
            if z.iloc[i] > entry:   # spread trop haut → short s1, long s2
                position = -1
            elif z.iloc[i] < -entry: # spread trop bas → long s1, short s2
                position = 1
        elif position == 1 and z.iloc[i] >= -exit:
            position = 0
        elif position == -1 and z.iloc[i] <= exit:
            position = 0
        signal.iloc[i] = position
    return signal

# 5. Backtest
def backtest(s1, s2, beta, signal):
    ret_s1 = s1.pct_change()
    ret_s2 = s2.pct_change()
    # Rendement de la stratégie : on tient le spread avec hedge ratio β
    strategy_ret = signal.shift(1) * (ret_s1 - beta * ret_s2)
    cum_ret = (1 + strategy_ret).cumprod()
    sharpe = np.sqrt(252) * strategy_ret.mean() / strategy_ret.std()
    return cum_ret, sharpe

# === Exécution ===
tickers = ['TTE.PA', 'SHEL.L', 'BP.L', 'ENI.MI', 'REP.MC']
data = get_data(tickers, '2020-01-01', '2024-12-31').dropna()

pairs = find_cointegrated_pairs(data)
print("Paires cointégrées :", pairs[:3])

# On prend la meilleure paire
a, b, _ = pairs[0]
spread, beta = compute_spread(data[a], data[b])
z = zscore(spread, window=30)
signal = generate_signals(z, entry=2.0, exit=0.5)
cum_ret, sharpe = backtest(data[a], data[b], beta, signal)

print(f"Sharpe ratio : {sharpe:.2f}")
print(f"Performance cumulée : {(cum_ret.iloc[-1]-1)*100:.1f}%")