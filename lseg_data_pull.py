import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

df = pd.read_csv('csv/aapl_options_snapshot.csv')

# # Pull options data for AAPL from LSEG Data Platform
# import lseg.data as ld
# ld.open_session()
# data = ld.get_data(
#     universe='0#AAPL*.U',
#     fields=['STRIKE_PRC', 'EXPIR_DATE', 'IMP_VOLT']
# )
# data.to_csv('aapl_options_snapshot.csv')

# Filtering calls only
df['type_letter'] = df['Instrument'].str[5]
df = df[df['type_letter'].isin(list('ABCDEFGHIJKL'))]
df = df.dropna(subset=['STRIKE_PRC', 'EXPIR_DATE', 'IMP_VOLT'])

# Current price
S = 333.63

# Compute moneyness and time to expiry
df['moneyness'] = df['STRIKE_PRC'] / S
df['T'] = (pd.to_datetime(df['EXPIR_DATE']) - pd.Timestamp('2026-10-07')).dt.days / 365
df['IMP_VOLT'] = df['IMP_VOLT'] / 100

# Filter to liquid near-ATM region
df = df[(df['moneyness'] > 0.85) & (df['moneyness'] < 1.15)]
df = df[(df['T'] > 0.01) & (df['T'] < 2.0)]
df = df[df['IMP_VOLT'] < 0.50]

# Interpolate onto regular grid
moneyness_grid = np.linspace(df['moneyness'].min(), df['moneyness'].max(), 50)
T_grid = np.linspace(df['T'].min(), df['T'].max(), 50)
M, T = np.meshgrid(moneyness_grid, T_grid)

IV = griddata(
    (df['moneyness'].values, df['T'].values),
    df['IMP_VOLT'].values,
    (M, T),
    method='cubic'
)

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(M, T, IV, cmap='viridis', alpha=0.8)
ax.set_xlabel('Moneyness (S/K)')
ax.set_ylabel('Time to Expiry (years)')
ax.set_zlabel('Implied Volatility')
ax.set_title('AAPL Implied Volatility Surface (7 Oct 2026)')
plt.savefig('figures/aapl_real_vol_surface.png', dpi=150, bbox_inches='tight')
plt.show()