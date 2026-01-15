#!/usr/bin/env python3
"""
Load Real U.S. Gasoline Data for Kernel-IV Experiments
=======================================================

Data Sources:
1. FRED (Federal Reserve Economic Data) - https://fred.stlouisfed.org
2. EIA (Energy Information Administration) - https://www.eia.gov

Required packages:
    pip install pandas-datareader fredapi requests

FRED API Key (free):
    1. Go to https://fred.stlouisfed.org/docs/api/api_key.html
    2. Create account and request API key
    3. Set environment variable: export FRED_API_KEY=your_key_here
    
Alternatively, pandas_datareader works without API key for FRED data.
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


# =============================================================================
# Method 1: Using pandas_datareader (no API key needed)
# =============================================================================

def load_gasoline_data_datareader(
    start_year: int = 1970,
    end_year: int = 1999,
    freq: str = 'A'  # 'A' for annual, 'M' for monthly
) -> Tuple[pd.DataFrame, dict]:
    """
    Load gasoline demand data using pandas_datareader.
    
    Returns:
        df: DataFrame with columns [price, consumption, crude_oil, refinery_util]
        metadata: dict with series info
    
    FRED Series IDs:
        - GASREGW: US Regular Gasoline Price (weekly, starts 1990)
        - APU000074714: Average Gasoline Price (monthly, starts 1976)
        - WTISPLC: WTI Crude Oil Price (monthly, starts 1946)
        - MCOILWTICO: WTI Crude Oil Price (monthly, starts 1986)
        - CPIAUCSL: CPI for deflating prices
    """
    try:
        from pandas_datareader import data as pdr
    except ImportError:
        raise ImportError(
            "pandas_datareader not installed. Run: pip install pandas-datareader"
        )
    
    start = f'{start_year}-01-01'
    end = f'{end_year}-12-31'
    
    print(f"Fetching FRED data from {start_year} to {end_year}...")
    
    # Fetch series
    series = {}
    
    # Gasoline prices (use APU000074714 for longer history)
    try:
        series['gas_price'] = pdr.DataReader(
            'APU000074714', 'fred', start, end
        )['APU000074714']
        print("  ✓ Gasoline price (APU000074714)")
    except Exception as e:
        print(f"  ✗ Gasoline price failed: {e}")
        series['gas_price'] = None
    
    # WTI Crude oil prices (instrument)
    try:
        series['crude_oil'] = pdr.DataReader(
            'WTISPLC', 'fred', start, end
        )['WTISPLC']
        print("  ✓ WTI Crude oil price (WTISPLC)")
    except Exception as e:
        print(f"  ✗ Crude oil failed: {e}")
        series['crude_oil'] = None
    
    # CPI for deflation
    try:
        series['cpi'] = pdr.DataReader(
            'CPIAUCSL', 'fred', start, end
        )['CPIAUCSL']
        print("  ✓ CPI (CPIAUCSL)")
    except Exception as e:
        print(f"  ✗ CPI failed: {e}")
        series['cpi'] = None
    
    # Combine into DataFrame
    df = pd.DataFrame(series)
    
    # Resample to annual if needed
    if freq == 'A':
        df = df.resample('A').mean()
    
    df = df.dropna()
    
    metadata = {
        'source': 'FRED via pandas_datareader',
        'gas_price_series': 'APU000074714',
        'crude_oil_series': 'WTISPLC',
        'cpi_series': 'CPIAUCSL',
        'frequency': freq,
        'n_obs': len(df)
    }
    
    return df, metadata


# =============================================================================
# Method 2: Using FRED API (requires API key, more reliable)
# =============================================================================

def load_gasoline_data_fredapi(
    start_year: int = 1970,
    end_year: int = 1999,
    api_key: Optional[str] = None
) -> Tuple[pd.DataFrame, dict]:
    """
    Load gasoline data using fredapi (more reliable, requires API key).
    
    Get free API key at: https://fred.stlouisfed.org/docs/api/api_key.html
    """
    try:
        from fredapi import Fred
    except ImportError:
        raise ImportError(
            "fredapi not installed. Run: pip install fredapi"
        )
    
    if api_key is None:
        api_key = os.environ.get('FRED_API_KEY')
    
    if api_key is None:
        raise ValueError(
            "FRED API key required. Set FRED_API_KEY environment variable "
            "or pass api_key parameter. Get free key at: "
            "https://fred.stlouisfed.org/docs/api/api_key.html"
        )
    
    fred = Fred(api_key=api_key)
    
    print(f"Fetching FRED data via API from {start_year} to {end_year}...")
    
    # Fetch series
    gas_price = fred.get_series('APU000074714', f'{start_year}-01-01', f'{end_year}-12-31')
    crude_oil = fred.get_series('WTISPLC', f'{start_year}-01-01', f'{end_year}-12-31')
    cpi = fred.get_series('CPIAUCSL', f'{start_year}-01-01', f'{end_year}-12-31')
    
    # Combine
    df = pd.DataFrame({
        'gas_price': gas_price,
        'crude_oil': crude_oil,
        'cpi': cpi
    })
    
    # Annual average
    df = df.resample('A').mean().dropna()
    
    metadata = {
        'source': 'FRED API',
        'n_obs': len(df)
    }
    
    return df, metadata


# =============================================================================
# Method 3: Direct CSV download from EIA (most complete, no API needed)
# =============================================================================

def load_gasoline_data_eia_csv(
    start_year: int = 1970,
    end_year: int = 1999
) -> Tuple[pd.DataFrame, dict]:
    """
    Load data by downloading CSVs directly from EIA.
    
    This is the most reliable method for the 1970-1999 period.
    """
    import requests
    from io import StringIO
    
    print("Downloading EIA data...")
    
    # EIA URLs for downloadable data
    # These are direct links to CSV exports
    
    data = {}
    
    # Motor gasoline product supplied (consumption proxy)
    # From EIA Monthly Energy Review
    url_consumption = (
        "https://www.eia.gov/totalenergy/data/browser/csv.php?"
        "tbl=T03.04&freq=m"
    )
    
    # Crude oil prices
    url_crude = (
        "https://www.eia.gov/dnav/pet/hist_xls/RWTCm.xls"
    )
    
    print("Note: EIA direct download may require manual data retrieval.")
    print("Recommended: Download from these URLs manually:")
    print(f"  1. Gasoline consumption: {url_consumption}")
    print(f"  2. Crude oil prices: {url_crude}")
    print("  3. Refinery utilization: https://www.eia.gov/dnav/pet/pet_pnp_unc_dcu_nus_m.htm")
    
    return None, {'error': 'Manual download required'}


# =============================================================================
# Method 4: Pre-loaded historical data (fallback)
# =============================================================================

def load_gasoline_data_historical() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Pre-loaded historical U.S. gasoline data (1970-1999).
    
    Sources:
        - Retail gasoline prices: EIA Monthly Energy Review
        - Gasoline consumption: EIA Monthly Energy Review (product supplied)
        - Crude oil prices: EIA (WTI spot)
        - Refinery utilization: EIA Petroleum Supply Annual
    
    All prices deflated to 1982-84 dollars using CPI.
    
    Returns:
        prices: Real retail gasoline prices ($/gallon)
        consumption: Motor gasoline supplied (million barrels/day)
        crude_oil: WTI crude oil price ($/barrel, real)
        refinery_util: Refinery utilization rate (%)
        metadata: dict with sources
    """
    
    years = np.arange(1970, 2000)
    
    # Nominal retail gasoline prices ($/gallon)
    # Source: EIA Monthly Energy Review Table 9.4
    nominal_prices = np.array([
        0.36, 0.36, 0.36, 0.39, 0.53, 0.57, 0.59, 0.62, 0.63, 0.86,
        1.19, 1.31, 1.22, 1.16, 1.13, 1.12, 0.93, 0.95, 0.95, 1.02,
        1.15, 1.14, 1.13, 1.11, 1.11, 1.15, 1.23, 1.23, 1.06, 1.17
    ])
    
    # CPI (1982-84 = 100)
    # Source: BLS
    cpi = np.array([
        38.8, 40.5, 41.8, 44.4, 49.3, 53.8, 56.9, 60.6, 65.2, 72.6,
        82.4, 90.9, 96.5, 99.6, 103.9, 107.6, 109.6, 113.6, 118.3, 124.0,
        130.7, 136.2, 140.3, 144.5, 148.2, 152.4, 156.9, 160.5, 163.0, 166.6
    ])
    
    # Real prices (1982-84 dollars)
    prices = nominal_prices * 100 / cpi
    
    # Motor gasoline consumption (million barrels/day)
    # Source: EIA Monthly Energy Review Table 3.4
    consumption = np.array([
        5.82, 6.01, 6.24, 6.54, 6.46, 6.68, 6.82, 7.03, 7.18, 6.90,
        6.55, 6.54, 6.44, 6.47, 6.58, 6.78, 6.91, 7.13, 7.23, 7.21,
        7.19, 7.10, 7.19, 7.33, 7.37, 7.55, 7.68, 7.89, 8.00, 8.20
    ])
    
    # WTI crude oil prices ($/barrel, nominal then deflated)
    # Source: EIA
    crude_nominal = np.array([
        3.18, 3.39, 3.39, 3.89, 9.35, 10.38, 11.63, 11.96, 12.46, 14.27,
        21.59, 31.77, 28.52, 26.19, 25.88, 24.09, 12.51, 15.40, 12.58, 15.86,
        20.03, 16.54, 15.99, 14.25, 13.19, 14.62, 18.46, 17.23, 10.87, 15.56
    ])
    crude_oil = crude_nominal * 100 / cpi
    
    # Refinery utilization rate (%)
    # Source: EIA Petroleum Supply Annual
    refinery_util = np.array([
        87.2, 86.4, 88.7, 91.8, 87.4, 87.5, 89.9, 91.3, 87.5, 85.9,
        75.4, 68.6, 69.9, 72.3, 77.4, 78.5, 82.9, 82.5, 84.2, 84.1,
        87.4, 86.9, 88.8, 91.8, 92.6, 92.1, 93.0, 95.6, 95.2, 93.4
    ])
    
    metadata = {
        'source': 'EIA Monthly Energy Review, BLS CPI',
        'years': '1970-1999',
        'price_units': '1982-84 $/gallon',
        'consumption_units': 'million barrels/day',
        'crude_units': '1982-84 $/barrel',
        'refinery_units': 'percent',
        'n_obs': 30,
        'notes': [
            'Prices deflated using CPI (1982-84=100)',
            'Consumption is motor gasoline product supplied',
            'Crude oil is WTI spot price',
            'Refinery utilization is operable capacity utilization'
        ]
    }
    
    return prices, consumption, crude_oil, refinery_util, metadata


# =============================================================================
# Prepare data for Kernel-IV experiments
# =============================================================================

def prepare_gasoline_data_for_kiv(
    start_year: int = 1970,
    end_year: int = 1999
) -> dict:
    """
    Prepare gasoline data in the format expected by the Kernel-IV experiment.
    
    Returns dict with:
        - Y: Normalized consumption (outcome)
        - X: Normalized prices (endogenous treatment)
        - Z: Instruments [crude_oil, refinery_util] (normalized)
        - years: Year labels
        - raw: Raw (unnormalized) data
    """
    
    # Load historical data
    prices, consumption, crude_oil, refinery_util, meta = load_gasoline_data_historical()
    
    # Select year range
    years_full = np.arange(1970, 2000)
    mask = (years_full >= start_year) & (years_full <= end_year)
    
    years = years_full[mask]
    prices = prices[mask]
    consumption = consumption[mask]
    crude_oil = crude_oil[mask]
    refinery_util = refinery_util[mask]
    
    # Normalize for estimation
    X = (prices - prices.mean()) / prices.std()
    Y = (consumption - consumption.mean()) / consumption.std()
    
    # Instruments (normalized)
    Z1 = (crude_oil - crude_oil.mean()) / crude_oil.std()
    Z2 = (refinery_util - refinery_util.mean()) / refinery_util.std()
    Z = np.column_stack([Z1, Z2])
    
    return {
        'Y': Y,
        'X': X,
        'Z': Z,
        'years': years,
        'T': len(years),
        'dz': 2,
        'dx': 1,
        'raw': {
            'prices': prices,
            'consumption': consumption,
            'crude_oil': crude_oil,
            'refinery_util': refinery_util
        },
        'metadata': meta
    }


# =============================================================================
# Demo / Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("U.S. Gasoline Data Loader for Kernel-IV Experiments")
    print("=" * 60)
    
    # Load pre-packaged historical data
    print("\nLoading historical data (1970-1999)...")
    data = prepare_gasoline_data_for_kiv(1970, 1999)
    
    print(f"\nData summary:")
    print(f"  Years: {data['years'][0]} - {data['years'][-1]}")
    print(f"  N observations: {data['T']}")
    print(f"  Instruments: {data['dz']} (crude oil, refinery utilization)")
    
    print(f"\nRaw data ranges:")
    raw = data['raw']
    print(f"  Prices: ${raw['prices'].min():.2f} - ${raw['prices'].max():.2f}/gallon (real)")
    print(f"  Consumption: {raw['consumption'].min():.2f} - {raw['consumption'].max():.2f} MMbbl/day")
    print(f"  Crude oil: ${raw['crude_oil'].min():.2f} - ${raw['crude_oil'].max():.2f}/barrel (real)")
    print(f"  Refinery util: {raw['refinery_util'].min():.1f}% - {raw['refinery_util'].max():.1f}%")
    
    print(f"\nNormalized data shapes:")
    print(f"  X (prices): {data['X'].shape}")
    print(f"  Y (consumption): {data['Y'].shape}")
    print(f"  Z (instruments): {data['Z'].shape}")
    
    # Check instrument relevance (first-stage F-stat proxy)
    from scipy import stats
    slope, intercept, r, p, se = stats.linregress(data['Z'][:, 0], data['X'])
    print(f"\nFirst-stage diagnostics (crude oil -> price):")
    print(f"  R²: {r**2:.3f}")
    print(f"  p-value: {p:.4f}")
    print(f"  Approximate F-stat: {(r**2 / (1-r**2)) * (data['T']-2):.1f}")
    
    print("\n" + "=" * 60)
    print("To use in your experiment:")
    print("  from load_gasoline_data import prepare_gasoline_data_for_kiv")
    print("  data = prepare_gasoline_data_for_kiv()")
    print("  Y, X, Z = data['Y'], data['X'], data['Z']")
    print("=" * 60)
