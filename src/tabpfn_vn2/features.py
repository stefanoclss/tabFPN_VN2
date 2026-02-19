import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import warnings

def create_recursive_features(
    df_sales: pd.DataFrame, 
    df_stock: pd.DataFrame, 
    df_master: pd.DataFrame, 
    min_lookback_weeks: int = 12
) -> pd.DataFrame:
    """
    Create comprehensive features using ALL available historical data.
    Includes proper data type handling and extensive date features.
    
    Args:
        df_sales: DataFrame containing sales data.
        df_stock: DataFrame containing stock data.
        df_master: DataFrame containing product master data.
        min_lookback_weeks: Minimum number of weeks to look back for features.
        
    Returns:
        pd.DataFrame: DataFrame with engineered features.
    """
    # Get date columns
    date_cols = [col for col in df_sales.columns if col not in ['Store', 'Product']]
    
    print(f"Total weeks available: {len(date_cols)}")
    print(f"Using minimum lookback of {min_lookback_weeks} weeks")
    print(f"Will create features for {len(date_cols) - min_lookback_weeks} time periods")
    
    # Convert dates to datetime
    dates = pd.to_datetime(date_cols)
    
    data_list = []
    
    # Check if we have data to process
    if df_sales.empty:
        warnings.warn("Sales dataframe is empty.")
        return pd.DataFrame()

    total_products = len(df_sales)
    
    for idx, row in df_sales.iterrows():
        if idx % 100 == 0:
            print(f"Processing product {idx}/{total_products}...")
            
        store = row['Store']
        product = row['Product']
        
        # Get product metadata
        # Optimize lookup by not doing boolean indexing inside the loop if possible
        # For now, keeping logic similar to original but adding safety
        prod_info_subset = df_master[(df_master['Store'] == store) & (df_master['Product'] == product)]
        
        if prod_info_subset.empty:
            # Handle case where master data is missing for a product
            # Creating a dummy series with NaNs/defaults to prevent crash
            prod_info = pd.Series(index=df_master.columns) 
        else:
            prod_info = prod_info_subset.iloc[0]
        
        # Get stock data
        stock_row = df_stock.iloc[idx]
        
        # Use ALL available historical data starting from lookback
        for i in range(min_lookback_weeks, len(date_cols)):
            current_date = dates[i]
            
            features = {
                'Store': store,
                'Product': product,
                'Date': date_cols[i],
                'Sales': row[date_cols[i]],
                'ProductGroup': prod_info.get('ProductGroup'),
                'Division': prod_info.get('Division'),
                'Department': prod_info.get('Department'),
                'DepartmentGroup': prod_info.get('DepartmentGroup'),
                'StoreFormat': prod_info.get('StoreFormat'),
                'Format': prod_info.get('Format')
            }
            
            _add_date_features(features, current_date)
            
            # Historical sales array up to current point
            hist_sales = np.array([row[date_cols[j]] for j in range(i)])
            
            _add_lag_features(features, row, stock_row, date_cols, i)
            _add_rolling_stats(features, hist_sales, i)
            _add_ema_features(features, hist_sales, i)
            _add_trend_features(features, hist_sales, i)
            _add_seasonality_features(features, i)
            _add_yoy_features(features, hist_sales, i)
            _add_stock_availability_features(features, stock_row, row, date_cols, i)
            _add_volatility_features(features, hist_sales, i)
            _add_zero_sales_features(features, hist_sales, i)
            _add_recent_patterns(features, hist_sales, i)
            _add_comparison_to_aggregated(features, hist_sales, i)
            _add_autocorrelation_features(features, hist_sales, i)
            _add_ratio_features(features, hist_sales, i)
            
            # Days since last stock out
            days_since_stockout = 0
            for j in range(1, min(156, i + 1)):
                if not stock_row[date_cols[i - j]]:
                    days_since_stockout = j
                    break
            features['days_since_stockout'] = days_since_stockout
            
            _add_growth_features(features, hist_sales, i)
            _add_all_time_stats(features, hist_sales)
            _add_pct_change_features(features, hist_sales, i)
            
            # Fill any remaining NaN values
            for key in features:
                if isinstance(features[key], (int, float)) and np.isnan(features[key]):
                    features[key] = 0
            
            data_list.append(features)
    
    return pd.DataFrame(data_list)

def _add_date_features(features: Dict[str, Any], current_date: pd.Timestamp):
    features['year'] = current_date.year
    features['month'] = current_date.month
    features['day'] = current_date.day
    features['day_of_week'] = current_date.dayofweek
    features['day_of_year'] = current_date.dayofyear
    features['week_of_year'] = current_date.isocalendar()[1]
    features['quarter'] = current_date.quarter
    features['is_month_start'] = int(current_date.is_month_start)
    features['is_month_end'] = int(current_date.is_month_end)
    features['is_quarter_start'] = int(current_date.is_quarter_start)
    features['is_quarter_end'] = int(current_date.is_quarter_end)
    features['is_year_start'] = int(current_date.is_year_start)
    features['is_year_end'] = int(current_date.is_year_end)
    features['days_in_month'] = current_date.days_in_month
    features['is_weekend'] = int(current_date.dayofweek >= 5)
    features['is_weekday'] = int(current_date.dayofweek < 5)
    
    month = current_date.month
    if month in [12, 1, 2]:
        features['season'] = 0  # Winter
    elif month in [3, 4, 5]:
        features['season'] = 1  # Spring
    elif month in [6, 7, 8]:
        features['season'] = 2  # Summer
    else:
        features['season'] = 3  # Fall
        
    features['month_sin'] = np.sin(2 * np.pi * current_date.month / 12)
    features['month_cos'] = np.cos(2 * np.pi * current_date.month / 12)
    features['day_sin'] = np.sin(2 * np.pi * current_date.day / 31)
    features['day_cos'] = np.cos(2 * np.pi * current_date.day / 31)
    features['day_of_week_sin'] = np.sin(2 * np.pi * current_date.dayofweek / 7)
    features['day_of_week_cos'] = np.cos(2 * np.pi * current_date.dayofweek / 7)
    features['day_of_year_sin'] = np.sin(2 * np.pi * current_date.dayofyear / 365)
    features['day_of_year_cos'] = np.cos(2 * np.pi * current_date.dayofyear / 365)
    features['week_of_month'] = (current_date.day - 1) // 7 + 1

def _add_lag_features(features, row, stock_row, date_cols, i):
    for lag in [1, 2, 3, 4, 8, 12, 26, 52]:
        if i - lag >= 0:
            features[f'sales_lag_{lag}'] = row[date_cols[i - lag]]
            features[f'stock_lag_{lag}'] = int(stock_row[date_cols[i - lag]])

def _add_rolling_stats(features, hist_sales, i):
    for window in [2, 4, 8, 12, 26, 52, 78, 104, 156]:
        if i >= window:
            sales_window = hist_sales[-window:]
            features[f'sales_mean_{window}'] = np.mean(sales_window)
            features[f'sales_std_{window}'] = np.std(sales_window)
            features[f'sales_max_{window}'] = np.max(sales_window)
            features[f'sales_min_{window}'] = np.min(sales_window)
            features[f'sales_median_{window}'] = np.median(sales_window)
            features[f'sales_q25_{window}'] = np.percentile(sales_window, 25)
            features[f'sales_q75_{window}'] = np.percentile(sales_window, 75)
            skew_val = pd.Series(sales_window).skew()
            features[f'sales_skew_{window}'] = skew_val if not np.isnan(skew_val) else 0

def _add_ema_features(features, hist_sales, i):
    for alpha in [0.1, 0.3, 0.5, 0.7, 0.9]:
        if i >= 4:
            ema = hist_sales[-1]
            for j in range(2, min(13, i + 1)):
                ema = alpha * hist_sales[-j] + (1 - alpha) * ema
            features[f'ema_alpha_{int(alpha*10)}_13w'] = ema
        
        if i >= 52:
            ema = hist_sales[-1]
            for j in range(2, min(53, i + 1)):
                ema = alpha * hist_sales[-j] + (1 - alpha) * ema
            features[f'ema_alpha_{int(alpha*10)}_52w'] = ema

def _add_trend_features(features, hist_sales, i):
    for window in [4, 8, 12, 26, 52]:
        if i >= window:
            recent = hist_sales[-window:]
            x = np.arange(window)
            if np.std(recent) > 0:
                try:
                    trend = np.polyfit(x, recent, 1)[0]
                    features[f'trend_{window}'] = trend
                except Exception:
                    features[f'trend_{window}'] = 0
            else:
                features[f'trend_{window}'] = 0

def _add_seasonality_features(features, i):
    week_of_year = i % 52
    features['week_of_year_idx'] = week_of_year
    for k in [1, 2, 3, 4, 6]:
        features[f'sin_week_{k}'] = np.sin(2 * np.pi * k * week_of_year / 52)
        features[f'cos_week_{k}'] = np.cos(2 * np.pi * k * week_of_year / 52)

def _add_yoy_features(features, hist_sales, i):
    if i >= 52:
        features['sales_yoy_change'] = hist_sales[-1] - hist_sales[-52]
        features['sales_yoy_ratio'] = hist_sales[-1] / (hist_sales[-52] + 1)
        
        if i >= 54:
            same_week_ly = np.mean([hist_sales[-53], hist_sales[-52], hist_sales[-51]])
            features['sales_same_week_ly_avg'] = same_week_ly

def _add_stock_availability_features(features, stock_row, row, date_cols, i):
    for window in [4, 8, 12, 26, 52]:
        if i >= window:
            stock_window = [int(stock_row[date_cols[i - j]]) for j in range(1, window + 1)]
            features[f'stock_availability_{window}'] = sum(stock_window) / len(stock_window)
            
            sales_in_stock = []
            sales_out_stock = []
            for j in range(1, window + 1):
                if stock_row[date_cols[i - j]]:
                    sales_in_stock.append(row[date_cols[i - j]])
                else:
                    sales_out_stock.append(row[date_cols[i - j]])
            
            features[f'sales_when_in_stock_{window}'] = np.mean(sales_in_stock) if sales_in_stock else 0
            features[f'sales_when_out_stock_{window}'] = np.mean(sales_out_stock) if sales_out_stock else 0

def _add_volatility_features(features, hist_sales, i):
    for window in [12, 26, 52]:
        if i >= window:
            recent_window = hist_sales[-window:]
            mean_val = np.mean(recent_window)
            std_val = np.std(recent_window)
            features[f'volatility_{window}'] = std_val / (mean_val + 1)
            features[f'cv_{window}'] = std_val / (mean_val + 1)

def _add_zero_sales_features(features, hist_sales, i):
    for window in [4, 8, 12, 26, 52]:
        if i >= window:
            zero_count = np.sum(hist_sales[-window:] == 0)
            features[f'zero_sales_ratio_{window}'] = zero_count / window

def _add_recent_patterns(features, hist_sales, i):
    for window in [4, 8]:
        if i >= window:
            last_n = hist_sales[-window:]
            is_increasing = int(all(last_n[j] <= last_n[j+1] for j in range(window-1)))
            is_decreasing = int(all(last_n[j] >= last_n[j+1] for j in range(window-1)))
            features[f'is_increasing_{window}'] = is_increasing
            features[f'is_decreasing_{window}'] = is_decreasing

def _add_comparison_to_aggregated(features, hist_sales, i):
    for window in [12, 26, 52]:
        if i >= window:
            mean_val = np.mean(hist_sales[-window:])
            features[f'sales_vs_avg_{window}'] = hist_sales[-1] / (mean_val + 1)

def _add_autocorrelation_features(features, hist_sales, i):
    for lag in [1, 4, 8, 12, 26, 52]:
        if i >= lag + 26:
            recent = hist_sales[-(26+lag):]
            if len(recent) > lag and np.std(recent) > 0:
                corr = np.corrcoef(recent[:-lag], recent[lag:])[0, 1]
                features[f'autocorr_lag_{lag}'] = corr if not np.isnan(corr) else 0
            else:
                features[f'autocorr_lag_{lag}'] = 0

def _add_ratio_features(features, hist_sales, i):
    for window in [8, 12, 26]:
        if i >= window:
            mean_val = np.mean(hist_sales[-window:])
            max_val = np.max(hist_sales[-window:])
            features[f'ratio_last_to_mean_{window}'] = hist_sales[-1] / (mean_val + 1)
            features[f'ratio_last_to_max_{window}'] = hist_sales[-1] / (max_val + 1)

def _add_growth_features(features, hist_sales, i):
    if i >= 52:
        growth_rates = []
        for j in range(1, min(52, i)):
            if hist_sales[-(j+1)] > 0:
                growth = (hist_sales[-j] - hist_sales[-(j+1)]) / hist_sales[-(j+1)]
                growth_rates.append(growth)
        features['avg_growth_rate_52w'] = np.mean(growth_rates) if growth_rates else 0

def _add_all_time_stats(features, hist_sales):
    features['sales_all_time_max'] = np.max(hist_sales)
    features['sales_all_time_min'] = np.min(hist_sales)
    features['sales_all_time_mean'] = np.mean(hist_sales)
    features['sales_all_time_std'] = np.std(hist_sales)
    features['weeks_of_history'] = len(hist_sales)

def _add_pct_change_features(features, hist_sales, i):
    if i >= 1:
        features['sales_pct_change_1w'] = (hist_sales[-1] - hist_sales[-2]) / (hist_sales[-2] + 1) if i >= 2 else 0
    if i >= 4:
        features['sales_pct_change_4w'] = (hist_sales[-1] - hist_sales[-5]) / (hist_sales[-5] + 1)
