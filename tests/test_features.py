import pytest
import pandas as pd
import numpy as np
from tabpfn_vn2.features import create_recursive_features

@pytest.fixture
def mock_sales_data():
    date_cols = pd.date_range(start='2023-01-01', periods=20, freq='W-MON').astype(str).tolist()
    data = {
        'Store': ['S1', 'S2'],
        'Product': ['P1', 'P2'],
    }
    for col in date_cols:
        data[col] = np.random.randint(0, 100, size=2)
    return pd.DataFrame(data)

@pytest.fixture
def mock_stock_data(mock_sales_data):
    df_stock = mock_sales_data.copy()
    feature_cols = [c for c in df_stock.columns if c not in ['Store', 'Product']]
    for col in feature_cols:
        df_stock[col] = np.random.choice([0, 1], size=len(df_stock))
    return df_stock

@pytest.fixture
def mock_master_data():
    return pd.DataFrame({
        'Store': ['S1', 'S2'],
        'Product': ['P1', 'P2'],
        'ProductGroup': ['G1', 'G2'],
        'Division': ['D1', 'D2'],
        'Department': ['Dep1', 'Dep2'],
        'DepartmentGroup': ['DG1', 'DG2'],
        'StoreFormat': ['F1', 'F2'],
        'Format': ['Form1', 'Form2']
    })

def test_feature_generation_structure(mock_sales_data, mock_stock_data, mock_master_data):
    """
    Test that feature generation returns a DataFrame with expected structure.
    """
    df_features = create_recursive_features(
        mock_sales_data, mock_stock_data, mock_master_data, min_lookback_weeks=12
    )
    
    # Check that we got results
    assert not df_features.empty
    
    # Check key columns exist
    assert 'Sales' in df_features.columns
    assert 'Store' in df_features.columns
    assert 'year' in df_features.columns
    
    # Check recursive features exist
    assert any(col.startswith('sales_lag_') for col in df_features.columns)
    assert any(col.startswith('sales_mean_') for col in df_features.columns)

def test_short_lookback(mock_sales_data, mock_stock_data, mock_master_data):
    """
    Test feature generation with a very short lookback period.
    """
    df_features = create_recursive_features(
        mock_sales_data, mock_stock_data, mock_master_data, min_lookback_weeks=2
    )
    assert not df_features.empty
    # Should have more rows as we start earlier
    assert len(df_features) > 0
