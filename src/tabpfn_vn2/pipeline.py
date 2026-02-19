import click
import logging
import pandas as pd
from pathlib import Path
from tabpfn_client import init
from .utils import setup_logging
from .config import settings
from .data import load_data, load_submission_template
from .features import create_recursive_features
from .modeling import TabPFNModel

logger = logging.getLogger(__name__)

@click.group()
def cli():
    """TabPFN Forecasting Pipeline CLI"""
    setup_logging()
    init() # Initialize TabPFN client

@cli.command()
@click.option("--n-estimators", default=8, help="Number of estimators for TabPFN")
@click.option("--lookback", default=12, help="Weeks of history to use")
def train(n_estimators, lookback):
    """
    Train the forecasting model.
    """
    logger.info("Starting training pipeline...")
    
    # 1. Load Data
    try:
        df_sales, df_stock, df_master = load_data()
    except FileNotFoundError as e:
        logger.error(str(e))
        return

    # 2. Feature Engineering
    logger.info("Generating features...")
    df_features = create_recursive_features(
        df_sales, df_stock, df_master, min_lookback_weeks=lookback
    )
    
    if df_features.empty:
        logger.error("No features generated. Exiting.")
        return

    # 3. Prepare Training Data
    # Sort by date
    df_features['Date'] = pd.to_datetime(df_features['Date'])
    df_sorted = df_features.sort_values('Date').reset_index(drop=True)
    
    # Take last 49k rows (as per original logic, though this might need parameterizing)
    n_train = min(49000, len(df_sorted))
    df_train = df_sorted.tail(n_train).reset_index(drop=True)
    
    feature_cols = [col for col in df_train.columns if col not in ['Store', 'Product', 'Date', 'Sales']]
    
    # Simple label encoding for categorical features (should be improved in future loop)
    # For now, just ensuring they are numeric or handled
    # (The original notebook used simple LabelEncoder which is stateful. 
    # Ideally we'd fit a transformer and save it. For simplicity in this refactor, 
    # we'll assume features are ready or add a TODO)
    # TODO: add proper preprocessing pipeline
    
    X_train = df_train[feature_cols].select_dtypes(include=['number']).values
    y_train = df_train['Sales'].values
    
    # 4. Train Model
    model = TabPFNModel(n_estimators=n_estimators)
    metrics = model.fit(X_train, y_train)
    
    click.echo(f"Training completed. Metrics: {metrics}")
    
    # TODO: Save model artifact (pickle/joblib) if needed
    
@cli.command()
def predict():
    """
    Generate predictions (stub for now).
    """
    logger.info("Prediction pipeline not fully implemented yet.")
    click.echo("Please implement the full prediction loop similar to training.")

if __name__ == "__main__":
    cli()
