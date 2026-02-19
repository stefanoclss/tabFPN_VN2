import pandas as pd
from pathlib import Path
from typing import Tuple
import logging
from .config import settings

logger = logging.getLogger(__name__)

def load_data(
    data_dir: Path = settings.DATA_DIR,
    file_sales: str = settings.FILE_SALES,
    file_stock: str = settings.FILE_STOCK,
    file_master: str = settings.FILE_MASTER
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load all required CSV files.
    """
    sales_path = data_dir / file_sales
    stock_path = data_dir / file_stock
    master_path = data_dir / file_master
    
    logger.info(f"Loading data from {data_dir}")
    
    if not sales_path.exists():
        raise FileNotFoundError(f"Sales file not found: {sales_path}")
    if not stock_path.exists():
        raise FileNotFoundError(f"Stock file not found: {stock_path}")
    if not master_path.exists():
        raise FileNotFoundError(f"Master file not found: {master_path}")
        
    df_sales = pd.read_csv(sales_path)
    df_stock = pd.read_csv(stock_path)
    df_master = pd.read_csv(master_path)
    
    logger.info(f"Sales data shape: {df_sales.shape}")
    logger.info(f"Stock data shape: {df_stock.shape}")
    logger.info(f"Master data shape: {df_master.shape}")
    
    return df_sales, df_stock, df_master

def load_submission_template(
    data_dir: Path = settings.DATA_DIR, 
    file_template: str = settings.FILE_TEMPLATE
) -> pd.DataFrame:
    path = data_dir / file_template
    if not path.exists():
        raise FileNotFoundError(f"Template file not found: {path}")
    return pd.read_csv(path)
