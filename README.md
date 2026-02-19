# TabPFN Sales Forecasting

A professional, industry-ready Python package for sales forecasting using [TabPFN](https://github.com/automl/TabPFN).

## 🚀 Overview

This repository upgrades the original notebook-based workflow into a modular, testable, and maintainable Python package (`tabpfn_vn2`). It allows for:
- **Reproducible Feature Engineering**: Centralized logic for creating recursive features.
- **Robust Modeling**: Wrapper around TabPFN with automatic target transformation (Log1p/Standard).
- **Easy Configuration**: Manage paths and parameters via environment variables.

## 📁 Project Structure

```
tabpfn_vn2/
├── src/
│   └── tabpfn_vn2/
│       ├── config.py       # Configuration & Settings
│       ├── data.py         # Data Loading
│       ├── features.py     # Feature Engineering
│       ├── modeling.py     # TabPFN Wrapper
│       ├── pipeline.py     # CLI Orchestration
│       └── utils.py        # Logging
├── tests/                  # Unit & Integration Tests
├── tabpfn_recent_45k_submission.ipynb # Original Loop (Visuals)
├── pyproject.toml          # Build Configuration
└── README.md               # You are here
```

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone <repo-url>
   cd tabpfn_vn2
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   # OR
   pip install -e .[dev]
   ```

## 🏃 Usage

### CLI (Command Line Interface)
You can run the training pipeline directly from the command line:

```bash
python -m tabpfn_vn2.pipeline train --n-estimators 8 --lookback 12
```

### Python API
Use the package in your own scripts or notebooks:

```python
from tabpfn_vn2.data import load_data
from tabpfn_vn2.features import create_recursive_features
from tabpfn_vn2.modeling import TabPFNModel

# 1. Load Data
df_sales, df_stock, df_master = load_data()

# 2. Create Features
df_features = create_recursive_features(df_sales, df_stock, df_master)

# 3. Train Model
model = TabPFNModel(n_estimators=8)
X = df_features.drop(columns=['Sales', 'Date', ...]).values
y = df_features['Sales'].values
model.fit(X, y)
```

## 📓 Notebooks
The original notebook `tabpfn_recent_45k_submission.ipynb` is preserved for visualization purposes. To use the new package within the notebook, simply replace the inline code blocks with imports from `tabpfn_vn2`.

## 🧪 Testing

Run the test suite to ensure everything is working:

```bash
pytest tests/
```

## 🤝 Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License
This project is licensed under the Apache 2.0 License.
