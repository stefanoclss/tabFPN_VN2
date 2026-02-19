# Contributing to TabPFN Sales Forecasting

We welcome contributions! Please follow these guidelines to ensure a smooth workflow.

## Development Setup

1. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install development dependencies**:
   ```bash
   pip install -e .[dev]
   ```

3. **Install pre-commit hooks** (optional but recommended):
   ```bash
   pre-commit install
   ```

## Code Quality

We use `black` for formatting and `ruff` for linting.
- **Format code**: `black .`
- **Lint code**: `ruff check .`
- **Type check**: `mypy .`

## Running Tests

Run all tests with `pytest`:
```bash
pytest
```

## Pull Request Process

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/amazing-feature`).
3. Commit your changes.
4. Push to the branch.
5. Open a Pull Request.
