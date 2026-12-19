# MLFlow Learning

Hands-on notes and experiments for learning [MLflow](https://mlflow.org/) experiment tracking: logging parameters, metrics, and artifacts, and comparing runs.

## Setup

```bash
pip install mlflow scikit-learn matplotlib seaborn
```

## Usage

Runs are stored in a local SQLite backend (`mlflow.db`). Start the UI against it:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open http://127.0.0.1:5000 to browse experiments and runs.

## License

[MIT](LICENSE)
