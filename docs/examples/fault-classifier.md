# EV Fleet Fault Classification

This example demonstrates how to use synthetic electric vehicle fleet data to train and evaluate a machine learning model for fault classification.

## What the notebook covers

- Loading synthetic EV fleet data.
- Extracting daily vehicle-level features.
- Creating fault-injection labels from ground-truth data.
- Training a Random Forest classifier using scikit-learn.
- Evaluating performance with a classification report and confusion matrix.
- Analysing vehicle-level early warnings before the first recorded symptom.

## Requirements

Python 3.11 or later.

Install the synthetic data package and notebook dependencies from the repository root:

```bash
pip install -e packages/synthdata
pip install pandas matplotlib scikit-learn pyarrow jupyter
```

## Generate the dataset

From the repository root, run:

```bash
cvsynth generate examples/fault-classifier.yaml --seed 42 --out data-classifier/
```

The notebook expects the generated `signals.parquet` and `labels.csv` files in the `data-classifier/` directory.

## Run the notebook

Start Jupyter from the repository root:

```bash
jupyter notebook
```

Open `examples/fault-classifier.ipynb` and run all cells.

## Reproducibility

The example uses a fixed random seed (`42`) and a version-controlled scenario configuration. The dataset can be regenerated using the command above.

## Limitations

The dataset is synthetic. Classification measures fault-injection status, while early-warning analysis compares vehicle-level predictions against first recorded symptom timestamps. Early-warning results are limited to vehicles with observations available before their first symptom.

These results are intended as a demonstration and should not be interpreted as evidence of real-world vehicle safety or fault-detection performance.