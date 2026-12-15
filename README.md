# Classic ML Model Comparison

Three notebooks that compare the same four scikit-learn models on three public datasets: one balanced classification problem, one imbalanced classification problem, and one regression problem. Each notebook trains the models, scores them on a held-out test set, and ends with short written findings.

## Notebooks

| Notebook | Task | Dataset | Models |
|---|---|---|---|
| `BreastCancer.ipynb` | Balanced binary classification | Wisconsin breast cancer (569 rows, 30 features) | Logistic Regression, SVM (RBF), Random Forest, Gradient Boosting |
| `PimaDiabetes.ipynb` | Imbalanced binary classification | Pima Indians diabetes (768 rows, 8 features) | Same four, default and with class weights |
| `CaliforniaHousing.ipynb` | Regression | California housing (20,640 rows, 8 features) | Linear Regression, SVR, Random Forest, Gradient Boosting |

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

The diabetes notebook downloads its CSV from a public URL, and the housing notebook downloads its data through scikit-learn, so both need an internet connection on the first run.

## Results

All scores are on a 20% test split with `random_state=42`. Features are standardised using statistics from the training split only.

**Breast cancer (114 test rows)**

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.982 | 0.986 | 0.995 |
| SVM (RBF) | 0.982 | 0.986 | 0.995 |
| Random Forest | 0.956 | 0.966 | 0.994 |
| Gradient Boosting | 0.956 | 0.966 | 0.991 |

**California housing (4,128 test rows)**

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| Linear Regression | 0.533 | 0.746 | 0.576 |
| SVR | 0.399 | 0.597 | 0.728 |
| Random Forest | 0.328 | 0.506 | 0.805 |
| Gradient Boosting | 0.372 | 0.542 | 0.776 |

**Pima diabetes, recall before and after class weighting (154 test rows)**

| Model | Default | Class weights |
|---|---|---|
| Logistic Regression | 0.519 | 0.704 |
| SVM (RBF) | 0.611 | 0.778 |
| Random Forest | 0.593 | 0.704 |
| Gradient Boosting | 0.593 | 0.704 |

Precision dropped for every model after weighting, so the gain in recall came with more false alarms.

## Limitations

- Each result comes from a single train/test split. There is no cross-validation or confidence interval, so small gaps between models should not be read as real differences.
- Models use mostly default hyperparameters and are not tuned.
- The diabetes data has zeros in columns such as insulin and skin thickness that likely mean missing values. The notebook does not impute them.
- California housing prices are capped at 5.0 ($500,000), which limits how well any model can fit the top of the range.
- These are learning notebooks on small public datasets, not clinical or valuation tools.

## Cross-validation check

On the breast cancer data, 5-fold stratified cross-validation (accuracy, mean and standard deviation) gives: Logistic Regression 0.974 ± 0.017, SVM (RBF) 0.977 ± 0.016, Random Forest 0.956 ± 0.012, Gradient Boosting 0.947 ± 0.018. The two leading models are within one standard deviation of each other, so the single-split tie is not a real difference.

## Possible next steps

- Add 5-fold cross-validation so model gaps come with a spread.
- Impute the zero values in the diabetes columns and compare scores.
- Try a few decision thresholds on the diabetes task.
