"""
compare.py — Fit the chosen linear and nonlinear model on the training rows and compare them with the baseline model on the validation rows.

From the repository root, after LASSO_ALPHA and NONLINEAR are set in src/config.py:
  python src/compare.py
Writes reports/comparison_mae.csv, reports/lasso_coefficients.csv, reports/importance.csv, and data/modeling/validation_forecasts.pkl, which report.py reads.
Complete as supplied.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

import config
import evaluate
import models

FORECASTS = config.DATASET.parent / "validation_forecasts.pkl"


def main():
    """
    Purpose: Fit both models, write the comparison tables, and save the validation forecasts.
    In: none
    Out: none
    """

    warnings.filterwarnings("ignore", message="Objective did not converge")
    train, valid, stations = models.load_rows()
    X_train, X_valid = models.model_matrix(train, stations), models.model_matrix(valid, stations)
    linear = models.linear_model(config.LASSO_ALPHA).fit(X_train, train["change"])
    nonlinear = models.nonlinear_model(**config.NONLINEAR).fit(X_train, train["change"])
    forecasts = {"baseline": valid["change_mean4"].to_numpy(), "linear": linear.predict(X_valid), "nonlinear": nonlinear.predict(X_valid)}

    # Part 3, item 1: the three forecasts on the same validation rows
    table = evaluate.mae_breakdown(valid, forecasts).rename_axis("breakdown")
    table.to_csv(config.REPORTS / "comparison_mae.csv")
    print(table)

    # Part 1, item 3: the features Lasso keeps
    coefficients = pd.Series(linear[-1].coef_, index=linear[0].get_feature_names_out(), name="coefficient")
    kept = coefficients[coefficients.abs() > 1e-8].sort_values(key=np.abs, ascending=False)
    kept.rename_axis("feature").to_csv(config.REPORTS / "lasso_coefficients.csv")
    print(f"Lasso keeps {len(kept)} of {len(coefficients)} coefficients at alpha {config.LASSO_ALPHA}")

    # Part 3, item 2: permutation importance on a fixed sample of validation rows
    sample = valid.sample(4000, random_state=0).index
    result = permutation_importance(nonlinear, X_valid.loc[sample], valid.loc[sample, "change"], scoring="neg_mean_absolute_error",
                                    n_repeats=3, random_state=0)
    importance = pd.Series(result.importances_mean, index=X_valid.columns, name="importance").sort_values(ascending=False).round(4)
    importance.rename_axis("feature").to_csv(config.REPORTS / "importance.csv")
    print(importance.head(10))

    pd.to_pickle(forecasts, FORECASTS)
    print(f"Saved the validation forecasts to {FORECASTS.relative_to(config.REPO_ROOT)}")


if __name__ == "__main__":
    main()
