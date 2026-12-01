"""
search.py — Choose the Lasso strength and the nonlinear model's hyperparameters on time-aware folds inside the training period.

From the repository root:
  python src/search.py
Writes reports/search_lasso.csv, reports/search_nonlinear.csv, reports/lasso_fold_errors.csv, and figures/lasso_path.png,
and prints the setting each rule chooses. The chosen values go into src/config.py as LASSO_ALPHA and NONLINEAR.
Complete as supplied; set NONLINEAR_GRID to the hyperparameters of the team's nonlinear model.
"""
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import config
import models

ALPHAS = [0.01, 0.03, 0.1, 0.3, 1.0]

# The settings tried for the nonlinear model: keyword arguments of models.nonlinear_model. The example is for gradient boosting.
NONLINEAR_GRID = [{"learning_rate": rate, "max_leaf_nodes": leaves} for rate in (0.05, 0.1) for leaves in (31, 63)]


def main():
    """
    Purpose: Run the Lasso path and the nonlinear search on the folds and write their tables and the path plot.
    In: none
    Out: none
    """

    warnings.filterwarnings("ignore", message="Objective did not converge")
    train, _, stations = models.load_rows()
    X = models.model_matrix(train, stations)
    folds = models.time_folds(train["day"], config.TRAIN_END)
    config.REPORTS.mkdir(exist_ok=True)
    config.FIGURES.mkdir(exist_ok=True)

    # the Lasso path: error and nonzero coefficients for every strength
    nonzero = lambda model: {"nonzero_coefficients": int((np.abs(model[-1].coef_) > 1e-8).sum())}
    lasso = models.search(models.linear_model, [{"alpha": a} for a in ALPHAS], X, train["change"], folds, describe=nonzero)
    lasso.to_csv(config.REPORTS / "search_lasso.csv", index=False)
    print(lasso.to_string(index=False))

    # error and nonzero coefficients against the strength
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(lasso["alpha"], lasso["mean MAE"], marker="o", color="black")
    ax.set_xscale("log")
    ax.set_xlabel("Lasso strength (alpha)")
    ax.set_ylabel("cross-validation MAE")
    right = ax.twinx()
    right.plot(lasso["alpha"], lasso["nonzero_coefficients"], marker="s", color="tab:blue")
    right.set_ylabel("nonzero coefficients")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "lasso_path.png", dpi=150)
    close = lasso[lasso["mean MAE"] <= lasso["mean MAE"].min() + 0.01]
    print(f"Largest strength within 0.01 bikes of the lowest error: {close['alpha'].max()}")

    # where the linear model errs most on the last fold, by block and weekday or weekend (Part 2)
    fit_rows, test_rows = folds[-1]
    fold_model = models.linear_model(float(close["alpha"].max())).fit(X.iloc[fit_rows], train["change"].iloc[fit_rows])
    fold = train.iloc[test_rows]
    fold = fold.assign(error=np.abs(fold["change"] - fold_model.predict(X.iloc[test_rows])),
                       day_type=np.where(fold["weekday"] >= 5, "weekend", "weekday"))
    errors = fold.groupby(["block", "day_type"])["error"].mean().unstack().round(3)
    errors.to_csv(config.REPORTS / "lasso_fold_errors.csv")
    print("Lasso MAE on the last fold, by block (rows) and day type (columns):")
    print(errors)

    nonlinear = models.search(models.nonlinear_model, NONLINEAR_GRID, X, train["change"], folds)
    nonlinear.to_csv(config.REPORTS / "search_nonlinear.csv", index=False)
    print(nonlinear.to_string(index=False))
    best = NONLINEAR_GRID[int(nonlinear["mean MAE"].idxmin())]
    print(f"Lowest mean fold error: {best}")


if __name__ == "__main__":
    main()
