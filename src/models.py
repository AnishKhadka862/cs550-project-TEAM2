"""
models.py — The feature matrix, time-aware folds, the linear and the nonlinear model, and the hyperparameter search.

Every function that raises NotImplementedError is the team's work; keep its name, arguments, and output as the
docstring states. load_rows, feature_columns, time_folds, and search are complete. Set NUMERIC and CATEGORICAL
to the columns of the team's own dataset. The team may add functions.
"""
import time

import numpy as np
import pandas as pd

import config
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# The feature columns of the model. The target and every column computed from the target of the same row stay out (D2 Part 7).
NUMERIC = ["change_w1", "change_mean4", "change_w52", "temperature", "precipitation"]
CATEGORICAL = ["weekday", "block", "month", "holiday", "game_start", "game_end", "station_id"]


def load_rows():
    """
    Purpose: Read the modeling dataset written by build_dataset.py and split it into training and validation rows.
    In: none (paths and dates from config.py)
    Out: tuple of (training DataFrame, validation DataFrame, list of the 100 station IDs)
    """

    # the same rows as the baseline model: rows without change_mean4 have no baseline forecast
    data = pd.read_pickle(config.DATASET).dropna(subset=["change_mean4"])
    stations = list(pd.read_csv(config.EXTERNAL / "stations.csv")["station_id"])
    train = data[data["day"] < config.TRAIN_END].reset_index(drop=True)
    valid = data[data["day"].between(config.TRAIN_END, config.VALID_LAST)].reset_index(drop=True)

    return train, valid, stations


def feature_columns():
    """
    Purpose: List the numeric and the categorical columns a model uses.
    In: none
    Out: tuple of (list of numeric column names, list of categorical column names)
    """

    return list(NUMERIC), list(CATEGORICAL)


def model_matrix(frame, stations):
    """
    Purpose: Select the feature columns of dataset rows, with station_id as a category of the fixed station list, so that production rows are encoded the same way as training rows.
    In: frame (DataFrame) dataset rows; stations (list) the 100 station IDs from external/stations.csv
    Out: DataFrame with the columns in NUMERIC and CATEGORICAL, one row per row of frame, in the same order
    """

    numeric, categorical = feature_columns()
    matrix = frame[numeric + categorical].copy()
    # Enforce the fixed production station vocabulary while retaining unknown handling
    # in the encoder for defensive compatibility with later data.
    matrix["station_id"] = pd.Categorical(matrix["station_id"], categories=stations)
    return matrix


def time_folds(days, train_end, n_folds=3, fold_weeks=4):
    """
    Purpose: Build time-aware folds on training rows: each fold is validated on whole weeks that lie after all of its training days.
    In: days (Series of datetime) the day of every training row; train_end (Timestamp) the first day after the training period; n_folds (int) number of folds; fold_weeks (int) weeks in each validation fold
    Out: list of n_folds tuples (training positions, validation positions), each a numpy array of row positions, the last fold ending the day before train_end
    """

    days = days.to_numpy()
    folds = []

    # the last fold ends the day before train_end; earlier folds step back fold_weeks at a time
    for k in range(n_folds, 0, -1):
        start = np.datetime64(train_end - pd.Timedelta(weeks=fold_weeks * k))
        end = start + np.timedelta64(7 * fold_weeks, "D")
        folds.append((np.flatnonzero(days < start), np.flatnonzero((days >= start) & (days < end))))

    return folds


def linear_model(alpha=None):
    """
    Purpose: Build the linear model: imputation and scaling of the numeric columns and one-hot encoding of the categorical columns, each fitted on the training rows only, followed by Lasso.
    In: alpha (float or None) Lasso strength, None for an unregularized linear regression
    Out: unfitted scikit-learn Pipeline whose first step is a ColumnTransformer and whose last step is Lasso(alpha) or LinearRegression()
    """

    numeric, categorical = feature_columns()
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preparation = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical),
    ], verbose_feature_names_out=True)
    estimator = LinearRegression() if alpha is None else Lasso(alpha=alpha, max_iter=5000)
    return Pipeline([("preparation", preparation), ("model", estimator)])


def nonlinear_model(**params):
    """
    Purpose: Build the team's nonlinear model (gradient boosting, a random forest, or a neural network) with its column preparation.
    In: params (keyword arguments) the model's hyperparameters, as in config.NONLINEAR
    Out: unfitted scikit-learn Pipeline whose first step is a ColumnTransformer; it accepts missing values in the history features
    """

    numeric, categorical = feature_columns()
    preparation = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ], verbose_feature_names_out=True)
    estimator = HistGradientBoostingRegressor(random_state=0, **params)
    return Pipeline([("preparation", preparation), ("model", estimator)])


def search(make_model, grid, matrix, target, folds, describe=None):
    """
    Purpose: Fit one model per setting and fold and record the MAE on each validation fold and the time taken.
    In: make_model (callable) returns an unfitted model for the keyword arguments of one setting; grid (list of dict) the settings; matrix (DataFrame) from model_matrix; target (Series) net change of the same rows; folds (list) from time_folds; describe (callable or None) returns a dict of extra columns for the model fitted on the last fold
    Out: DataFrame with one row per setting: the setting's values, fold 1 to fold n (MAE), mean MAE, the extra columns, and seconds, MAE rounded to 3 decimals
    """

    rows = []

    # every setting is fitted on every fold; the extra columns describe the model of the last fold
    for params in grid:
        started = time.time()
        maes = []

        for train_pos, valid_pos in folds:
            model = make_model(**params).fit(matrix.iloc[train_pos], target.iloc[train_pos])
            maes.append(float(np.abs(target.iloc[valid_pos] - model.predict(matrix.iloc[valid_pos])).mean()))

        extra = describe(model) if describe is not None else {}
        rows.append({**params, **{f"fold {i + 1}": round(m, 3) for i, m in enumerate(maes)},
                     "mean MAE": round(float(np.mean(maes)), 3), **extra, "seconds": round(time.time() - started, 1)})

    return pd.DataFrame(rows)
