import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any

import optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import PowerTransformer, StandardScaler, PolynomialFeatures
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from imblearn.pipeline import Pipeline
from imblearn.combine import SMOTEENN
from xgboost import XGBClassifier


def load_data(path: str) -> pd.DataFrame:
    """
    Load dataset and impute missing values with medians.
    """
    df = pd.read_csv(path)
    df.fillna(df.median(), inplace=True)
    return df


def preprocess(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate polynomial interactions and stabilize distributions.
    """
    X = df.drop('Potability', axis=1)
    y = df['Potability'].values

    X = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False).fit_transform(X)
    X = PowerTransformer(method='yeo-johnson').fit_transform(X)
    return X, y


def define_search_space(trial: optuna.trial.Trial) -> Dict[str, Any]:
    """
    Sample hyperparameters for XGBClassifier.
    """
    return {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 9),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'gamma': trial.suggest_float('gamma', 0.0, 0.5),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 7),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 0.5),
        'reg_lambda': trial.suggest_float('reg_lambda', 1.0, 2.0)
    }


def objective(trial: optuna.trial.Trial, X: np.ndarray, y: np.ndarray, scale_pos_weight: float) -> float:
    """
    Optuna objective: return mean F1 from cross-validated pipeline.
    """
    params = define_search_space(trial)
    clf = XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=1,
        **params
    )
    selector = SelectFromModel(
        estimator=XGBClassifier(n_estimators=50, max_depth=3, random_state=42),
        threshold='median'
    )
    pipe = Pipeline([
        ('smoteenn', SMOTEENN(random_state=42)),
        ('scaler', StandardScaler()),
        ('sel', selector),
        ('clf', clf)
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    try:
        scores = cross_val_score(pipe, X, y, cv=cv, scoring='f1_macro', n_jobs=1)
        return scores.mean()
    except Exception:
        return 0.0


def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute evaluation metrics.
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': precision_score(y_true, y_pred, average='macro'),
        'recall_macro': recall_score(y_true, y_pred, average='macro'),
        'f1_macro': f1_score(y_true, y_pred, average='macro')
    }


def main():
    df = load_data('water_potability.csv')
    X, y = preprocess(df)

    neg, pos = np.bincount(y)
    scale_pos_weight = neg / pos

    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    func = lambda trial: objective(trial, X, y, scale_pos_weight)
    study.optimize(func, n_trials=50, n_jobs=1)

    best_params = study.best_params
    print('Best params:', best_params)

    # final train-test split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    final_pipe = Pipeline([
        ('smoteenn', SMOTEENN(random_state=42)),
        ('scaler', StandardScaler()),
        ('sel', SelectFromModel(
            estimator=XGBClassifier(n_estimators=50, max_depth=3, random_state=42),
            threshold='median'
        )),
        ('clf', XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss',
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=1,
            **best_params
        ))
    ])
    final_pipe.fit(X_train, y_train)

    preds = final_pipe.predict(X_val)
    metrics = evaluate_metrics(y_val, preds)
    print('Validation Metrics:')
    for k, v in metrics.items(): print(f"  {k}: {v:.4f}")

if __name__ == '__main__':
    main()
