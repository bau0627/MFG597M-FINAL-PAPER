import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb

from scipy.optimize import differential_evolution
from sklearn.model_selection import (
    StratifiedKFold, train_test_split, cross_val_score
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.preprocessing import StandardScaler
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# 1. Load & preprocess
df = pd.read_csv('water_potability.csv')
df.fillna(df.median(), inplace=True)
X = df.drop('Potability', axis=1)
y = df['Potability']

# 2. Compute class‑imbalance weight
neg, pos = np.bincount(y)
scale_pos_weight = neg / pos

# 3. Pipeline factory
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
def make_pipeline(params):
    clf = XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=1,
        **params
    )
    return Pipeline([
        ('smote', SMOTE(random_state=42)),
        ('scaler', StandardScaler()),
        ('clf', clf)
    ])

# 4. Hyperparameter search via Differential Evolution
#    We will maximize f1_macro, so we minimize (-mean_f1)
bounds = [
    (50, 300),    # n_estimators
    (3, 9),       # max_depth
    (0.01, 0.2),  # learning_rate
    (0.6, 1.0),   # subsample
    (0.6, 1.0),   # colsample_bytree
    (0.0, 0.5),   # gamma
    (1, 7),       # min_child_weight
    (0.0, 0.5),   # reg_alpha
    (1.0, 2.0),   # reg_lambda
]

def objective(x):
    # map vector → discrete/continuous params
    p = {
        'n_estimators':     int(round(x[0])),
        'max_depth':        int(round(x[1])),
        'learning_rate':    float(x[2]),
        'subsample':        float(x[3]),
        'colsample_bytree': float(x[4]),
        'gamma':            float(x[5]),
        'min_child_weight': int(round(x[6])),
        'reg_alpha':        float(x[7]),
        'reg_lambda':       float(x[8]),
    }
    pipe = make_pipeline(p)
    # 5‑fold CV f1_macro
    scores = cross_val_score(
        pipe, X, y,
        cv=cv,
        scoring='f1_macro',
        n_jobs=1
    )
    return -scores.mean()

# run DE once
start = time.time()
result = differential_evolution(
    objective,
    bounds,
    maxiter=20,      # you can increase for better search
    popsize=15,      # population size
    polish=True,
    seed=42,
    disp=True
)
print(f"DE finished in {time.time() - start:.1f}s")

# best solution
best_x      = result.x
best_params = {
    'n_estimators':     int(round(best_x[0])),
    'max_depth':        int(round(best_x[1])),
    'learning_rate':    float(best_x[2]),
    'subsample':        float(best_x[3]),
    'colsample_bytree': float(best_x[4]),
    'gamma':            float(best_x[5]),
    'min_child_weight': int(round(best_x[6])),
    'reg_alpha':        float(best_x[7]),
    'reg_lambda':       float(best_x[8]),
}
print("DE best f1_macro ≈", -result.fun)
print("DE best params:", best_params)

# ──────────────────────────────────────────────────
# 5. Hold‑out split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# 6. SMOTE + scaling
sm = SMOTE(random_state=42)
X_res, y_res   = sm.fit_resample(X_train, y_train)
scaler         = StandardScaler()
X_res_scaled   = scaler.fit_transform(X_res)
X_val_scaled   = scaler.transform(X_val)

# 7. Prepare DMatrix
dtrain = xgb.DMatrix(X_res_scaled, label=y_res)
dval   = xgb.DMatrix(X_val_scaled, label=y_val)

# 8. Build xgb.train params
xgb_params = {
    'objective':        'binary:logistic',
    'eval_metric':      'logloss',
    'scale_pos_weight': scale_pos_weight,
    **best_params,
    'seed':             42
}
num_round   = best_params['n_estimators']
evals_result = {}

# 9. Train with early stopping
bst = xgb.train(
    xgb_params,
    dtrain,
    num_boost_round=num_round,
    evals=[(dtrain, 'train'), (dval, 'validation')],
    early_stopping_rounds=10,
    evals_result=evals_result,
    verbose_eval=False
)
print(f"Final xgb.train complete, best_iteration={bst.best_iteration}")

# 10. Hold‑out evaluation
y_pred = (bst.predict(dval, iteration_range=(0, bst.best_iteration)) > 0.5).astype(int)
print("\nHold‑out metrics:")
print(f"  Accuracy       : {accuracy_score(y_val, y_pred):.4f}")
print(f"  Precision_macro: {precision_score(y_val, y_pred, average='macro'):.4f}")
print(f"  Recall_macro   : {recall_score(y_val, y_pred, average='macro'):.4f}")
print(f"  F1_macro       : {f1_score(y_val, y_pred, average='macro'):.4f}")

# 11. Plot Validation F1 vs. iteration
f1_per_round = [
    f1_score(
        y_val,
        (bst.predict(dval, iteration_range=(0, i)) > 0.5).astype(int),
        average='macro'
    )
    for i in range(1, bst.best_iteration + 1)
]
plt.figure()
plt.plot(range(1, bst.best_iteration + 1), f1_per_round, marker='o')
plt.xlabel('Boosting Round')
plt.ylabel('Macro‑F1 Score')
plt.title('Validation F1 vs. Iteration')
plt.tight_layout()
plt.show()

# 12. Feature importance
imp = bst.get_score(importance_type='weight')
imp_df = (
    pd.DataFrame.from_dict(imp, orient='index', columns=['importance'])
      .reset_index().rename(columns={'index':'feature'})
      .sort_values('importance', ascending=False)
)
plt.figure()
plt.bar(imp_df['feature'], imp_df['importance'])
plt.xlabel('Feature')
plt.ylabel('Split‑Count Importance')
plt.title('Feature Importance Ranking')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 13. 5‑Fold CV on final model
final_pipe_cv = Pipeline([
    ('smote', SMOTE(random_state=42)),
    ('scaler', StandardScaler()),
    ('clf', XGBClassifier(
        **best_params,
        objective='binary:logistic',
        eval_metric='logloss',
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=1
    ))
])
metrics = {
    'accuracy':  'accuracy',
    'precision': 'precision_macro',
    'recall':    'recall_macro',
    'f1':        'f1_macro'
}
print("\n5‑Fold CV on Final Model (mean ± std):")
for name, scorer in metrics.items():
    scores = cross_val_score(
        final_pipe_cv, X, y,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring=scorer,
        n_jobs=1
    )
    print(f"  {name:<9}: {scores.mean():.4f} ± {scores.std():.4f}")
