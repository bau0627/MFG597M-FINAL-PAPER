import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import (
    StratifiedKFold, train_test_split, cross_val_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)
from xgboost import XGBClassifier, plot_importance

# 1. Load & preprocess data
df = pd.read_csv('water_potability.csv')
df.fillna(df.median(), inplace=True)
X = df.drop('Potability', axis=1)
y = df['Potability']

# 2. Compute class imbalance weight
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

# 4. ACO hyperparameter definitions
param_bounds = {
    'n_estimators':     (50, 300),
    'max_depth':        (3, 9),
    'learning_rate':    (0.01, 0.2),
    'subsample':        (0.6, 1.0),
    'colsample_bytree': (0.6, 1.0),
    'gamma':            (0.0, 0.5),
    'min_child_weight': (1, 7),
    'reg_alpha':        (0.0, 0.5),
    'reg_lambda':       (1.0, 2.0)
}

# Discretize each into levels
levels = {}
n_levels = 10
for k, (low, high) in param_bounds.items():
    if k in ['n_estimators', 'max_depth', 'min_child_weight']:
        levels[k] = list(range(int(low), int(high)+1))
    else:
        levels[k] = list(np.linspace(low, high, n_levels))

# Initialize pheromones uniformly
pheromone = {k: np.ones(len(v)) for k, v in levels.items()}
rho = 0.1              # evaporation rate
n_ants = 50
n_iter = 100

best_score = -np.inf
best_params = None
best_per_iter = []

start_time = time.time()
for it in range(n_iter):
    ant_scores = []
    ant_params = []
    for _ in range(n_ants):
        # sample hyperparams by pheromone-proportional probability
        sampled = {}
        for k, vals in levels.items():
            probs = pheromone[k] / pheromone[k].sum()
            idx = np.random.choice(len(vals), p=probs)
            sampled[k] = vals[idx]
            ant_params.append((k, idx))
        # evaluate
        pipe = make_pipeline(sampled)
        scores = cross_val_score(pipe, X, y, cv=cv, scoring='f1_macro', n_jobs=1)
        mean_f1 = scores.mean()
        ant_scores.append((mean_f1, sampled))
    # find best ant this iteration
    it_best_score, it_best_params = max(ant_scores, key=lambda x: x[0])
    best_per_iter.append(it_best_score)
    if it_best_score > best_score:
        best_score = it_best_score
        best_params = it_best_params
    # pheromone update
    for mean_f1, sampled in ant_scores:
        for k, vals in levels.items():
            idx = vals.index(sampled[k])
            pheromone[k][idx] += mean_f1
    # evaporation
    for k in pheromone:
        pheromone[k] *= (1 - rho)

total_time = time.time() - start_time
print(f"ACO finished in {total_time:.1f}s")
print(f"ACO best f1_macro ≈ {best_score:.4f}")
print("ACO best params:", best_params)

# 5. Hold‑out split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# 6. Train final model
pipe_final = make_pipeline(best_params)
pipe_final.fit(X_train, y_train)

# 7. Hold‑out evaluation
y_pred = pipe_final.predict(X_val)
print("\nHold‑out metrics:")
print(f"  Accuracy      : {accuracy_score(y_val, y_pred):.4f}")
print(f"  Precision_macro: {precision_score(y_val, y_pred, average='macro'):.4f}")
print(f"  Recall_macro  : {recall_score(y_val, y_pred, average='macro'):.4f}")
print(f"  F1_macro      : {f1_score(y_val, y_pred, average='macro'):.4f}")

# 8. Convergence curve
plt.figure(figsize=(8,4))
plt.plot(range(1, n_iter+1), best_per_iter, marker='o')
plt.xlabel('Iteration')
plt.ylabel('CV Macro-F1 Score')
plt.title('ACO Convergence Curve')
plt.grid(True)
plt.tight_layout()
plt.show()

# 9. Feature importance
clf_final = pipe_final.named_steps['clf']
plt.figure(figsize=(10,5))
plot_importance(clf_final, importance_type='gain', show_values=False)
plt.title('Feature Importance (Gain)')
plt.tight_layout()
plt.show()

# 10. 5‑Fold CV on Final Model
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
        cv=cv,
        scoring=scorer,
        n_jobs=1
    )
    print(f"  {name:<9}: {scores.mean():.4f} ± {scores.std():.4f}")
