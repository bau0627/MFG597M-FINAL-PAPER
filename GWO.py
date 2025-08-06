import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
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

# 4. GWO hyperparameter definitions (same as ACO for comparability)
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

# 5. Initialize pack of wolves
n_wolves = 50
n_iter = 100
wolves = []
for _ in range(n_wolves):
    wolf = {
        k: np.random.uniform(low, high) if not isinstance(low, int) or k not in ['max_depth','min_child_weight']
        else np.random.randint(low, high+1)
        for k, (low, high) in param_bounds.items()
    }
    # ensure integer params
    wolf['max_depth'] = int(wolf['max_depth'])
    wolf['min_child_weight'] = int(wolf['min_child_weight'])
    wolf['n_estimators'] = int(np.clip(wolf['n_estimators'], *param_bounds['n_estimators']))
    wolves.append(wolf)

# 6. GWO main loop
best_score = -np.inf
best_params = None
convergence = []
start_time = time.time()

for t in range(1, n_iter+1):
    # Evaluate fitness
    scores = []
    for wolf in wolves:
        pipe = make_pipeline(wolf)
        score = cross_val_score(pipe, X, y, cv=cv, scoring='f1_macro', n_jobs=1).mean()
        scores.append(score)
    # Identify alpha, beta, delta
    idx_sorted = np.argsort(scores)[::-1]
    alpha, beta, delta = [wolves[i] for i in idx_sorted[:3]]
    alpha_score = scores[idx_sorted[0]]
    # Update global best
    if alpha_score > best_score:
        best_score = alpha_score
        best_params = alpha.copy()
    convergence.append(alpha_score)
    # Update positions
    a = 2 * (1 - t/n_iter)  # linearly decreasing
    new_wolves = []
    for wolf in wolves:
        updated = {}
        for k, (low, high) in param_bounds.items():
            r1, r2 = np.random.rand(), np.random.rand()
            A1 = 2 * a * r1 - a
            C1 = 2 * r2
            D_alpha = abs(C1 * alpha[k] - wolf[k])
            X1 = alpha[k] - A1 * D_alpha

            r1, r2 = np.random.rand(), np.random.rand()
            A2 = 2 * a * r1 - a
            C2 = 2 * r2
            D_beta = abs(C2 * beta[k] - wolf[k])
            X2 = beta[k] - A2 * D_beta

            r1, r2 = np.random.rand(), np.random.rand()
            A3 = 2 * a * r1 - a
            C3 = 2 * r2
            D_delta = abs(C3 * delta[k] - wolf[k])
            X3 = delta[k] - A3 * D_delta

            new_val = (X1 + X2 + X3) / 3.0
            # clip to bounds
            if k in ['max_depth', 'min_child_weight', 'n_estimators']:
                new_val = int(np.clip(new_val, low, high))
            else:
                new_val = float(np.clip(new_val, low, high))
            updated[k] = new_val
        new_wolves.append(updated)
    wolves = new_wolves

total_time = time.time() - start_time

# 7. Report best parameters and score
print(f"\nGWO finished in {total_time:.1f}s")
print(f"GWO best f1_macro ≈ {best_score:.4f}")
print("GWO best params:", best_params)

# 8. Hold-out split and final evaluation
X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
pipe_final = make_pipeline(best_params)
pipe_final.fit(X_train, y_train)
y_pred = pipe_final.predict(X_val)

print("\nHold-out metrics:")
print(f"  Accuracy       : {accuracy_score(y_val, y_pred):.4f}")
print(f"  Precision_macro: {precision_score(y_val, y_pred, average='macro'):.4f}")
print(f"  Recall_macro   : {recall_score(y_val, y_pred, average='macro'):.4f}")
print(f"  F1_macro       : {f1_score(y_val, y_pred, average='macro'):.4f}")

# 9. Convergence curve
plt.figure(figsize=(8,4))
plt.plot(range(1, n_iter+1), convergence, marker='o')
plt.xlabel('Iteration')
plt.ylabel('CV Macro-F1 Score')
plt.title('GWO Convergence Curve')
plt.grid(True)
plt.tight_layout()
plt.show()

# 10. Feature importance
clf_final = pipe_final.named_steps['clf']
plt.figure(figsize=(10,5))
plot_importance(clf_final, importance_type='gain', show_values=False)
plt.title('Feature Importance (Gain)')
plt.tight_layout()
plt.show()

# 11. 5-Fold CV on final model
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
    'Accuracy':       'accuracy',
    'Precision':      'precision_macro',
    'Recall':         'recall_macro',
    'F1':             'f1_macro'
}
print("\n5-Fold CV on Final Model (mean ± std):")
for name, scorer in metrics.items():
    scores = cross_val_score(final_pipe_cv, X, y, cv=cv, scoring=scorer, n_jobs=1)
    print(f"  {name:<9}: {scores.mean():.4f} ± {scores.std():.4f}")

