import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, cross_validate

# 1. POP AND ITERATIONS
POP_SIZE = 50
MAX_ITER = 100
SEED = 42

# 2. Load and preprocess
df = pd.read_csv('water_potability.csv')
df.fillna(df.median(), inplace=True)
X = df.drop('Potability', axis=1).values
y = df['Potability'].values
feature_names = df.drop('Potability', axis=1).columns.tolist()

# 3. HHO with 6‑dim search (n_estimators, max_depth, lr, subsample, colsample, gamma)
def hho_optimize(objf, lb, ub, dim, pop_size, max_iter):
    np.random.seed(SEED)
    X_pop = np.random.uniform(lb, ub, (pop_size, dim))
    fitness = np.array([objf(ind) for ind in X_pop])
    best_idx = np.argmin(fitness)
    rabbit_pos = X_pop[best_idx].copy()
    rabbit_fit = fitness[best_idx]

    # track best F1 at each generation
    f1_curve = []
    # initial F1
    init_f1 = 1.0 - rabbit_fit
    f1_curve.append(init_f1)

    for t in range(max_iter):
        E1 = 2 * (1 - t / max_iter)
        for i in range(pop_size):
            E0 = 2 * np.random.rand() - 1
            E = E1 * E0
            if abs(E) >= 1:
                rand_hawk = X_pop[np.random.randint(pop_size)]
                X_pop[i] = rand_hawk - np.random.rand() * abs(rand_hawk - 2 * np.random.rand() * X_pop[i])
            else:
                X_pop[i] = rabbit_pos - E * abs(rabbit_pos - X_pop[i])

            X_pop[i] = np.clip(X_pop[i], lb, ub)
            f_new = objf(X_pop[i])
            if f_new < fitness[i]:
                fitness[i] = f_new
            if f_new < rabbit_fit:
                rabbit_fit = f_new
                rabbit_pos = X_pop[i].copy()

        # record F1 = 1 - fitness
        f1_curve.append(1.0 - rabbit_fit)

        if (t + 1) % 10 == 0:
            print(f"Gen {t+1}/{max_iter} — best loss {rabbit_fit:.4f}, best F1 {1-rabbit_fit:.4f}")

    return rabbit_pos, rabbit_fit, f1_curve

# 4. Objective: minimize (1 – f1_macro)
def objective(params):
    n_estimators, max_depth, lr, subsample, colsample, gamma = params
    model = XGBClassifier(
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        learning_rate=lr,
        subsample=subsample,
        colsample_bytree=colsample,
        gamma=gamma,
        random_state=SEED,
        eval_metric='logloss' 
    )
    f1 = cross_val_score(model, X, y, cv=5, scoring='f1_macro').mean()
    return 1.0 - f1

# 5. Define new 6‑dim bounds and run
lb = np.array([150,  5,  0.01, 0.6, 0.6, 0.0])
ub = np.array([300, 12,  0.10, 1.0, 1.0, 0.5])
dim = 6

print("Running enhanced HHO optimization...")
best_params, best_loss, f1_curve = hho_optimize(objective, lb, ub, dim, POP_SIZE, MAX_ITER)

# unpack best
best_n, best_d, best_lr, best_ss, best_cs, best_gm = best_params
print("\nOptimized hyperparameters:")
print(f"  n_estimators    = {int(best_n)}")
print(f"  max_depth       = {int(best_d)}")
print(f"  learning_rate   = {best_lr:.4f}")
print(f"  subsample       = {best_ss:.2f}")
print(f"  colsample_bytree= {best_cs:.2f}")
print(f"  gamma           = {best_gm:.2f}")

# 6. Final evaluation
model_opt = XGBClassifier(
    n_estimators=int(best_n),
    max_depth=int(best_d),
    learning_rate=best_lr,
    subsample=best_ss,
    colsample_bytree=best_cs,
    gamma=best_gm,
    random_state=SEED,
    eval_metric='logloss'
)
scoring = ['accuracy','precision_macro','recall_macro','f1_macro']
start = time.time()
cv = cross_validate(model_opt, X, y, cv=5, scoring=scoring)
print("\n5‑Fold CV results:")
for m in scoring:
    mean, std = cv[f'test_{m}'].mean(), cv[f'test_{m}'].std()
    print(f"  {m:<16}: {mean:.4f} ± {std:.4f}")
print(f"Total CV time: {time.time()-start:.1f} sec")

# 7. Convergence plot (F1 vs iteration)
plt.figure()
plt.plot(range(len(f1_curve)), f1_curve, marker='o')
plt.xlabel('Iteration')
plt.ylabel('Macro‑F1 Score')
plt.title('HHO Convergence (F1 vs Iteration)')
plt.grid(True)
plt.tight_layout()
plt.show()

# 8. Feature‐importance bar chart
model_opt.fit(X, y)
importances = model_opt.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure()
plt.bar([feature_names[i] for i in indices], importances[indices])
plt.xticks(rotation=45, ha='right')
plt.xlabel('Feature')
plt.ylabel('Importance')
plt.title('XGBoost Feature Importances')
plt.tight_layout()
plt.show()
