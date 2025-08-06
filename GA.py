import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from xgboost import XGBClassifier, plot_importance
from deap import base, creator, tools, algorithms
import random

# 1. Load and preprocess data
df = pd.read_csv('water_potability.csv')
df.fillna(df.median(), inplace=True)

X = df.drop('Potability', axis=1).values
y = df['Potability'].values

scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. Genetic Algorithm setup
param_bounds = {
    'learning_rate': (0.01, 0.3),
    'max_depth': (3, 10),
    'n_estimators': (50, 300),
    'subsample': (0.5, 1.0),
    'colsample_bytree': (0.5, 1.0),
    'reg_alpha': (0, 1),
    'reg_lambda': (0, 1)
}

creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
# Register gene generators
toolbox.register("learning_rate", random.uniform, *param_bounds['learning_rate'])
toolbox.register("max_depth", random.randint, *param_bounds['max_depth'])
toolbox.register("n_estimators", random.randint, *param_bounds['n_estimators'])
toolbox.register("subsample", random.uniform, *param_bounds['subsample'])
toolbox.register("colsample_bytree", random.uniform, *param_bounds['colsample_bytree'])
toolbox.register("reg_alpha", random.uniform, *param_bounds['reg_alpha'])
toolbox.register("reg_lambda", random.uniform, *param_bounds['reg_lambda'])

toolbox.register("individual", tools.initCycle, creator.Individual,
                 (toolbox.learning_rate, toolbox.max_depth, toolbox.n_estimators,
                  toolbox.subsample, toolbox.colsample_bytree,
                  toolbox.reg_alpha, toolbox.reg_lambda), n=1)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# Helper to clamp individuals within bounds
def clamp_individual(individual):
    keys = list(param_bounds.keys())
    for i, key in enumerate(keys):
        low, high = param_bounds[key]
        if key in ['max_depth', 'n_estimators']:
            individual[i] = int(np.clip(individual[i], low, high))
        else:
            individual[i] = float(np.clip(individual[i], low, high))
    return individual

# Track F1 progression
f1_progress = []

def eval_f1(individual):
    # Repair to bounds
    ind = clamp_individual(individual.copy())
    lr, md, ne, ss, cs, ra, rl = ind

    clf = XGBClassifier(
        learning_rate=lr,
        max_depth=md,
        n_estimators=ne,
        subsample=ss,
        colsample_bytree=cs,
        reg_alpha=ra,
        reg_lambda=rl,
        eval_metric='logloss'
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_val)
        f1 = f1_score(y_val, preds)
        scores.append(f1)
        f1_progress.append(f1)
    return (np.mean(scores),)

# Register operators
toolbox.register("evaluate", eval_f1)
toolbox.register("mate", tools.cxBlend, alpha=0.5)
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.1, indpb=0.2)
toolbox.register("select", tools.selTournament, tournsize=3)

# 3. Run GA
population = toolbox.population(n=30)
NGEN = 50
hof = tools.HallOfFame(1)
algorithms.eaSimple(population, toolbox, cxpb=0.8, mutpb=0.2, ngen=NGEN,
                    halloffame=hof, verbose=True)

best_solution = clamp_individual(hof[0].copy())
cv_best_f1 = eval_f1(best_solution)[0]

# 4. Final evaluation
final_model = XGBClassifier(
    learning_rate=best_solution[0],
    max_depth=best_solution[1],
    n_estimators=best_solution[2],
    subsample=best_solution[3],
    colsample_bytree=best_solution[4],
    reg_alpha=best_solution[5],
    reg_lambda=best_solution[6],
    eval_metric='logloss'
)
final_model.fit(X_train, y_train)
y_pred = final_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1_test = f1_score(y_test, y_pred)

# 5. Print best hyperparameters and metrics
results = pd.DataFrame([{
    'learning_rate': best_solution[0],
    'max_depth': best_solution[1],
    'n_estimators': best_solution[2],
    'subsample': best_solution[3],
    'colsample_bytree': best_solution[4],
    'reg_alpha': best_solution[5],
    'reg_lambda': best_solution[6],
    'CV_F1': cv_best_f1,
    'Test_F1': f1_test,
    'Test_Accuracy': accuracy,
    'Test_Precision': precision,
    'Test_Recall': recall
}])
print("\n=== GA-XGBoost Best Hyperparameters & Test Metrics ===")
print(results.to_string(index=False))

# 6. Convergence plot
plt.figure(figsize=(8, 4))
plt.plot(f1_progress, marker='.', linestyle='-', linewidth=0.5)
plt.title("GA Convergence Curve (CV F1 per Evaluation)")
plt.xlabel("Evaluation")
plt.ylabel("F1 Score")
plt.grid(True)
plt.tight_layout()
plt.show()

# 7. Feature importance plot
plt.figure(figsize=(10, 5))
plot_importance(final_model, importance_type='gain')
plt.title("Feature Importance (Gain)")
plt.tight_layout()
plt.show()
