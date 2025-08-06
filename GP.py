# xgb_gp_tuner_fixed_callable_safe.py
# Genetic Programming (DEAP, typed) to evolve XGBoost hyperparameters.
# Outputs mean ± std (F1, Accuracy, Precision, Recall), convergence plot, feature-importance plot.
# Python 3.13.1
# ---------------------------------------------------------------
# pip install deap xgboost scikit-learn pandas numpy matplotlib
# ---------------------------------------------------------------

import warnings
warnings.filterwarnings("ignore")

import math
import time
import random
from typing import Any, Dict, Tuple, List
import operator

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_validate, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score, accuracy_score

from xgboost import XGBClassifier, plot_importance

from deap import base, creator, gp, tools, algorithms

# -------------------------------
# Global Config
# -------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATA_PATH = "water_potability.csv"
TARGET_COL = "Potability"

# GP settings
POP_SIZE = 50
N_GEN = 15
CX_PROB = 0.9
MUT_PROB = 0.3
INIT_MIN_DEPTH = 2
INIT_MAX_DEPTH = 5
TREE_MAX_HEIGHT = 12  # bloat control

# CV during evolution (fitness)
CV_INNER_SPLITS = 3

# Final metrics CV (mean ± std)
CV_OUTER_SPLITS = 5
CV_OUTER_REPEATS = 3

# XGBoost static settings
XGB_BASE = dict(
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=-1,
    random_state=SEED
)

# -------------------------------
# Helper: class imbalance weight
# -------------------------------
def compute_scale_pos_weight(y: np.ndarray) -> float:
    pos = float(np.sum(y == 1))
    neg = float(np.sum(y == 0))
    return neg / max(pos, 1.0)

# -------------------------------
# GP typed primitives
# -------------------------------
class ParamsDict(dict):
    """Typed wrapper for a params dict."""

# Safe ops for floats
def f_add(a: float, b: float) -> float: return a + b
def f_sub(a: float, b: float) -> float: return a - b
def f_mul(a: float, b: float) -> float: return a * b
def f_pdiv(a: float, b: float) -> float: return a / b if abs(b) > 1e-12 else a
def f_sin(a: float) -> float: return math.sin(a)
def f_cos(a: float) -> float: return math.cos(a)
def f_tanh(a: float) -> float: return math.tanh(a)
def f_abs(a: float) -> float: return abs(a)
def f_neg(a: float) -> float: return -a

# Map an unconstrained real x to [low, high] via logistic
def srange(x: float, low: float, high: float) -> float:
    return low + (high - low) / (1.0 + math.exp(-x))

# Per-parameter mappers
def map_n_estimators(x: float) -> int:
    return int(round(srange(x, 50.0, 400.0)))

def map_max_depth(x: float) -> int:
    return int(round(srange(x, 2.0, 10.0)))

def map_learning_rate(x: float) -> float:
    return float(srange(x, 0.01, 0.30))

def map_subsample(x: float) -> float:
    return float(srange(x, 0.50, 1.00))

def map_colsample_bytree(x: float) -> float:
    return float(srange(x, 0.50, 1.00))

def map_min_child_weight(x: float) -> float:
    return float(srange(x, 1.0, 10.0))

def map_gamma(x: float) -> float:
    return float(srange(x, 0.0, 5.0))

def map_reg_alpha(x: float) -> float:
    return float(srange(x, 0.0, 5.0))

def map_reg_lambda(x: float) -> float:
    return float(srange(x, 0.1, 100.0))

# Clamp helpers for robustness if raw ints reach make_params
def clamp_int(v: int, lo: int, hi: int) -> int:
    return int(max(lo, min(hi, v)))

def clamp_float(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))

# Construct a typed ParamsDict (with clamping to legal ranges)
def make_params(n_est: int, m_depth: int, lr: float, subs: float, col: float,
                mcw: float, gam: float, alpha: float, lam: float) -> ParamsDict:
    return ParamsDict(dict(
        n_estimators=clamp_int(n_est, 50, 400),
        max_depth=clamp_int(m_depth, 2, 10),
        learning_rate=clamp_float(lr, 0.01, 0.30),
        subsample=clamp_float(subs, 0.50, 1.00),
        colsample_bytree=clamp_float(col, 0.50, 1.00),
        min_child_weight=clamp_float(mcw, 1.0, 10.0),
        gamma=clamp_float(gam, 0.0, 5.0),
        reg_alpha=clamp_float(alpha, 0.0, 5.0),
        reg_lambda=clamp_float(lam, 0.1, 100.0),
    ))

# -------------------------------
# Build typed Primitive Set
# -------------------------------
pset = gp.PrimitiveSetTyped("MAIN", [], ParamsDict)

# Float primitives
pset.addPrimitive(f_add, [float, float], float)
pset.addPrimitive(f_sub, [float, float], float)
pset.addPrimitive(f_mul, [float, float], float)
pset.addPrimitive(f_pdiv,[float, float], float)
pset.addPrimitive(f_sin, [float], float)
pset.addPrimitive(f_cos, [float], float)
pset.addPrimitive(f_tanh,[float], float)
pset.addPrimitive(f_abs, [float], float)
pset.addPrimitive(f_neg, [float], float)

# Ephemeral constants (float)
pset.addEphemeralConstant("randn", lambda: random.gauss(0.0, 1.0), float)
pset.addEphemeralConstant("randu", lambda: random.uniform(-3.0, 3.0), float)
pset.addEphemeralConstant("const1", lambda: 1.0, float)
pset.addEphemeralConstant("const0", lambda: 0.0, float)

# INT terminals (required for typed generation/mutation)
pset.addEphemeralConstant("randint_small", lambda: random.randint(-10, 10), int)
pset.addEphemeralConstant("randint_med",   lambda: random.randint(1, 100), int)
pset.addEphemeralConstant("randint_wide",  lambda: random.randint(1, 400), int)

# Mappers (float -> typed parameter)
pset.addPrimitive(map_n_estimators,    [float], int)
pset.addPrimitive(map_max_depth,       [float], int)
pset.addPrimitive(map_learning_rate,   [float], float)
pset.addPrimitive(map_subsample,       [float], float)
pset.addPrimitive(map_colsample_bytree,[float], float)
pset.addPrimitive(map_min_child_weight,[float], float)
pset.addPrimitive(map_gamma,           [float], float)
pset.addPrimitive(map_reg_alpha,       [float], float)
pset.addPrimitive(map_reg_lambda,      [float], float)

# Bundle into ParamsDict
pset.addPrimitive(make_params, [int, int, float, float, float, float, float, float, float], ParamsDict)

# Optional: safe default ParamsDict terminal (can compile to a constant)
DEFAULT_PARAMS = make_params(150, 6, 0.1, 0.8, 0.8, 1.0, 0.0, 0.0, 10.0)
pset.addTerminal(DEFAULT_PARAMS, ParamsDict)

# -------------------------------
# DEAP setup
# -------------------------------
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=INIT_MIN_DEPTH, max_=INIT_MAX_DEPTH)
toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("compile", gp.compile, pset=pset)

GLOBAL_DATA = {"X": None, "y": None, "spw": 1.0}

def build_estimator(params: Dict[str, Any], spw: float) -> Pipeline:
    xgb = XGBClassifier(
        **XGB_BASE,
        **params,
        scale_pos_weight=float(spw)
    )
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", xgb)
    ])

def eval_individual(individual) -> Tuple[float]:
    """Return mean F1 over CV folds; invalid trees get very low fitness.
       NOTE: handles compiled result being a callable OR a constant ParamsDict."""
    try:
        compiled = toolbox.compile(expr=individual)
        params_dict = compiled() if callable(compiled) else compiled
        required = {"n_estimators","max_depth","learning_rate","subsample",
                    "colsample_bytree","min_child_weight","gamma","reg_alpha","reg_lambda"}
        if not isinstance(params_dict, ParamsDict) or not required.issubset(params_dict.keys()):
            return (-1e9,)
        est = build_estimator(params_dict, GLOBAL_DATA["spw"])
        cv = StratifiedKFold(n_splits=CV_INNER_SPLITS, shuffle=True, random_state=SEED)
        scorer = make_scorer(f1_score, average="binary", zero_division=0)
        scores = cross_val_score(est, GLOBAL_DATA["X"], GLOBAL_DATA["y"], scoring=scorer, cv=cv, n_jobs=1)
        return (float(np.mean(scores)),)
    except Exception:
        return (-1e9,)

toolbox.register("evaluate", eval_individual)
toolbox.register("select", tools.selTournament, tournsize=3)
toolbox.register("mate", gp.cxOnePoint)
toolbox.register("expr_mut", gp.genFull, min_=1, max_=2)
toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)

# Bloat control
toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=TREE_MAX_HEIGHT))
toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=TREE_MAX_HEIGHT))

# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    # Load data
    df = pd.read_csv(DATA_PATH)
    assert TARGET_COL in df.columns, f"Target column '{TARGET_COL}' not found."
    feature_cols = [c for c in df.columns if c != TARGET_COL]
    X = df[feature_cols].values
    y = df[TARGET_COL].values.astype(int)

    spw = compute_scale_pos_weight(y)
    GLOBAL_DATA["X"], GLOBAL_DATA["y"], GLOBAL_DATA["spw"] = X, y, spw
    print(f"scale_pos_weight = {spw:.3f} (neg/pos)")

    # Run GP
    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)

    start = time.time()
    pop, logbook = algorithms.eaSimple(pop, toolbox,
                                       cxpb=CX_PROB, mutpb=MUT_PROB,
                                       ngen=N_GEN, stats=stats,
                                       halloffame=hof, verbose=True)
    total_time = time.time() - start

    # Best hyperparameters (handle callable OR constant)
    best_ind = hof[0]
    best_compiled = toolbox.compile(expr=best_ind)
    best_params: Dict[str, Any] = best_compiled() if callable(best_compiled) else best_compiled

    print("\n=== Best hyperparameters (from GP) ===")
    for k, v in best_params.items():
        print(f"{k}: {v}")
    print(f"Search time: {total_time:.1f} s")

    # Final evaluation with Repeated Stratified CV
    final_estimator = build_estimator(best_params, spw)
    scoring = {
        "f1": make_scorer(f1_score, average="binary", zero_division=0),
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "accuracy": make_scorer(accuracy_score),
    }
    rskf = RepeatedStratifiedKFold(n_splits=CV_OUTER_SPLITS,
                                   n_repeats=CV_OUTER_REPEATS,
                                   random_state=SEED)
    cv_results = cross_validate(final_estimator, X, y,
                                scoring=scoring, cv=rskf,
                                n_jobs=1, return_train_score=False)

    def mean_std(key: str) -> Tuple[float, float]:
        vals = cv_results[f"test_{key}"]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    f1_mean, f1_sd = mean_std("f1")
    acc_mean, acc_sd = mean_std("accuracy")
    prec_mean, prec_sd = mean_std("precision")
    rec_mean, rec_sd = mean_std("recall")

    print("\n=== Performance (mean ± std) — Repeated Stratified CV ===")
    print(f"F1:        {f1_mean:.4f} ± {f1_sd:.4f}")
    print(f"Accuracy:  {acc_mean:.4f} ± {acc_sd:.4f}")
    print(f"Precision: {prec_mean:.4f} ± {prec_sd:.4f}")
    print(f"Recall:    {rec_mean:.4f} ± {rec_sd:.4f}")

    # Convergence plot
    gens = logbook.select("gen")
    bests = logbook.select("max")
    plt.figure(figsize=(8, 4))
    plt.plot(gens, bests, marker="o")
    plt.title("GP Convergence (Best CV F1 by Generation)")
    plt.xlabel("Generation")
    plt.ylabel("Best CV F1")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Feature importance plot
    final_estimator.fit(X, y)
    xgb_model: XGBClassifier = final_estimator.named_steps["model"]

    plt.figure(figsize=(10, 5))
    plot_importance(xgb_model, importance_type="gain", show_values=False)
    plt.title("XGBoost Feature Importance (Gain)")
    plt.tight_layout()
    plt.show()

    # Optional: top features table
    try:
        booster = xgb_model.get_booster()
        gain_map = booster.get_score(importance_type="gain")
        all_names = [f"f{i}" for i in range(len(feature_cols))]
        data = [(feature_cols[int(n[1:])], gain_map.get(n, 0.0)) for n in all_names]
        imp_df = pd.DataFrame(data, columns=["Feature", "Gain"]).sort_values("Gain", ascending=False)
        print("\nTop feature importances (gain):")
        print(imp_df.head(15).to_string(index=False))
    except Exception as e:
        print(f"[Info] Skipping tabular importance printout: {e}")
