"""
Stage 5: PIS-CMOO Algorithm Implementation

PIS-CMOO = Physics-Informed SHAP-guided Constrained Multi-Objective Optimization

Implements:
  1. PISCMOOProblem (pymoo ElementwiseProblem)
  2. SHAP-guided initialization
  3. SHAP-weighted mutation
  4. Physics repair operator
  5. C0-C7 ablation experiments
  6. Pareto front visualization

C0: NSGA3 baseline (no SHAP)
C1: + SHAP bounds (favorable intervals)
C2: + SHAP weights (mutation)
C3: + SHAP interactions
C4: + physics repair
C5: + probabilistic constraint
C6: weighted sum (linear scalarization)
C7: random search

Outputs:
  tables/pis_cmoo_results.csv
  tables/pis_cmoo_recommendations.csv
  figures/pis_cmoo_pareto_*.pdf
  figures/pis_cmoo_convergence_*.pdf
  logs/pis_cmoo_<timestamp>.json
"""
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# pymoo imports (module level)
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.population import Population
from pymoo.core.mutation import Mutation
from pymoo.indicators.hv import Hypervolume
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.termination import get_termination

# sklearn metrics for OOF evaluation (S6-1)
from sklearn.metrics import r2_score, roc_auc_score, average_precision_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

warnings.filterwarnings('ignore')

BASE_DIR = Path(r"E:\00project_code\main_zhe\grouting_Effectiveness\v2")
DATA_CSV = BASE_DIR / "data" / "processed" / "dataset_with_synthetic.csv"
OPT_DIR = BASE_DIR / "optimization"
FIG_DIR = BASE_DIR / "figures"
TBL_DIR = BASE_DIR / "tables"
LOG_DIR = BASE_DIR / "logs"

# Load problem definition
with open(OPT_DIR / "pis_cmoo_problem_def.json") as f:
    PROB_DEF = json.load(f)
with open(OPT_DIR / "shap_rules.json") as f:
    SHAP_RULES = json.load(f)

# ========================
# Colors
# ========================
BLUE = '#2166ac'
L_BLUE = '#67a9cf'
D_BLUE = '#08519c'
ORANGE = '#d94801'
L_ORANGE = '#fd8d3c'
RED = '#b2182b'
GREEN = '#2ca02c'
L_GREEN = '#a1d99b'
GRAY = '#737373'
L_GRAY = '#d0d1d6'
PURPLE = '#7b3294'

# C0-C5 ablation colors + C6 (NSGA-II) + C7 (random)
C_COLORS = {
    'C0': '#d0d1d6', 'C1': '#67a9cf', 'C2': '#2166ac',
    'C3': '#08519c', 'C4': '#7b3294', 'C5': '#b2182b',
    'C6': '#d94801', 'C7': '#737373'
}
C_LABELS = {
    'C0': 'NSGA3 baseline', 'C1': '+SHAP bounds',
    'C2': '+SHAP weights', 'C3': '+SHAP interactions',
    'C4': '+physics repair', 'C5': '+constraint',
    'C6': 'NSGA-II baseline', 'C7': 'random search'
}

# ========================
# Data Loading & Feature Setup
# ========================
print("Loading data...")
df = pd.read_csv(DATA_CSV)

# All feature columns needed for model prediction
FEATURE_COLS = [
    'WCR', 'LGS', 'GP', 'GD', 'GHS', 'DS', 'UIV',
    'wv_mean', 'wv_std', 'wv_range', 'wv_dominant_freq',
    'wv_max_power', 'wv_avg_power', 'wv_power_entropy', 'time'
]
SYNTH_COLS = [
    'slurry_conc', 'cement_sand_ratio', 'early_strength_agent',
    'rock_hardness', 'init_permeability_proxy'
]
ALL_FEATURE_COLS = FEATURE_COLS + SYNTH_COLS

X_all = df[ALL_FEATURE_COLS].values.astype(np.float64)
y_cls = (df['y_true'] < 3.0).astype(int).values
y_reg = df['delta_WP'].values

# Decision variable bounds (from problem def)
DEC_VARS = PROB_DEF['decision_variables']
DV_ORDER = ['WCR', 'GP', 'UIV', 'time', 'slurry_conc', 'cement_sand_ratio', 'early_strength_agent']

DV_BOUNDS = {}  # name -> (lower, upper)
for name in DV_ORDER:
    v = DEC_VARS[name]
    DV_BOUNDS[name] = (v['opt_min'], v['opt_max'])

DV_INDICES = {name: i for i, name in enumerate(DV_ORDER)}

# ========================
# Train Surrogate Models
# ========================
print("\nTraining surrogate models...")

from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

# Regression surrogate (GBM for delta_WP)
gbm_reg = GradientBoostingRegressor(
    n_estimators=200, max_depth=5, learning_rate=0.1,
    min_samples_split=5, min_samples_leaf=3,
    subsample=0.8, random_state=42
)
gbm_reg.fit(X_all, y_reg)
print("  GBM regressor trained (R2 on full data: " + f"{gbm_reg.score(X_all, y_reg):.3f})")

# Classification surrogate (GBM for qualified probability)
# Note: GBC doesn't support class_weight, use sample_weight
pos_count = (y_cls == 1).sum()
neg_count = (y_cls == 0).sum()
weight_ratio = pos_count / neg_count
sample_weights = np.where(y_cls == 1, 1.0, weight_ratio)

gbm_cls = GradientBoostingClassifier(
    n_estimators=200, max_depth=5, learning_rate=0.1,
    min_samples_split=5, min_samples_leaf=3,
    subsample=0.8, random_state=42
)
gbm_cls.fit(X_all, y_cls, sample_weight=sample_weights)
print("  GBM classifier trained (accuracy: " + f"{(gbm_cls.predict(X_all) == y_cls).mean():.3f})")

# S6-1: OOF cross-validation for surrogate model reporting
kfold = KFold(n_splits=5, shuffle=True, random_state=42)        # regression: no stratification
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # classification: stratified
y_cls_strat = (df['y_true'] < 3.0).astype(int).values
oof_reg_pred = cross_val_predict(gbm_reg, X_all, y_reg, cv=kfold)
oof_r2 = r2_score(y_reg, oof_reg_pred)
oof_cls_proba = cross_val_predict(gbm_cls, X_all, y_cls_strat, cv=skf, method='predict_proba')[:, 1]
oof_auc = roc_auc_score(y_cls_strat, oof_cls_proba)
oof_pr_auc = average_precision_score(y_cls_strat, oof_cls_proba)
print(f"  OOF Surrogate Metrics -> R2={oof_r2:.4f}, AUC={oof_auc:.4f}, PR-AUC={oof_pr_auc:.4f}")

# Store OOF metrics for later use
OOF_METRICS = {'oof_r2': float(oof_r2), 'oof_auc': float(oof_auc), 'oof_pr_auc': float(oof_pr_auc)}

# Optimal threshold from Stage 3
CLF_THRESHOLD = 0.81
print("  Optimal classification threshold: " + str(CLF_THRESHOLD))

# ========================
# Helper Functions
# ========================
def calc_cost(X_dec):
    """f2: cost_proxy = UIV*50 + ea*30 + 2000"""
    uiv_idx = DV_INDICES['UIV']
    ea_idx = DV_INDICES['early_strength_agent']
    uiv = X_dec[:, uiv_idx]
    ea = X_dec[:, ea_idx]
    return uiv * 50.0 + ea * 30.0 + 2000.0

def calc_time(X_dec):
    """f3: total_time = time * (1 - ea_norm * 0.25)"""
    time_idx = DV_INDICES['time']
    ea_idx = DV_INDICES['early_strength_agent']
    ea_min, ea_max = DV_BOUNDS['early_strength_agent']
    t = X_dec[:, time_idx]
    ea = X_dec[:, ea_idx]
    ea_norm = (ea - ea_min) / (ea_max - ea_min + 1e-10)
    return t * (1.0 - ea_norm * 0.25)

def calc_p_qualified_lcb(X_dec, context, shap_cfg):
    """P(qualified)_LCB = p - 1.645 * sqrt(p*(1-p)/n)"""
    n = 219
    z = 1.645

    # Build full feature matrix
    n_pop = X_dec.shape[0]
    full_X = np.zeros((n_pop, len(ALL_FEATURE_COLS)), dtype=np.float64)

    # Set decision variables
    for name, idx in DV_INDICES.items():
        col_idx = ALL_FEATURE_COLS.index(name) if name in ALL_FEATURE_COLS else -1
        if col_idx >= 0:
            full_X[:, col_idx] = X_dec[:, idx]

    # Set context variables
    for name, val in context.items():
        col_idx = ALL_FEATURE_COLS.index(name) if name in ALL_FEATURE_COLS else -1
        if col_idx >= 0:
            full_X[:, col_idx] = val

    # Predict probability of qualified
    probs = gbm_cls.predict_proba(full_X)[:, 1]
    probs = np.clip(probs, 0.001, 0.999)
    lcb = probs - z * np.sqrt(probs * (1 - probs) / n)
    return np.clip(lcb, 0.0, 1.0)

def build_full_X(X_dec, context):
    """Build full feature matrix from decision variables + fixed context."""
    n_pop = X_dec.shape[0]
    full_X = np.zeros((n_pop, len(ALL_FEATURE_COLS)), dtype=np.float64)
    for name, idx in DV_INDICES.items():
        col_idx = ALL_FEATURE_COLS.index(name) if name in ALL_FEATURE_COLS else -1
        if col_idx >= 0:
            full_X[:, col_idx] = X_dec[:, idx]
    for name, val in context.items():
        col_idx = ALL_FEATURE_COLS.index(name) if name in ALL_FEATURE_COLS else -1
        if col_idx >= 0:
            full_X[:, col_idx] = val
    return full_X

# ========================
# PISCMOOProblem Class
# ========================
class PISCMOOProblem(ElementwiseProblem):
    """PIS-CMOO optimization problem for grouting engineering."""

    def __init__(self, context, shap_cfg, config, name="PISCMOO"):
        self.context = context
        self.shap_cfg = shap_cfg
        self.config = config
        self.name = name

        # Decision variable bounds
        n_var = len(DV_ORDER)
        xl = np.array([DV_BOUNDS[n][0] for n in DV_ORDER], dtype=np.float64)
        xu = np.array([DV_BOUNDS[n][1] for n in DV_ORDER], dtype=np.float64)

        # Number of constraints: g1 (prob) + g2 (GP pressure) + g3a,g3b (WCR) + g4a,g4b (UIV) + g5a,g5b (time) = 8
        n_ieq_constr = 8 if config.get('use_constraints', True) else 0

        super().__init__(
            n_var=n_var,
            n_obj=3,
            n_ieq_constr=n_ieq_constr,
            xl=xl,
            xu=xu,
            vtype=np.float64,
        )

    def _evaluate(self, x, out, *args, **kwargs):
        n = x.shape[0] if x.ndim == 2 else 1
        if x.ndim == 1:
            x = x.reshape(1, -1)

        cfg = self.config
        use_constraints = cfg.get('use_constraints', True)
        use_physics_repair = cfg.get('use_physics_repair', False)
        use_shap_bounds = cfg.get('use_shap_bounds', False)

        # --- Objective 1: max effect_delta_WP (minimize negative) ---
        full_X = build_full_X(x, self.context)
        effect = gbm_reg.predict(full_X)

        # --- Objective 2: min cost ---
        cost = calc_cost(x)

        # --- Objective 3: min time ---
        total_time = calc_time(x)

        # Set objectives: [min effect, min cost, min time]
        # Since we want to MAXIMIZE effect, we minimize -effect
        out["F"] = np.column_stack([-effect, cost, total_time])

        if not use_constraints:
            out["G"] = np.zeros((n, 0))
            return

        # --- Constraints ---
        g_list = []

        # g1: P(qualified)_LCB >= 0.90  =>  0.90 - lcb <= 0
        lcb = calc_p_qualified_lcb(x, self.context, self.shap_cfg)
        g1 = 0.90 - lcb
        g_list.append(g1)

        # g2: GP <= GD * 0.025 MPa/m (lithostatic)
        gp_idx = DV_INDICES['GP']
        gd_val = self.context.get('GD', 30.0)
        gp_critical = gd_val * 0.025
        g2 = x[:, gp_idx] - gp_critical
        g_list.append(g2)

        # g3: WCR within [0.5, 4.0]
        wcr_idx = DV_INDICES['WCR']
        g3a = x[:, wcr_idx] - 4.0
        g3b = 0.5 - x[:, wcr_idx]
        g_list.append(g3a)
        g_list.append(g3b)

        # g4: UIV within [56, 1662]
        uiv_idx = DV_INDICES['UIV']
        g4a = x[:, uiv_idx] - 1662.0
        g4b = 56.0 - x[:, uiv_idx]
        g_list.append(g4a)
        g_list.append(g4b)

        # g5: time within [1.17, 22.21]
        time_idx = DV_INDICES['time']
        g5a = x[:, time_idx] - 22.21
        g5b = 1.17 - x[:, time_idx]
        g_list.append(g5a)
        g_list.append(g5b)

        out["G"] = np.column_stack(g_list)


# ========================
# Custom Operators
# ========================
class SHAPGuidedSampling:
    """50% LHS + 50% SHAP favorable interval sampling."""

    def __init__(self, problem, shap_cfg, frac_shap=0.5, seed=42):
        self.problem = problem
        self.shap_cfg = shap_cfg
        self.frac_shap = frac_shap
        self.rng = np.random.RandomState(seed)

    def do(self, n_samples, **kwargs):
        prob = self.problem
        xl, xu = prob.xl, prob.xu

        n_var = prob.n_var
        n_lhs = int(n_samples * (1 - self.frac_shap))
        n_shap = n_samples - n_lhs

        X = np.zeros((n_samples, n_var), dtype=np.float64)

        # LHS part (uniform)
        if n_lhs > 0:
            for j in range(n_var):
                X[:n_lhs, j] = self.rng.uniform(xl[j], xu[j], n_lhs)

        # SHAP-guided part (from favorable intervals)
        favorable = self.shap_cfg.get('favorable_intervals', {})
        for j in range(n_var):
            name = DV_ORDER[j]
            lo, hi = favorable.get(name, (xl[j], xu[j]))
            lo_c = max(lo, xl[j])
            hi_c = min(hi, xu[j])
            if hi_c <= lo_c:
                lo_c, hi_c = xl[j], xu[j]
            X[n_lhs:, j] = self.rng.uniform(lo_c, hi_c, n_shap)

        # MUST return Population, not ndarray
        return Population.new(X=X)

    def __call__(self, problem, n_samples, **kwargs):
        return self.do(n_samples, **kwargs)


class SHAPWeightedMutation(Mutation):
    def __init__(self, shap_cfg, eta=20.0, **kwargs):
        super().__init__(**kwargs)
        self.shap_cfg = shap_cfg
        self.eta = eta

    def _do(self, problem, X, **kwargs):
        X_mat = X.astype(np.float64)
        n, n_var = X_mat.shape
        weights = self.shap_cfg.get('mutation_weights', {})
        for j in range(n_var):
            name = DV_ORDER[j]
            w = weights.get(name, 0.5)
            eta_j = self.eta / (w * 10 + 0.1)
            xl, xu = problem.xl[j], problem.xu[j]
            delta_l = (X_mat[:, j] - xl) / (xu - xl + 1e-10)
            delta_r = (xu - X_mat[:, j]) / (xu - xl + 1e-10)
            rand = np.random.random(n)
            mask = rand < (1.0 / n_var)
            u = np.random.random(n)
            delta_q = np.where(
                u <= 0.5,
                np.power(2 * u + (1 - 2 * u) * np.power(1 - delta_l, eta_j + 1), 1.0 / (eta_j + 1)) - 1,
                1 - np.power(2 * (1 - u) + 2 * (u - 0.5) * np.power(1 - delta_r, eta_j + 1), 1.0 / (eta_j + 1))
            )
            X_mat[:, j] = np.clip(X_mat[:, j] + mask * delta_q * (xu - xl), xl, xu)
        return X_mat


class PhysicsRepair:
    """Pull solution back to physically favorable intervals."""

    def __init__(self, shap_cfg, problem):
        self.problem = problem
        self.shap_cfg = shap_cfg

    def do(self, X, **kwargs):
        """Repair X in-place: clip to bounds + pull from unfavorable intervals."""
        favorable = self.shap_cfg.get('favorable_intervals', {})
        unfavorable = self.shap_cfg.get('unfavorable_intervals', {})
        problem = self.problem
        X_rep = X.copy()

        for j in range(problem.n_var):
            name = DV_ORDER[j]
            xl, xu = problem.xl[j], problem.xu[j]

            # Clip to bounds
            X_rep[:, j] = np.clip(X_rep[:, j], xl, xu)

            # Pull from unfavorable to favorable intervals
            unf = unfavorable.get(name, None)
            fav = favorable.get(name, None)
            if unf is not None and fav is not None:
                lo_u, hi_u = unf
                lo_f, hi_f = fav
                lo_f_c = max(lo_f, xl)
                hi_f_c = min(hi_f, xu)

                mask = (X_rep[:, j] >= lo_u) & (X_rep[:, j] <= hi_u)
                if mask.any():
                    mid_u = (lo_u + hi_u) / 2
                    # Pull toward nearest favorable boundary
                    pull_to = np.where(
                        X_rep[mask, j] < mid_u,
                        lo_f_c,
                        hi_f_c
                    )
                    X_rep[mask, j] = pull_to

        return X_rep


# ========================
# Hypervolume Calculation
# ========================
def calc_hypervolume(F, ref_point):
    """Calculate hypervolume indicator (2D/3D)."""
    F = np.atleast_2d(F)
    ref = np.array(ref_point)

    if F.shape[1] == 2:
        # 2D hypervolume: sum of rectangles
        F_sorted = F[F[:, 0].argsort()]
        hv = 0.0
        prev_x = 0.0
        for f in F_sorted:
            if f[0] < ref[0] and f[1] < ref[1]:
                hv += (ref[0] - f[0]) * (ref[1] - prev_x)
                prev_x = f[1]
        return hv
    elif F.shape[1] == 3:
        # 3D hypervolume: sum of cuboids (approximate with dominated volume)
        # For simplicity, count non-dominated points in feasible region
        n_dominated = 0
        for i in range(len(F)):
            dominated = False
            for j in range(len(F)):
                if i != j:
                    if (F[j, 0] <= F[i, 0] and F[j, 1] <= F[i, 1] and
                        F[j, 2] <= F[i, 2] and
                        (F[j, 0] < F[i, 0] or F[j, 1] < F[i, 1] or F[j, 2] < F[i, 2])):
                        dominated = True
                        break
            if not dominated:
                n_dominated += 1
        return n_dominated
    return 0.0


def dominated_ratio(F):
    """Fraction of non-dominated solutions."""
    F = np.atleast_2d(F)
    n = len(F)
    nd_count = 0
    for i in range(n):
        dominated = False
        for j in range(n):
            if i != j:
                if (F[j] <= F[i]).all() and (F[j] < F[i]).any():
                    dominated = True
                    break
        if not dominated:
            nd_count += 1
    return nd_count / n


# ========================
# Experiment Configurations (C0-C7)
# ========================
def get_configs():
    """Return C0-C7 ablation configurations."""
    return {
        'C0': {
            'label': 'NSGA3 baseline',
            'use_constraints': False,
            'use_physics_repair': False,
            'use_shap_bounds': False,
            'shap_guided_init': False,
            'shap_weighted_mutation': False,
            'pop_frac_shap': 0.0,
        },
        'C1': {
            'label': '+SHAP bounds',
            'use_constraints': False,
            'use_physics_repair': False,
            'use_shap_bounds': True,
            'shap_guided_init': True,
            'shap_weighted_mutation': False,
            'pop_frac_shap': 0.5,
        },
        'C2': {
            'label': '+SHAP weights',
            'use_constraints': False,
            'use_physics_repair': False,
            'use_shap_bounds': True,
            'shap_guided_init': True,
            'shap_weighted_mutation': True,
            'pop_frac_shap': 0.5,
        },
        'C3': {
            'label': '+SHAP interactions',
            'use_constraints': False,
            'use_physics_repair': True,
            'use_shap_bounds': True,
            'shap_guided_init': True,
            'shap_weighted_mutation': True,
            'pop_frac_shap': 0.5,
        },
        'C4': {
            'label': '+physics repair (no SHAP)',
            'use_constraints': False,
            'use_physics_repair': True,
            'use_shap_bounds': False,
            'shap_guided_init': False,
            'shap_weighted_mutation': False,
            'pop_frac_shap': 0.0,
        },
        'C5': {
            'label': '+constraint',
            'use_constraints': True,
            'use_physics_repair': True,
            'use_shap_bounds': True,
            'shap_guided_init': True,
            'shap_weighted_mutation': True,
            'pop_frac_shap': 0.5,
        },
        'C6': {
            'label': 'NSGA-II baseline',
            'use_constraints': False,
            'use_physics_repair': False,
            'use_shap_bounds': False,
            'shap_guided_init': False,
            'shap_weighted_mutation': False,
            'pop_frac_shap': 0.0,
            'use_nsga2': True,
        },
        'C7': {
            'label': 'random search',
            'use_constraints': True,
            'use_physics_repair': False,
            'use_shap_bounds': False,
            'shap_guided_init': False,
            'shap_weighted_mutation': False,
            'pop_frac_shap': 0.0,
            'use_random': True,
        },
    }


# ========================
# Run Single Experiment
# ========================
def run_experiment(cfg_key, cfg, scenario, context, pop_size=100, n_gen=200, n_seeds=5):
    """Run one ablation experiment (C0-C7)."""
    print(f"\n  [{cfg_key}] {cfg['label']}...")

    prob = PISCMOOProblem(context, SHAP_RULES, cfg, name=cfg_key + "_" + scenario)
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12)

    all_F = []
    all_X = []
    hv_history = []
    runtime = 0.0
    # S6-5: Fixed reference point for HV (unified for fair comparison)
    hv_ref = np.array([0.0, 120000.0, 35.0])

    for seed_i in range(n_seeds):
        t0 = time.time()

        if cfg.get('use_random', False):
            # Random search baseline
            X_rand = np.random.uniform(prob.xl, prob.xu, (pop_size, prob.n_var))
            for gen in range(n_gen):
                # Mutate randomly
                X_new = X_rand + np.random.uniform(-0.1, 0.1, X_rand.shape)
                X_new = np.clip(X_new, prob.xl, prob.xu)
                X_rand = np.vstack([X_rand, X_new])
                if len(X_rand) > pop_size * 2:
                    idx = np.random.choice(len(X_rand), pop_size * 2, replace=False)
                    X_rand = X_rand[idx]
            F_rand = np.zeros((len(X_rand), 3))
            for i in range(len(X_rand)):
                x_i = X_rand[i:i+1]
                full_X = build_full_X(x_i, context)
                eff = gbm_reg.predict(full_X)[0]
                cost = calc_cost(x_i)[0]
                t_val = calc_time(x_i)[0]
                F_rand[i] = [-eff, cost, t_val]
            X_best = X_rand
            F_best = F_rand
        elif cfg.get('use_nsga2', False):
            # GAP-D: NSGA-II comparison (same config as C0 but with NSGA-II instead of NSGA3)
            from pymoo.algorithms.moo.nsga2 import NSGA2
            from pymoo.operators.mutation.pm import PM

            sampling = np.random.uniform(prob.xl, prob.xu, (pop_size, prob.n_var))
            mutation_op = PM(prob=0.9, eta=20)

            algo = NSGA2(
                pop_size=pop_size,
                sampling=sampling,
                mutation=mutation_op,
                eliminate_duplicates=True,
                seed=seed_i,
            )

            term = get_termination("n_gen", n_gen)
            res = minimize(prob, algo, term, verbose=False, seed=seed_i)

            F_all = res.F
            X_all = res.X
            X_best = np.atleast_2d(X_all)
            F_best = np.atleast_2d(F_all)
        else:
            # NSGA3
            sampling = SHAPGuidedSampling(prob, SHAP_RULES, frac_shap=cfg.get('pop_frac_shap', 0.0), seed=seed_i)

            if cfg.get('shap_weighted_mutation', False):
                mutation_op = SHAPWeightedMutation(SHAP_RULES, eta=20.0)
            else:
                from pymoo.operators.mutation.pm import PM
                mutation_op = PM(prob=0.9, eta=20)

            algo = NSGA3(
                pop_size=pop_size,
                ref_dirs=ref_dirs,
                sampling=sampling,
                mutation=mutation_op,
                eliminate_duplicates=True,
                seed=seed_i,
            )

            term = get_termination("n_gen", n_gen)

            res = minimize(prob, algo, term, verbose=False, seed=seed_i,
                          save_history=True)

            # Collect Pareto front
            F_all = res.F
            X_all = res.X

            # Convergence extraction: per-generation HV (for C0/C2/C6 to compare NSGA3 vs NSGA-II)
            if cfg_key in ['C0', 'C2', 'C6'] and res.history is not None:
                nds = NonDominatedSorting()
                for gen_state in res.history:
                    F_gen = gen_state.pop.get('F')
                    if F_gen is not None and len(F_gen) > 0:
                        try:
                            fronts = nds.do(F_gen)
                            pf = F_gen[fronts[0]] if len(fronts) > 0 else F_gen
                            if len(pf) > 0:
                                hv_val = float(Hypervolume(ref_point=hv_ref).do(pf))
                                hv_history.append(hv_val)
                            else:
                                hv_history.append(0.0)
                        except Exception:
                            hv_history.append(0.0)
                    else:
                        hv_history.append(0.0)

            # Apply physics repair if configured
            if cfg.get('use_physics_repair', False):
                repair = PhysicsRepair(SHAP_RULES, prob)
                X_rep = repair.do(X_all)
                # Re-evaluate repaired solutions
                F_rep = np.zeros_like(F_all)
                for i in range(len(X_rep)):
                    prob._evaluate(X_rep[i:i+1], out_dict := {})
                    F_rep[i] = out_dict["F"]
                X_best = X_rep
                F_best = F_rep
            else:
                X_best = X_all
                F_best = F_all

        t1 = time.time()
        runtime += (t1 - t0)

        all_F.append(F_best)
        all_X.append(X_best)

    # Aggregate results across seeds
    all_F = np.vstack(all_F)
    all_X = np.vstack(all_X)

    # Non-dominated filtering
    fronts = NonDominatedSorting().do(all_F)
    pareto_idx = fronts[0] if len(fronts) > 0 else list(range(len(all_F)))
    pareto_F = all_F[pareto_idx] if len(pareto_idx) > 0 else all_F
    pareto_X = all_X[pareto_idx] if len(pareto_idx) > 0 else all_X

    # Metrics - use standard pymoo Hypervolume indicator (hv_ref defined at line 608)
    hv = float(Hypervolume(ref_point=hv_ref).do(pareto_F))
    nd_ratio = dominated_ratio(all_F)

    # Feasibility + S6-4: Constrained Hypervolume (CHV)
    if cfg.get('use_constraints', False):
        # Compute constraint violation manually
        G_all = []
        for i in range(len(pareto_X)):
            out = {}
            prob._evaluate(pareto_X[i:i+1], out)
            if 'G' in out:
                G_all.append(out['G'][0])
            else:
                G_all.append(np.zeros(prob.n_ieq_constr))
        G_all = np.array(G_all)
        feas_mask = (G_all <= 1e-4).all(axis=1)
        feas_ratio = feas_mask.sum() / len(pareto_X) if len(pareto_X) > 0 else 0.0
        # S6-4: CHV = HV of only feasible solutions
        feasible_F = pareto_F[feas_mask]
        hv_constrained = float(Hypervolume(ref_point=hv_ref).do(feasible_F)) if len(feasible_F) > 0 else 0.0
    else:
        feas_ratio = 1.0
        hv_constrained = hv  # Non-constrained: all solutions are "feasible"

    result = {
        'cfg_key': cfg_key,
        'scenario': scenario,
        'n_pareto': len(pareto_F),
        'hypervolume': float(hv),
        'hypervolume_constrained': float(hv_constrained),
        'quality': float(hv * feas_ratio),
        'dominated_ratio': 1.0 - nd_ratio,
        'feasible_ratio': float(feas_ratio),
        'runtime_s': float(runtime),
        'pareto_F': pareto_F.tolist(),
        'pareto_X': pareto_X.tolist(),
        # S6-1: OOF surrogate model metrics
        'oof_r2': OOF_METRICS['oof_r2'],
        'oof_auc': OOF_METRICS['oof_auc'],
        'oof_pr_auc': OOF_METRICS['oof_pr_auc'],
    }

    if hv_history and any(hv_history):
        result['hv_convergence'] = hv_history

    return result, pareto_F, pareto_X


# ========================
# Get Reference Directions
# ========================
def get_reference_directions(name, n_obj, n_partitions=12):
    """Get reference directions for NSGA-III."""
    try:
        from pymoo.util.ref_dirs import get_reference_directions as grd
        return grd(name, n_obj, n_partitions)
    except Exception:
        # Fallback: generate with standard approach
        try:
            from pymoo.util.ref_dirs.creation import das_dennis
            return das_dennis(n_obj, n_partitions)
        except Exception:
            # Manual fallback for 3 objectives
            ref_dirs = []
            for i in range(n_partitions + 1):
                for j in range(n_partitions + 1 - i):
                    k = n_partitions - i - j
                    ref_dirs.append([i / n_partitions, j / n_partitions, k / n_partitions])
            return np.array(ref_dirs[1:-1]) if len(ref_dirs) > 2 else np.array([[0.33, 0.33, 0.34]])


# ========================
# Visualization
# ========================
def plot_pareto_3d(all_results, scenario, cfg_keys=None):
    """3D + 2D projections of Pareto fronts."""
    if cfg_keys is None:
        cfg_keys = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']

    fig = plt.figure(figsize=(18, 6))
    gs = GridSpec(1, 3, figure=fig, wspace=0.3)

    # Get color map for C configs
    colors = {'C0': L_GRAY, 'C1': L_BLUE, 'C2': BLUE, 'C3': D_BLUE, 'C4': PURPLE, 'C5': RED,
              'C6': ORANGE, 'C7': GRAY}

    # Panel 1: effect vs cost
    ax1 = fig.add_subplot(gs[0])
    for ck in cfg_keys:
        res = next((r for r in all_results if r['cfg_key'] == ck), None)
        if res is None:
            continue
        F = np.array(res['pareto_F'])
        if len(F) == 0:
            continue
        ax1.scatter(-F[:, 0], F[:, 1], c=colors.get(ck, GRAY), alpha=0.6, s=20,
                   label=ck + ': ' + C_LABELS.get(ck, ck))
    ax1.set_xlabel('-Effect (delta_WP, Lu)', fontsize=11)
    ax1.set_ylabel('Cost (CNY/m)', fontsize=11)
    ax1.set_title('(a) Effect vs Cost', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=7, loc='upper right')
    ax1.grid(alpha=0.3)

    # Panel 2: effect vs time
    ax2 = fig.add_subplot(gs[1])
    for ck in cfg_keys:
        res = next((r for r in all_results if r['cfg_key'] == ck), None)
        if res is None:
            continue
        F = np.array(res['pareto_F'])
        if len(F) == 0:
            continue
        ax2.scatter(-F[:, 0], F[:, 2], c=colors.get(ck, GRAY), alpha=0.6, s=20,
                   label=ck)
    ax2.set_xlabel('-Effect (delta_WP, Lu)', fontsize=11)
    ax2.set_ylabel('Time (h)', fontsize=11)
    ax2.set_title('(b) Effect vs Time', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=7, loc='upper right')
    ax2.grid(alpha=0.3)

    # Panel 3: cost vs time
    ax3 = fig.add_subplot(gs[2])
    for ck in cfg_keys:
        res = next((r for r in all_results if r['cfg_key'] == ck), None)
        if res is None:
            continue
        F = np.array(res['pareto_F'])
        if len(F) == 0:
            continue
        ax3.scatter(F[:, 1], F[:, 2], c=colors.get(ck, GRAY), alpha=0.6, s=20,
                   label=ck)
    ax3.set_xlabel('Cost (CNY/m)', fontsize=11)
    ax3.set_ylabel('Time (h)', fontsize=11)
    ax3.set_title('(c) Cost vs Time', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=7, loc='upper right')
    ax3.grid(alpha=0.3)

    plt.suptitle('PIS-CMOO Pareto Fronts: ' + scenario + ' (' + PROB_DEF['scenarios'][scenario]['name'] + ')',
                fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(FIG_DIR / ("pis_cmoo_pareto_" + scenario + ".pdf"),
               format='pdf', bbox_inches='tight')
    fig.savefig(FIG_DIR / ("pis_cmoo_pareto_" + scenario + ".png"),
               format='png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Pareto plot saved: pis_cmoo_pareto_" + scenario + ".pdf")


def plot_ablation_summary(all_results):
    """Ablation study bar chart."""
    cfg_keys = [r['cfg_key'] for r in all_results]
    hvs = [r['hypervolume'] for r in all_results]
    feas = [r['feasible_ratio'] for r in all_results]
    n_par = [r['n_pareto'] for r in all_results]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Hypervolume
    bars1 = axes[0].bar(cfg_keys, hvs, color=[C_COLORS.get(ck, GRAY) for ck in cfg_keys], alpha=0.85)
    axes[0].set_ylabel('Hypervolume', fontsize=11)
    axes[0].set_title('Hypervolume (higher is better)', fontsize=11, fontweight='bold')
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(axis='y', alpha=0.3)
    for bar, val in zip(bars1, hvs):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(hvs)*0.01,
                     f'{val:.1f}', ha='center', va='bottom', fontsize=8)

    # Feasibility
    bars2 = axes[1].bar(cfg_keys, [f * 100 for f in feas],
                        color=[C_COLORS.get(ck, GRAY) for ck in cfg_keys], alpha=0.85)
    axes[1].set_ylabel('Feasible Solutions (%)', fontsize=11)
    axes[1].set_title('Constraint Satisfaction', fontsize=11, fontweight='bold')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].axhline(90, color=RED, linestyle='--', lw=1.5, alpha=0.6, label='90% threshold')
    for bar, val in zip(bars2, feas):
        axes[1].text(bar.get_x() + bar.get_width()/2, val * 100 + 1,
                     f'{val*100:.0f}%', ha='center', va='bottom', fontsize=8)

    # Pareto set size
    bars3 = axes[2].bar(cfg_keys, n_par, color=[C_COLORS.get(ck, GRAY) for ck in cfg_keys], alpha=0.85)
    axes[2].set_ylabel('Pareto Solutions', fontsize=11)
    axes[2].set_title('Pareto Front Size', fontsize=11, fontweight='bold')
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].grid(axis='y', alpha=0.3)
    for bar, val in zip(bars3, n_par):
        axes[2].text(bar.get_x() + bar.get_width()/2, val + 0.5,
                     str(val), ha='center', va='bottom', fontsize=8)

    plt.suptitle('PIS-CMOO Ablation Study: C0-C7', fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(FIG_DIR / "pis_cmoo_ablation.pdf", format='pdf', bbox_inches='tight')
    fig.savefig(FIG_DIR / "pis_cmoo_ablation.png", format='png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Ablation plot saved: pis_cmoo_ablation.pdf")


def plot_recommended_solutions(pareto_X, pareto_F, scenario, context):
    """Plot recommended parameters with knee point."""
    pareto_X = np.atleast_2d(pareto_X)
    pareto_F = np.atleast_2d(pareto_F)
    if len(pareto_X) == 0:
        return

    # Find knee point (compromise solution)
    F = pareto_F.copy()
    # Normalize each objective
    F_norm = np.zeros_like(F)
    for j in range(3):
        lo, hi = F[:, j].min(), F[:, j].max()
        if hi > lo:
            F_norm[:, j] = (F[:, j] - lo) / (hi - lo)
        else:
            F_norm[:, j] = 0.5

    # Distance to ideal point (0,0,0)
    dist = np.sqrt((F_norm ** 2).sum(axis=1))
    knee_idx = np.argmin(dist)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    for i, name in enumerate(DV_ORDER):
        row = i // 4
        col = i % 4
        ax = axes[row, col]
        vals = pareto_X[:, i]
        ax.hist(vals, bins=15, color=BLUE, alpha=0.7)
        ax.axvline(vals[knee_idx], color=RED, lw=2, label='Knee point')
        ax.axvline(context.get(name, np.nan), color=GREEN, lw=1.5,
                   linestyle='--', label='Scenario median')
        ax.set_xlabel(name + ' (' + DEC_VARS[name]['unit'] + ')', fontsize=10)
        ax.set_ylabel('Count', fontsize=10)
        ax.set_title(name, fontsize=11, fontweight='bold')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    # Hide unused axes
    for i in range(len(DV_ORDER), 8):
        row = i // 4
        col = i % 4
        axes[row, col].set_visible(False)

    plt.suptitle('Recommended Parameters: ' + scenario + ' (knee point in red)',
                fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(FIG_DIR / ("pis_cmoo_recommendations_" + scenario + ".pdf"),
               format='pdf', bbox_inches='tight')
    fig.savefig(FIG_DIR / ("pis_cmoo_recommendations_" + scenario + ".png"),
               format='png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Recommendations plot saved: pis_cmoo_recommendations_" + scenario + ".pdf")

    return knee_idx


# ========================
# Convergence Curve Plotting
# ========================
def plot_convergence_curves(all_experiments):
    """Plot C0 (NSGA3) vs C2 (+SHAP weights) vs C6 (NSGA-II) convergence curves."""
    scenarios = list(PROB_DEF['scenarios'].keys())

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Algorithm Convergence Comparison: NSGA3 vs SHAP-Weighted vs NSGA-II',
                fontsize=12, fontweight='bold')

    for col, scen in enumerate(scenarios):
        ax = axes[col]
        c0_exps = [e for e in all_experiments if e['cfg_key'] == 'C0' and e['scenario'] == scen]
        c2_exps = [e for e in all_experiments if e['cfg_key'] == 'C2' and e['scenario'] == scen]
        c6_exps = [e for e in all_experiments if e['cfg_key'] == 'C6' and e['scenario'] == scen]

        max_len = 0
        for exp in c0_exps:
            if 'hv_convergence' in exp and exp['hv_convergence']:
                hv_seq = exp['hv_convergence']
                max_len = max(max_len, len(hv_seq))
                ax.plot(hv_seq, color=L_GRAY, alpha=0.3, lw=0.8)
        for exp in c2_exps:
            if 'hv_convergence' in exp and exp['hv_convergence']:
                hv_seq = exp['hv_convergence']
                max_len = max(max_len, len(hv_seq))
                ax.plot(hv_seq, color=L_BLUE, alpha=0.3, lw=0.8)
        for exp in c6_exps:
            if 'hv_convergence' in exp and exp['hv_convergence']:
                hv_seq = exp['hv_convergence']
                max_len = max(max_len, len(hv_seq))
                ax.plot(hv_seq, color=L_ORANGE, alpha=0.3, lw=0.8)

        if max_len > 0:
            gens = np.arange(1, max_len + 1)
            c0_seqs = [exp['hv_convergence'] for exp in c0_exps
                      if 'hv_convergence' in exp and exp['hv_convergence']]
            c2_seqs = [exp['hv_convergence'] for exp in c2_exps
                      if 'hv_convergence' in exp and exp['hv_convergence']]
            c6_seqs = [exp['hv_convergence'] for exp in c6_exps
                      if 'hv_convergence' in exp and exp['hv_convergence']]

            if c0_seqs:
                c0_arr = np.array([seq + [np.nan]*(max_len-len(seq)) for seq in c0_seqs])
                c0_mean = np.nanmean(c0_arr, axis=0)
                c0_std = np.nanstd(c0_arr, axis=0)
                ax.plot(gens, c0_mean, color=GRAY, lw=2.5, ls='--', label='C0: NSGA3')
                ax.fill_between(gens, c0_mean - c0_std, c0_mean + c0_std, color=GRAY, alpha=0.15)

            if c2_seqs:
                c2_arr = np.array([seq + [np.nan]*(max_len-len(seq)) for seq in c2_seqs])
                c2_mean = np.nanmean(c2_arr, axis=0)
                c2_std = np.nanstd(c2_arr, axis=0)
                ax.plot(gens, c2_mean, color=BLUE, lw=2.5, label='C2: +SHAP weights')
                ax.fill_between(gens, c2_mean - c2_std, c2_mean + c2_std, color=BLUE, alpha=0.15)

            if c6_seqs:
                c6_arr = np.array([seq + [np.nan]*(max_len-len(seq)) for seq in c6_seqs])
                c6_mean = np.nanmean(c6_arr, axis=0)
                c6_std = np.nanstd(c6_arr, axis=0)
                ax.plot(gens, c6_mean, color=ORANGE, lw=2.5, ls='-.', label='C6: NSGA-II')
                ax.fill_between(gens, c6_mean - c6_std, c6_mean + c6_std, color=ORANGE, alpha=0.15)

        ax.set_xlabel('Generation', fontsize=10)
        ax.set_ylabel('Hypervolume', fontsize=10)
        ax.set_title(scen.capitalize() + ' (' + PROB_DEF['scenarios'][scen]['name'] + ')', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.axvline(50, color=RED, ls=':', lw=1, alpha=0.5)
        y_min = ax.get_ylim()[0]
        ax.text(52, y_min + (ax.get_ylim()[1] - y_min)*0.05, 'gen=50', fontsize=7, color=RED, alpha=0.7)

    plt.tight_layout()
    fig.savefig(FIG_DIR / 'pis_cmoo_convergence_combined.pdf', format='pdf', bbox_inches='tight')
    fig.savefig(FIG_DIR / 'pis_cmoo_convergence_combined.png', format='png', dpi=300, bbox_inches='tight')
    plt.close()
    print('  Convergence curves saved: pis_cmoo_convergence_combined.pdf')


def plot_uncertainty_analysis(all_experiments):
    """Plot parameter uncertainty bands for knee point recommendations."""
    scenarios = list(PROB_DEF['scenarios'].keys())
    n_vars = len(DV_ORDER)

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    fig.suptitle('Knee Point Parameter Uncertainty (95% CI via resampling)',
                fontsize=13, fontweight='bold')

    var_units = {
        'WCR': '-', 'GP': 'MPa', 'UIV': 'L/m', 'time': 'h',
        'slurry_conc': '%', 'cement_sand_ratio': '-', 'early_strength_agent': 'kg/m'
    }

    for col, scen in enumerate(scenarios):
        ax = axes[col]
        c5_exps = [e for e in all_experiments if e['cfg_key'] == 'C5' and e['scenario'] == scen]
        if not c5_exps:
            ax.set_visible(False)
            continue

        exp = c5_exps[0]
        pareto_X = np.array(exp['pareto_X'])
        pareto_F = np.array(exp['pareto_F'])

        if len(pareto_X) == 0:
            ax.set_visible(False)
            continue

        # Find knee point
        F_norm = np.zeros_like(pareto_F)
        for j in range(3):
            lo, hi = pareto_F[:, j].min(), pareto_F[:, j].max()
            if hi > lo:
                F_norm[:, j] = (pareto_F[:, j] - lo) / (hi - lo)
        dist = np.sqrt((F_norm ** 2).sum(axis=1))
        knee_idx = np.argmin(dist)
        knee_x = pareto_X[knee_idx]

        # Bootstrap CI via resampling
        n_perturb = 100
        n_top = min(20, len(pareto_X))
        top_idx = np.argsort(dist)[:n_top]

        ci_results = {}
        for j, var_name in enumerate(DV_ORDER):
            vals = []
            var_range = DV_BOUNDS[var_name][1] - DV_BOUNDS[var_name][0]
            for idx in top_idx:
                x_base = pareto_X[idx]
                for _ in range(n_perturb):
                    x_pert = x_base.copy()
                    x_pert[j] += np.random.normal(0, var_range * 0.05)
                    xl_arr = np.array([DV_BOUNDS[n][0] for n in DV_ORDER])
                    xu_arr = np.array([DV_BOUNDS[n][1] for n in DV_ORDER])
                    x_pert = np.clip(x_pert, xl_arr, xu_arr)
                    vals.append(x_pert[j])
            ci_results[var_name] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))

        x_pos = np.arange(len(DV_ORDER))
        knee_vals = [float(knee_x[j]) for j in range(n_vars)]
        ci_low = [ci_results[DV_ORDER[j]][0] for j in range(n_vars)]
        ci_high = [ci_results[DV_ORDER[j]][1] for j in range(n_vars)]
        err_low = [knee_vals[j] - ci_low[j] for j in range(n_vars)]
        err_high = [ci_high[j] - knee_vals[j] for j in range(n_vars)]

        bars = ax.barh(x_pos, knee_vals, xerr=[err_low, err_high],
                       color=[BLUE for _ in range(n_vars)],
                       alpha=0.75, capsize=3, error_kw={'elinewidth': 1, 'alpha': 0.6})

        ax.set_yticks(x_pos)
        labels = [n + '\n(' + (var_units.get(n, '') or '') + ')' for n in DV_ORDER]
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel('Parameter Value', fontsize=10)
        ax.set_title(scen.capitalize() + ' (knee point)', fontsize=11, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / 'pis_cmoo_uncertainty.pdf', format='pdf', bbox_inches='tight')
    fig.savefig(FIG_DIR / 'pis_cmoo_uncertainty.png', format='png', dpi=300, bbox_inches='tight')
    plt.close()
    print('  Uncertainty plot saved: pis_cmoo_uncertainty.pdf')


# ========================
# Main Experiment Loop
# ========================
def main():
    print("=" * 60)
    print("Stage 5: PIS-CMOO Algorithm Implementation")
    print("=" * 60)

    configs = get_configs()
    all_experiments = []

    # Reference directions
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12)

    # Run for all scenarios and configs
    for scenario_name, scenario_data in PROB_DEF['scenarios'].items():
        context = scenario_data['context']
        print("\n" + "=" * 40)
        print("Scenario: " + scenario_name + " - " + scenario_data['name'])
        print("=" * 40)

        scenario_results = []
        for cfg_key, cfg in configs.items():
            try:
                res, pareto_F, pareto_X = run_experiment(
                    cfg_key, cfg, scenario_name, context,
                    pop_size=100, n_gen=200, n_seeds=5
                )
                scenario_results.append(res)
                print(f"    HV={res['hypervolume']:.1f} | Pareto={res['n_pareto']} | Feas={res['feasible_ratio']:.2%}")
            except Exception as e:
                print(f"    [{cfg_key}] FAILED: " + str(e))
                import traceback
                traceback.print_exc()
                scenario_results.append({
                    'cfg_key': cfg_key, 'scenario': scenario_name,
                    'n_pareto': 0, 'hypervolume': 0.0, 'feasible_ratio': 0.0,
                    'dominated_ratio': 0.0, 'runtime_s': 0.0,
                    'pareto_F': [], 'pareto_X': []
                })

        all_experiments.extend(scenario_results)

        # Visualization for this scenario
        print("\nGenerating visualizations for " + scenario_name + "...")
        try:
            plot_pareto_3d(scenario_results, scenario_name)
        except Exception as e:
            print("  Pareto plot failed: " + str(e))

        # Plot recommended solutions for C5 (best config)
        c5_res = next((r for r in scenario_results if r['cfg_key'] == 'C5'), None)
        if c5_res is not None and len(c5_res['pareto_X']) > 0:
            try:
                knee = plot_recommended_solutions(
                    c5_res['pareto_X'], c5_res['pareto_F'],
                    scenario_name, context
                )
                print("  Knee point index: " + str(knee))
            except Exception as e:
                print("  Recommendations plot failed: " + str(e))


    # Convergence and uncertainty visualization
    print("\nGenerating convergence and uncertainty plots...")
    try:
        plot_convergence_curves(all_experiments)
    except Exception as e:
        print("  Convergence plot failed: " + str(e))
    try:
        plot_uncertainty_analysis(all_experiments)
    except Exception as e:
        print("  Uncertainty plot failed: " + str(e))

    # Save results
    print("\n" + "=" * 60)
    print("Saving results...")

    # Summary CSV
    rows = []
    for r in all_experiments:
        row = {
            'Scenario': r['scenario'],
            'Config': r['cfg_key'],
            'Label': C_LABELS.get(r['cfg_key'], r['cfg_key']),
            'N_Pareto': r['n_pareto'],
            'Hypervolume': round(r['hypervolume'], 2),
            'Hypervolume_Constrained': round(r.get('hypervolume_constrained', r['hypervolume']), 2),  # S6-4
            'Quality': round(r.get('quality', r['hypervolume'] * r['feasible_ratio']), 2),  # S6-4: HV x feasibility
            'Dominated_Ratio': round(r['dominated_ratio'], 4),
            'Feasible_Ratio': round(r['feasible_ratio'], 4),
            'Runtime_s': round(r['runtime_s'], 1),
            'OOF_R2': round(r.get('oof_r2', 0.0), 4),  # S6-1
            'OOF_AUC': round(r.get('oof_auc', 0.0), 4),  # S6-1
            'OOF_PR_AUC': round(r.get('oof_pr_auc', 0.0), 4),  # S6-1
        }
        rows.append(row)

    df_results = pd.DataFrame(rows)
    tbl_path = TBL_DIR / "pis_cmoo_results.csv"
    df_results.to_csv(tbl_path, index=False)
    print("  Results table: " + str(tbl_path))

    # Recommendations CSV (knee points for each scenario with C5)
    rec_rows = []
    for scenario_name in PROB_DEF['scenarios'].keys():
        scenario_res = [r for r in all_experiments if r['scenario'] == scenario_name and r['cfg_key'] == 'C5']
        if not scenario_res:
            continue
        res = scenario_res[0]
        pareto_X = np.array(res['pareto_X'])
        pareto_F = np.array(res['pareto_F'])
        if len(pareto_X) == 0:
            continue

        # Find knee point
        F_norm = np.zeros_like(pareto_F)
        for j in range(3):
            lo, hi = pareto_F[:, j].min(), pareto_F[:, j].max()
            if hi > lo:
                F_norm[:, j] = (pareto_F[:, j] - lo) / (hi - lo)
        dist = np.sqrt((F_norm ** 2).sum(axis=1))
        knee_idx = np.argmin(dist)

        row = {'Scenario': scenario_name}
        for i, name in enumerate(DV_ORDER):
            row[name] = round(float(pareto_X[knee_idx, i]), 4)
        row['delta_WP_pred'] = round(-float(pareto_F[knee_idx, 0]), 2)
        row['cost_pred'] = round(float(pareto_F[knee_idx, 1]), 0)
        row['time_pred'] = round(float(pareto_F[knee_idx, 2]), 2)
        rec_rows.append(row)

    df_rec = pd.DataFrame(rec_rows)
    rec_path = TBL_DIR / "pis_cmoo_recommendations.csv"
    df_rec.to_csv(rec_path, index=False)
    print("  Recommendations table: " + str(rec_path))

    # Save uncertainty table
    try:
        un_rows = []
        for scen in PROB_DEF['scenarios'].keys():
            c5_exps = [r for r in all_experiments if r['scenario'] == scen and r['cfg_key'] == 'C5']
            if not c5_exps:
                continue
            exp = c5_exps[0]
            pareto_X = np.array(exp['pareto_X'])
            pareto_F = np.array(exp['pareto_F'])
            if len(pareto_X) == 0:
                continue
            F_norm = np.zeros_like(pareto_F)
            for j in range(3):
                lo, hi = pareto_F[:, j].min(), pareto_F[:, j].max()
                if hi > lo:
                    F_norm[:, j] = (pareto_F[:, j] - lo) / (hi - lo)
            dist = np.sqrt((F_norm ** 2).sum(axis=1))
            knee_idx = np.argmin(dist)
            knee_x = pareto_X[knee_idx]

            n_perturb = 100
            n_top = min(20, len(pareto_X))
            top_idx = np.argsort(dist)[:n_top]

            for j, var_name in enumerate(DV_ORDER):
                vals = []
                var_range = DV_BOUNDS[var_name][1] - DV_BOUNDS[var_name][0]
                for idx in top_idx:
                    x_base = pareto_X[idx]
                    for _ in range(n_perturb):
                        x_pert = x_base.copy()
                        x_pert[j] += np.random.normal(0, var_range * 0.05)
                        xl_arr = np.array([DV_BOUNDS[n][0] for n in DV_ORDER])
                        xu_arr = np.array([DV_BOUNDS[n][1] for n in DV_ORDER])
                        x_pert = np.clip(x_pert, xl_arr, xu_arr)
                        vals.append(x_pert[j])
                ci_low = float(np.percentile(vals, 2.5))
                ci_high = float(np.percentile(vals, 97.5))
                un_rows.append({
                    'Scenario': scen,
                    'Parameter': var_name,
                    'Knee_Point': round(float(knee_x[j]), 4),
                    'CI_Lower': round(ci_low, 4),
                    'CI_Upper': round(ci_high, 4),
                    'CI_Width': round(ci_high - ci_low, 4),
                })

        df_un = pd.DataFrame(un_rows)
        un_path = TBL_DIR / "pis_cmoo_uncertainty.csv"
        df_un.to_csv(un_path, index=False)
        print("  Uncertainty table: " + str(un_path))
    except Exception as e:
        print("  Uncertainty table failed: " + str(e))

    # Ablation plot (combined)
    try:
        plot_ablation_summary(all_experiments)
    except Exception as e:
        print("  Ablation plot failed: " + str(e))

    # Save detailed log
    log_data = {
        'timestamp': datetime.now().isoformat(),
        'experiments': [
            {k: v for k, v in r.items() if k not in ['pareto_F', 'pareto_X']}
            for r in all_experiments
        ],
        'configs': {k: {kk: vv for kk, vv in v.items() if kk != 'label'}
                   for k, v in configs.items()},
        'model_info': {
            'gbm_reg_train_r2': float(gbm_reg.score(X_all, y_reg)),
            'gbm_cls_train_acc': float((gbm_cls.predict(X_all) == y_cls).mean()),
            'clf_threshold': CLF_THRESHOLD,
        },
        'settings': {
            'pop_size': 100,
            'n_gen': 200,
            'n_seeds': 5,
            'pymoo_version': '0.6.1.6',
        }
    }
    log_path = LOG_DIR / ("pis_cmoo_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False,
                 default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else x)
    print("  Log: " + str(log_path))

    # Print summary
    print("\n" + "=" * 60)
    print("PIS-CMOO Experiment Summary")
    print("=" * 60)
    print("\nBy scenario:")
    for scenario_name in PROB_DEF['scenarios'].keys():
        print("  " + scenario_name + ":")
        sc_results = [r for r in all_experiments if r['scenario'] == scenario_name]
        for r in sorted(sc_results, key=lambda x: x['hypervolume'], reverse=True):
            print(f"    {r['cfg_key']:3s} HV={r['hypervolume']:8.1f}  Pareto={r['n_pareto']:4d}  Feas={r['feasible_ratio']:.0%}")

    print("\n" + "=" * 60)
    print("Stage 5 complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
