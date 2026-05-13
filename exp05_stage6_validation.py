"""
Stage 6: Three-Layer Validation of PIS-CMOO Recommendations

Implements:
  Layer 1 - LOBO CV (Leave-One-Scenario-Out, 3-fold)
    - Regression surrogate (delta_WP): R2, PR-AUC
    - Classification surrogate (qualified): AUC, PR-AUC, MCC
    - Thresholds: R2 >= 0.60, AUC >= 0.70

  Layer 2 - Uncertainty Propagation
    - 100-perturbation Monte Carlo per recommendation
    - Sensitivity ranking of 7 decision variables
    - Reports coefficient of variation and parameter ranking

  Layer 3 - Physical Twin Validation
    - Check all 6 constraints (g1-g6) for each knee point
    - Verify SHAP favorable intervals (WCR in [0.6, 1.2])
    - Verify GP <= GD * 0.025 MPa/m
    - Verify UIV <= 100 L/m
    - Verify time <= 24 h
    - Check cubic law consistency (|pred - cubic_law| / pred <= 50%)

Outputs:
  logs/stage6_loobo_cv_results.json
  logs/stage6_uncertainty_propagation.json
  logs/stage6_physical_validation.json
  tables/stage6_validation_summary.csv
  figures/stage6_validation.pdf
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
from matplotlib.colors import LinearSegmentedColormap
from pymoo.indicators.hv import Hypervolume

from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    roc_auc_score, average_precision_score, matthews_corrcoef
)

warnings.filterwarnings('ignore')

# ========================
# Paths
# ========================
BASE_DIR = Path(r"E:\00project_code\main_zhe\grouting_Effectiveness\v2")
DATA_CSV = BASE_DIR / "data" / "processed" / "dataset_with_synthetic.csv"
OPT_DIR = BASE_DIR / "optimization"
LOG_DIR = BASE_DIR / "logs"
TBL_DIR = BASE_DIR / "tables"
FIG_DIR = BASE_DIR / "figures"

# Ensure output directories exist
LOG_DIR.mkdir(parents=True, exist_ok=True)
TBL_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ========================
# Load Problem Definitions
# ========================
with open(OPT_DIR / "pis_cmoo_problem_def.json") as f:
    PROB_DEF = json.load(f)
with open(OPT_DIR / "shap_rules.json") as f:
    SHAP_RULES = json.load(f)

# ========================
# Color Palette (consistent with exp04)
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
SCENARIO_COLORS = {
    'shallow': '#2166ac',
    'medium': '#d94801',
    'deep': '#2ca02c'
}

# ========================
# Feature Setup (identical to exp04)
# ========================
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

DV_ORDER = ['WCR', 'GP', 'UIV', 'time', 'slurry_conc', 'cement_sand_ratio', 'early_strength_agent']
DEC_VARS = PROB_DEF['decision_variables']
DV_BOUNDS = {name: (DEC_VARS[name]['opt_min'], DEC_VARS[name]['opt_max']) for name in DV_ORDER}
DV_INDICES = {name: i for i, name in enumerate(DV_ORDER)}

# Scenarios from problem definition
SCENARIOS = list(PROB_DEF['scenarios'].keys())  # ['shallow', 'medium', 'deep']

# ========================
# Data Loading
# ========================
print("=" * 70)
print("STAGE 6: THREE-LAYER VALIDATION")
print("=" * 70)

print("\n[1] Loading data...")
df = pd.read_csv(DATA_CSV)

# Check if scenario column exists; if not, we use leave-one-scenario-out
# based on GD thresholds from problem def
if 'Scenario' in df.columns:
    df['scenario'] = df['Scenario'].str.lower()
else:
    # Assign scenario based on GD thresholds from PROB_DEF
    # shallow: GD <= 28.9, medium: 28.9 < GD <= 32.6, deep: GD > 32.6
    gd_vals = df['GD'].values
    scenario_labels = []
    for gd in gd_vals:
        if gd <= 28.9:
            scenario_labels.append('shallow')
        elif gd <= 32.6:
            scenario_labels.append('medium')
        else:
            scenario_labels.append('deep')
    df = df.copy()
    df['scenario'] = scenario_labels

print(f"  Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
print(f"  Scenarios: {SCENARIOS}")

# Build feature matrices
X_all = df[ALL_FEATURE_COLS].values.astype(np.float64)
y_cls = (df['y_true'] < 3.0).astype(int).values
y_reg = df['delta_WP'].values

# Print class distribution
n_pos = int(y_cls.sum())
n_neg = int(len(y_cls) - n_pos)
print(f"  Classification targets: {n_pos} qualified, {n_neg} unqualified ({n_pos / len(y_cls):.1%} positive rate)")


# ============================================================================
# LAYER 1: LOBO CROSS-VALIDATION (Leave-One-Scenario-Out)
# ============================================================================
print("\n" + "=" * 70)
print("LAYER 1: LOBO CROSS-VALIDATION (Leave-One-Scenario-Out, 3-fold)")
print("=" * 70)

# ----- Scenario-aware LOBO CV -----
# For each scenario, hold out that scenario's data as test, train on the other two.
# This mirrors leave-one-borehole-out when borehole_id is unavailable.

lobo_results = {
    'regression': {'fold_metrics': [], 'aggregate': {}},
    'classification': {'fold_metrics': [], 'aggregate': {}}
}

# Use the same GBM hyperparameters as exp04
GBM_KWARGS = dict(
    n_estimators=200, max_depth=5, learning_rate=0.1,
    min_samples_split=5, min_samples_leaf=3,
    subsample=0.8, random_state=42
)

for fold_idx, test_scenario in enumerate(SCENARIOS):
    print(f"\n  --- Fold {fold_idx + 1}/3: Test scenario = '{test_scenario}' ---")

    # Split by scenario
    train_mask = df['scenario'] != test_scenario
    test_mask = df['scenario'] == test_scenario

    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]

    X_train = X_all[train_idx]
    X_test = X_all[test_idx]
    y_reg_train = y_reg[train_idx]
    y_reg_test = y_reg[test_idx]
    y_cls_train = y_cls[train_idx]
    y_cls_test = y_cls[test_idx]

    n_train = len(train_idx)
    n_test = len(test_idx)
    print(f"    Train: {n_train} samples, Test: {n_test} samples")

    # Train regression surrogate
    gbm_reg_fold = GradientBoostingRegressor(**GBM_KWARGS)
    gbm_reg_fold.fit(X_train, y_reg_train)
    y_reg_pred = gbm_reg_fold.predict(X_test)

    # Train classification surrogate (with class weighting)
    pos_count_f = int(y_cls_train.sum())
    neg_count_f = int(len(y_cls_train) - pos_count_f)
    weight_ratio_f = pos_count_f / neg_count_f if neg_count_f > 0 else 1.0
    sample_weights_train = np.where(y_cls_train == 1, 1.0, weight_ratio_f)

    gbm_cls_fold = GradientBoostingClassifier(**GBM_KWARGS)
    gbm_cls_fold.fit(X_train, y_cls_train, sample_weight=sample_weights_train)

    y_cls_proba = gbm_cls_fold.predict_proba(X_test)[:, 1]
    y_cls_pred = (y_cls_proba >= 0.81).astype(int)  # threshold from exp04

    # Regression metrics
    fold_r2 = r2_score(y_reg_test, y_reg_pred)
    fold_rmse = np.sqrt(mean_squared_error(y_reg_test, y_reg_pred))
    fold_mae = mean_absolute_error(y_reg_test, y_reg_pred)

    # Classification metrics
    fold_auc = roc_auc_score(y_cls_test, y_cls_proba)
    fold_pr_auc_cls = average_precision_score(y_cls_test, y_cls_proba)
    fold_mcc = matthews_corrcoef(y_cls_test, y_cls_pred)

    print(f"    Regression: R2={fold_r2:.4f}, RMSE={fold_rmse:.2f} Lu, MAE={fold_mae:.2f} Lu")
    print(f"    Classification: AUC={fold_auc:.4f}, PR-AUC={fold_pr_auc_cls:.4f}, MCC={fold_mcc:.4f}")

    # Store fold metrics
    lobo_results['regression']['fold_metrics'].append({
        'fold': fold_idx + 1, 'test_scenario': test_scenario,
        'n_train': int(n_train), 'n_test': int(n_test),
        'r2': float(fold_r2), 'rmse': float(fold_rmse), 'mae': float(fold_mae)
    })
    lobo_results['classification']['fold_metrics'].append({
        'fold': fold_idx + 1, 'test_scenario': test_scenario,
        'n_train': int(n_train), 'n_test': int(n_test),
        'auc': float(fold_auc), 'pr_auc_cls': float(fold_pr_auc_cls),
        'mcc': float(fold_mcc)
    })

# ----- Aggregate LOBO results -----
print("\n  --- Aggregate LOBO Results ---")

# Regression aggregate
reg_folds = lobo_results['regression']['fold_metrics']
r2_vals = [m['r2'] for m in reg_folds]
rmse_vals = [m['rmse'] for m in reg_folds]
mae_vals = [m['mae'] for m in reg_folds]
lobo_results['regression']['aggregate'] = {
    'r2_mean': float(np.mean(r2_vals)),
    'r2_std': float(np.std(r2_vals)),
    'r2_min': float(np.min(r2_vals)),
    'r2_max': float(np.max(r2_vals)),
    'rmse_mean': float(np.mean(rmse_vals)),
    'mae_mean': float(np.mean(mae_vals)),
    'r2_threshold': 0.60,
    'passes_r2_threshold': bool(np.mean(r2_vals) >= 0.60)
}

# Classification aggregate
cls_folds = lobo_results['classification']['fold_metrics']
auc_vals = [m['auc'] for m in cls_folds]
pr_cls_vals = [m['pr_auc_cls'] for m in cls_folds]
mcc_vals = [m['mcc'] for m in cls_folds]
lobo_results['classification']['aggregate'] = {
    'auc_mean': float(np.mean(auc_vals)),
    'auc_std': float(np.std(auc_vals)),
    'auc_min': float(np.min(auc_vals)),
    'auc_max': float(np.max(auc_vals)),
    'pr_auc_cls_mean': float(np.mean(pr_cls_vals)),
    'pr_auc_cls_std': float(np.std(pr_cls_vals)),
    'mcc_mean': float(np.mean(mcc_vals)),
    'mcc_std': float(np.std(mcc_vals)),
    'auc_threshold': 0.70,
    'passes_auc_threshold': bool(np.mean(auc_vals) >= 0.70)
}

print(f"  Regression:  R2 mean = {lobo_results['regression']['aggregate']['r2_mean']:.4f} "
      f"(std = {lobo_results['regression']['aggregate']['r2_std']:.4f})")
print(f"  Classification: AUC mean = {lobo_results['classification']['aggregate']['auc_mean']:.4f} "
      f"(std = {lobo_results['classification']['aggregate']['auc_std']:.4f})")
print(f"  Thresholds: R2 >= 0.60 -> {'PASS' if lobo_results['regression']['aggregate']['passes_r2_threshold'] else 'FAIL'}, "
      f"AUC >= 0.70 -> {'PASS' if lobo_results['classification']['aggregate']['passes_auc_threshold'] else 'FAIL'}")

# Save LOBO results
_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
lobo_output = LOG_DIR / f"stage6_loobo_cv_results.json"
with open(lobo_output, 'w') as f:
    json.dump(lobo_results, f, indent=2)
print(f"\n  LOBO results saved to: {lobo_output}")


# ============================================================================
# LAYER 2: UNCERTAINTY PROPAGATION
# ============================================================================
print("\n" + "=" * 70)
print("LAYER 2: UNCERTAINTY PROPAGATION (100-Perturbation Monte Carlo)")
print("=" * 70)

# Load knee point recommendations
recs_df = pd.read_csv(TBL_DIR / "pis_cmoo_recommendations.csv")
unc_df = pd.read_csv(TBL_DIR / "pis_cmoo_uncertainty.csv")

# Build recommendation per scenario
recommendations = {}
for _, row in recs_df.iterrows():
    sce = row['Scenario'].lower()
    recommendations[sce] = row

print(f"  Loaded {len(recommendations)} scenario recommendations")

# Uncertainty propagation: for each recommendation, perturb each decision variable
# according to its CI uncertainty and compute output variance
N_PERT = 100
rng_unc = np.random.RandomState(42)

uncertainty_results = {
    'n_perturbations': N_PERT,
    'scenarios': {}
}

# Sensitivity analysis: for each scenario, compute how much each variable's
# perturbation contributes to output variance
all_sensitivities = []

for sce_name, sce_rec in recommendations.items():
    print(f"\n  --- Scenario: {sce_name} ---")

    # Build base context for this scenario
    ctx = PROB_DEF['scenarios'][sce_name]['context'].copy()

    # Extract knee point decision variables
    base_x = np.array([sce_rec[name] for name in DV_ORDER], dtype=np.float64)

    # Get CI from uncertainty file for each parameter
    param_unc = {}
    sce_unc_df = unc_df[unc_df['Scenario'] == sce_name]
    for _, row in sce_unc_df.iterrows():
        param_unc[row['Parameter']] = {
            'lower': row['CI_Lower'],
            'upper': row['CI_Upper'],
            'width': row['CI_Width']
        }

    # Full feature matrix at base point
    full_X_base = np.zeros(len(ALL_FEATURE_COLS), dtype=np.float64)
    for name in DV_ORDER:
        col_idx = ALL_FEATURE_COLS.index(name)
        full_X_base[col_idx] = sce_rec[name]
    for name, val in ctx.items():
        if name in ALL_FEATURE_COLS:
            col_idx = ALL_FEATURE_COLS.index(name)
            full_X_base[col_idx] = val

    # Compute base prediction
    base_effect = gbm_reg_fold.predict(full_X_base.reshape(1, -1))[0] if fold_idx > 0 else 0.0

    # Re-train on all data for base prediction (use the last fold's model temporarily)
    # Actually, use the full-data GBM from exp04
    from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
    gbm_reg_full = GradientBoostingRegressor(**GBM_KWARGS)
    gbm_reg_full.fit(X_all, y_reg)
    base_effect = gbm_reg_full.predict(full_X_base.reshape(1, -1))[0]

    print(f"    Base knee point effect: {base_effect:.2f} Lu")

    # 100-perturbation Monte Carlo
    # For each decision variable, perturb within CI and compute effect
    scenario_perturbations = {}
    variable_effects = {}

    for var_name in DV_ORDER:
        lo, hi = DV_BOUNDS[var_name]
        # Get CI or use ±5% of bounds as uncertainty range
        unc_data = param_unc.get(var_name, None)
        if unc_data is not None:
            unc_lo = unc_data['lower']
            unc_hi = unc_data['upper']
        else:
            unc_lo = lo
            unc_hi = hi

        # Perturb this variable uniformly within [unc_lo, unc_hi]
        n_pert_local = N_PERT // len(DV_ORDER)
        X_pert = np.tile(base_x.copy(), (n_pert_local, 1))
        var_idx = DV_INDICES[var_name]

        # Generate perturbations
        pert_values = rng_unc.uniform(unc_lo, unc_hi, n_pert_local)
        X_pert[:, var_idx] = pert_values

        # Build full feature matrices
        full_X_pert = np.zeros((n_pert_local, len(ALL_FEATURE_COLS)), dtype=np.float64)
        for j, name in enumerate(DV_ORDER):
            col_idx = ALL_FEATURE_COLS.index(name)
            full_X_pert[:, col_idx] = X_pert[:, j]
        for name, val in ctx.items():
            if name in ALL_FEATURE_COLS:
                col_idx = ALL_FEATURE_COLS.index(name)
                full_X_pert[:, col_idx] = val

        # Compute perturbed effects
        pert_effects = gbm_reg_full.predict(full_X_pert)
        base_effects = np.full(n_pert_local, base_effect)
        var_effects = pert_effects - base_effects  # deviation from base

        variable_effects[var_name] = {
            'mean_deviation': float(np.mean(np.abs(var_effects))),
            'std_deviation': float(np.std(var_effects)),
            'max_deviation': float(np.max(np.abs(var_effects))),
            'variance_contribution': float(np.var(var_effects)),
        }
        scenario_perturbations[var_name] = {
            'n_samples': n_pert_local,
            'pert_mean': float(np.mean(pert_values)),
            'pert_std': float(np.std(pert_values)),
            'effect_mean': float(np.mean(pert_effects)),
            'effect_std': float(np.std(pert_effects))
        }
        print(f"    {var_name}: effect_std = {variable_effects[var_name]['std_deviation']:.4f}, "
              f"max_dev = {variable_effects[var_name]['max_deviation']:.4f}")

    # Sensitivity ranking for this scenario
    var_variances = {k: v['variance_contribution'] for k, v in variable_effects.items()}
    total_var = sum(var_variances.values())
    sensitivity_ranking = sorted(
        var_variances.items(),
        key=lambda x: x[1], reverse=True
    )
    sensitivity_pct = [(name, round(val / total_var * 100, 2)) for name, val in sensitivity_ranking]

    print(f"    Sensitivity ranking: {sensitivity_pct[:3]}")

    # Store per-scenario results
    uncertainty_results['scenarios'][sce_name] = {
        'base_knee_point': {name: float(sce_rec[name]) for name in DV_ORDER},
        'base_effect': float(base_effect),
        'base_context': {k: float(v) for k, v in ctx.items()},
        'variable_perturbations': scenario_perturbations,
        'variable_effects': variable_effects,
        'sensitivity_ranking': sensitivity_pct,
        'total_output_variance': float(total_var),
        'cv': float(np.sqrt(total_var) / abs(base_effect)) if abs(base_effect) > 0 else float('nan')
    }

# Aggregate sensitivity across scenarios
print("\n  --- Aggregated Sensitivity Ranking ---")
agg_sensitivity = {name: 0.0 for name in DV_ORDER}
for sce_name, sce_data in uncertainty_results['scenarios'].items():
    for name, pct in sce_data['sensitivity_ranking']:
        agg_sensitivity[name] += pct / len(uncertainty_results['scenarios'])

agg_ranking = sorted(agg_sensitivity.items(), key=lambda x: x[1], reverse=True)
print(f"  Top 3 most sensitive parameters:")
for rank, (name, pct) in enumerate(agg_ranking[:3], 1):
    print(f"    #{rank}: {name} ({pct:.1f}% avg contribution)")

uncertainty_results['aggregated_sensitivity_ranking'] = [
    {'parameter': name, 'avg_pct_contribution': round(pct, 2)} for name, pct in agg_ranking
]

# Save uncertainty results
unc_output = LOG_DIR / f"stage6_uncertainty_propagation.json"
with open(unc_output, 'w') as f:
    json.dump(uncertainty_results, f, indent=2)
print(f"\n  Uncertainty results saved to: {unc_output}")


# ============================================================================
# LAYER 3: PHYSICAL TWIN VALIDATION
# ============================================================================
print("\n" + "=" * 70)
print("LAYER 3: PHYSICAL TWIN VALIDATION")
print("=" * 70)

# Check constraints for each knee point recommendation
physical_results = {
    'thresholds': {},
    'scenarios': {}
}

# Define all 6 constraints with their check functions
constraints_def = {
    'g1_prob_qualified': {
        'name': 'P(qualified|x,c)_LCB >= 0.90',
        'description': 'Lower confidence bound of qualified probability >= 90%',
        'threshold': 0.90,
    },
    'g2_gp_pressure': {
        'name': 'GP <= GD * 0.025 MPa/m',
        'description': 'Grouting pressure must not exceed in-situ lithostatic stress',
    },
    'g3_wcr_bounds': {
        'name': '0.5 <= WCR <= 4.0',
        'description': 'Physical bounds for water-cement ratio',
    },
    'g4_uiv_bounds': {
        'name': '56 <= UIV <= 1662 L/m',
        'description': 'Physical bounds for unit injection volume',
    },
    'g5_time_bounds': {
        'name': '1.17 <= time <= 22.21 h',
        'description': 'Physical bounds for grouting time',
    },
    'g6_cubic_law': {
        'name': '|pred - cubic_law| / pred <= 50%',
        'description': 'Deviation from cubic law <= 50% (soft constraint)',
        'threshold': 0.50,
    },
}

# SHAP favorable interval check (WCR in [0.6, 1.2])
SHAP_FAVORABLE = {
    'WCR': (0.6, 1.2),
    'GP': (0.5, 2.0),
    'time': (5.0, 20.0),
    'UIV': (100.0, 800.0),
}

n_total_checks = 0
n_passed_checks = 0

for sce_name, sce_rec in recommendations.items():
    print(f"\n  --- Scenario: {sce_name} ---")

    ctx = PROB_DEF['scenarios'][sce_name]['context'].copy()
    gd = ctx['GD']

    scenario_checks = {}

    # Build full feature for classifier prediction
    full_X_phys = np.zeros(len(ALL_FEATURE_COLS), dtype=np.float64)
    for name in DV_ORDER:
        col_idx = ALL_FEATURE_COLS.index(name)
        full_X_phys[col_idx] = sce_rec[name]
    for name, val in ctx.items():
        if name in ALL_FEATURE_COLS:
            col_idx = ALL_FEATURE_COLS.index(name)
            full_X_phys[col_idx] = val

    # ---- g1: P(qualified)_LCB >= 0.90 ----
    # LCB = p - 1.645 * sqrt(p*(1-p)/n), n=219
    probs_cls = gbm_cls_fold.predict_proba(full_X_phys.reshape(1, -1))[0] if fold_idx > 0 else 0.5
    gbm_cls_full = GradientBoostingClassifier(**GBM_KWARGS)
    pos_ratio = n_pos / len(y_cls)
    sample_weights_full = np.where(y_cls == 1, 1.0, pos_ratio)
    gbm_cls_full.fit(X_all, y_cls, sample_weight=sample_weights_full)
    probs_cls = gbm_cls_full.predict_proba(full_X_phys.reshape(1, -1))[0, 1]
    lcb = probs_cls - 1.645 * np.sqrt(probs_cls * (1 - probs_cls) / 219)
    g1_pass = lcb >= 0.90
    scenario_checks['g1_prob_qualified'] = {
        'value': float(probs_cls),
        'lcb': float(lcb),
        'pass': bool(g1_pass),
        'threshold': 0.90
    }
    n_total_checks += 1
    if g1_pass:
        n_passed_checks += 1
    print(f"    g1 (prob qualified LCB): p={probs_cls:.4f}, LCB={lcb:.4f} -> {'PASS' if g1_pass else 'FAIL'}")

    # ---- g2: GP <= GD * 0.025 MPa/m ----
    gp = sce_rec['GP']
    gp_critical = gd * 0.025
    g2_pass = gp <= gp_critical
    scenario_checks['g2_gp_pressure'] = {
        'value': float(gp),
        'critical': float(gp_critical),
        'pass': bool(g2_pass),
        'description': f'GP={gp:.4f} MPa vs Lithostatic={gp_critical:.4f} MPa'
    }
    n_total_checks += 1
    if g2_pass:
        n_passed_checks += 1
    print(f"    g2 (GP <= GD*0.025): GP={gp:.4f} <= {gp_critical:.4f} -> {'PASS' if g2_pass else 'FAIL'}")

    # ---- g3: WCR within [0.5, 4.0] ----
    wcr = sce_rec['WCR']
    g3_pass = 0.5 <= wcr <= 4.0
    scenario_checks['g3_wcr_bounds'] = {
        'value': float(wcr),
        'pass': bool(g3_pass),
        'description': f'WCR={wcr:.4f} in [0.5, 4.0]'
    }
    n_total_checks += 1
    if g3_pass:
        n_passed_checks += 1
    print(f"    g3 (WCR bounds): WCR={wcr:.4f} in [0.5, 4.0] -> {'PASS' if g3_pass else 'FAIL'}")

    # ---- g4: UIV within [56, 1662] ----
    uiv = sce_rec['UIV']
    g4_pass = 56.0 <= uiv <= 1662.0
    scenario_checks['g4_uiv_bounds'] = {
        'value': float(uiv),
        'pass': bool(g4_pass),
        'description': f'UIV={uiv:.2f} in [56, 1662] L/m'
    }
    n_total_checks += 1
    if g4_pass:
        n_passed_checks += 1
    print(f"    g4 (UIV bounds): UIV={uiv:.2f} in [56, 1662] -> {'PASS' if g4_pass else 'FAIL'}")

    # ---- g5: time within [1.17, 22.21] and <= 24h ----
    t = sce_rec['time']
    g5a_pass = 1.17 <= t <= 22.21
    g5b_pass = t <= 24.0
    g5_pass = g5a_pass and g5b_pass
    scenario_checks['g5_time_bounds'] = {
        'value': float(t),
        'pass': bool(g5_pass),
        'sub_checks': {
            'in_physical_range': bool(g5a_pass),
            'within_24h': bool(g5b_pass)
        },
        'description': f'time={t:.2f}h in [1.17,22.21], <=24h'
    }
    n_total_checks += 1
    if g5_pass:
        n_passed_checks += 1
    print(f"    g5 (time bounds): time={t:.2f}h in [1.17,22.21] <=24h -> {'PASS' if g5_pass else 'FAIL'}")

    # ---- g6: Cubic law consistency ----
    # Cubic law: Q ∝ b^3, where b is aperture, and GP drives aperture opening.
    # Approximate cubic law: delta_WP ∝ GP^3 * K0 (where K0 is initial permeability)
    # Use simple power law: pred_effect = k * GP^3 * init_perm
    # Fit k from the dataset using log-log regression
    init_perm = ctx.get('init_permeability_proxy', sce_rec.get('init_permeability_proxy', 20.0))
    gp_cubic = sce_rec['GP']

    # Compute predicted effect
    pred_effect = gbm_reg_full.predict(full_X_phys.reshape(1, -1))[0]

    # Estimate cubic-law-based effect:
    # Using the dataset to fit a cubic law coefficient
    # Approximate: effect_cubic = alpha * GP^3 * init_perm_proxy
    # We estimate alpha from dataset stats
    alpha_cubic = np.mean(y_reg) / (np.mean(df['GP']**3) * np.mean(df.get('init_permeability_proxy', df['WP'].values)))
    effect_cubic_est = alpha_cubic * (gp_cubic ** 3) * init_perm

    # Relative deviation
    rel_deviation = abs(pred_effect - effect_cubic_est) / (abs(pred_effect) + 1e-10)
    g6_pass = rel_deviation <= 0.50
    scenario_checks['g6_cubic_law'] = {
        'pred_effect': float(pred_effect),
        'cubic_law_est': float(effect_cubic_est),
        'relative_deviation': float(rel_deviation),
        'pass': bool(g6_pass),
        'description': f'|{pred_effect:.2f} - {effect_cubic_est:.2f}| / {pred_effect:.2f} = {rel_deviation:.2%}'
    }
    n_total_checks += 1
    if g6_pass:
        n_passed_checks += 1
    print(f"    g6 (cubic law): rel_dev={rel_deviation:.2%} <= 50% -> {'PASS' if g6_pass else 'FAIL'}")

    # ---- SHAP favorable interval checks ----
    shap_results = {}
    for var_name, (lo, hi) in SHAP_FAVORABLE.items():
        val = sce_rec.get(var_name, None)
        if val is not None:
            in_favorable = lo <= val <= hi
            shap_results[var_name] = {
                'value': float(val),
                'favorable_range': [float(lo), float(hi)],
                'in_favorable': bool(in_favorable)
            }
            n_total_checks += 1
            if in_favorable:
                n_passed_checks += 1
            print(f"    SHAP favorable [{var_name}]: {val:.4f} in [{lo:.1f}, {hi:.1f}] -> "
                  f"{'PASS' if in_favorable else 'FAIL'}")

    scenario_checks['shap_favorable_intervals'] = shap_results

    # Compute scenario-level pass rate
    all_pass = all(
        v.get('pass', v.get('in_favorable', False))
        for check_name, v in scenario_checks.items()
        if check_name not in ('shap_favorable_intervals', 'overall_pass', 'n_constraints', 'n_passed')
    ) and all(
        v['in_favorable']
        for v in shap_results.values()
    )
    scenario_checks['overall_pass'] = bool(all_pass)
    scenario_checks['n_constraints'] = len(scenario_checks) - 1  # exclude overall
    scenario_checks['n_passed'] = sum(
        1 for check_name, v in scenario_checks.items()
        if check_name not in ('shap_favorable_intervals', 'overall_pass', 'n_constraints')
        and v.get('pass', False)
    ) + sum(1 for v in shap_results.values() if v['in_favorable'])

    physical_results['scenarios'][sce_name] = scenario_checks

# Aggregate physical validation
physical_results['summary'] = {
    'total_checks': n_total_checks,
    'passed_checks': n_passed_checks,
    'pass_rate': round(n_passed_checks / n_total_checks, 4) if n_total_checks > 0 else 0.0,
    'scenarios_all_pass': all(
        v['overall_pass'] for v in physical_results['scenarios'].values()
    )
}
print(f"\n  --- Physical Validation Summary ---")
print(f"  Total constraints: {n_total_checks}, Passed: {n_passed_checks}, "
      f"Pass rate: {n_passed_checks / n_total_checks:.1%}")
print(f"  All scenarios pass all constraints: "
      f"{'YES' if physical_results['summary']['scenarios_all_pass'] else 'NO'}")

# Save physical validation results
phys_output = LOG_DIR / f"stage6_physical_validation.json"
with open(phys_output, 'w') as f:
    json.dump(physical_results, f, indent=2)
print(f"\n  Physical validation saved to: {phys_output}")


# ============================================================================
# OUTPUT 4: Validation Summary Table
# ============================================================================
print("\n" + "=" * 70)
print("GENERATING SUMMARY TABLE")
print("=" * 70)

# Build summary CSV
summary_rows = []

for sce_name in SCENARIOS:
    sce_rec = recommendations.get(sce_name, pd.Series(dtype=float))
    if not isinstance(sce_rec, pd.Series):
        if hasattr(sce_rec, 'empty') and not sce_rec.empty:
            sce_rec = sce_rec.iloc[0] if hasattr(sce_rec, 'iloc') else pd.Series(dtype=float)
        else:
            sce_rec = pd.Series(dtype=float)

    row = {
        'Scenario': sce_name,
        'WCR': float(sce_rec.get('WCR', np.nan)),
        'GP': float(sce_rec.get('GP', np.nan)),
        'UIV': float(sce_rec.get('UIV', np.nan)),
        'time': float(sce_rec.get('time', np.nan)),
    }

    # LOBO metrics for this scenario (from fold data)
    reg_fold = next((f for f in lobo_results['regression']['fold_metrics']
                     if f['test_scenario'] == sce_name), None)
    cls_fold = next((f for f in lobo_results['classification']['fold_metrics']
                     if f['test_scenario'] == sce_name), None)
    if reg_fold:
        row.update({
            'LOBO_R2': round(reg_fold['r2'], 4),
            'LOBO_RMSE': round(reg_fold['rmse'], 2),
            'LOBO_MAE': round(reg_fold['mae'], 2),
        })
    if cls_fold:
        row.update({
            'LOBO_AUC': round(cls_fold['auc'], 4),
            'LOBO_PR_AUC_cls': round(cls_fold['pr_auc_cls'], 4),
            'LOBO_MCC': round(cls_fold['mcc'], 4),
        })

    # Top sensitive parameter for this scenario
    if sce_name in uncertainty_results['scenarios']:
        top_param = uncertainty_results['scenarios'][sce_name]['sensitivity_ranking'][0]
        row['Top_Sensitive_Param'] = top_param[0]
        row['Top_Sensitive_Pct'] = top_param[1]
        row['Total_Output_Variance'] = round(
            uncertainty_results['scenarios'][sce_name]['total_output_variance'], 4
        )
        row['Output_CV'] = round(
            uncertainty_results['scenarios'][sce_name]['cv'], 4
        )

    # Constraint pass rates
    if sce_name in physical_results['scenarios']:
        sce_phys = physical_results['scenarios'][sce_name]
        row['Constraints_All_Pass'] = sce_phys['overall_pass']
        row['g1_prob_qualified_pass'] = sce_phys['g1_prob_qualified']['pass']
        row['g2_GP_pressure_pass'] = sce_phys['g2_gp_pressure']['pass']
        row['g3_WCR_bounds_pass'] = sce_phys['g3_wcr_bounds']['pass']
        row['g4_UIV_bounds_pass'] = sce_phys['g4_uiv_bounds']['pass']
        row['g5_time_bounds_pass'] = sce_phys['g5_time_bounds']['pass']
        row['g6_cubic_law_pass'] = sce_phys['g6_cubic_law']['pass']
        shap_int = sce_phys['shap_favorable_intervals']
        row['SHAP_WCR_favorable'] = shap_int.get('WCR', {}).get('in_favorable', False)
        row['SHAP_GP_favorable'] = shap_int.get('GP', {}).get('in_favorable', False)

    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
summary_csv = TBL_DIR / "stage6_validation_summary.csv"
summary_df.to_csv(summary_csv, index=False)
print(f"  Summary table saved to: {summary_csv}")

# Also add aggregate row
agg_row = {
    'Scenario': 'AGGREGATE',
    'LOBO_R2_mean': round(lobo_results['regression']['aggregate']['r2_mean'], 4),
    'LOBO_R2_std': round(lobo_results['regression']['aggregate']['r2_std'], 4),
    'LOBO_AUC_mean': round(lobo_results['classification']['aggregate']['auc_mean'], 4),
    'LOBO_AUC_std': round(lobo_results['classification']['aggregate']['auc_std'], 4),
    'LOBO_MCC_mean': round(lobo_results['classification']['aggregate']['mcc_mean'], 4),
    'Overall_Constraint_Pass_Rate': physical_results['summary']['pass_rate'],
    'All_Scenarios_Pass_Constraints': physical_results['summary']['scenarios_all_pass'],
    'LOBO_R2_threshold': 0.60,
    'LOBO_R2_passes': lobo_results['regression']['aggregate']['passes_r2_threshold'],
    'LOBO_AUC_threshold': 0.70,
    'LOBO_AUC_passes': lobo_results['classification']['aggregate']['passes_auc_threshold'],
}
# Append aggregate row
summary_df_with_agg = pd.concat([summary_df, pd.DataFrame([agg_row])], ignore_index=True)
summary_df_with_agg.to_csv(summary_csv, index=False)
print(f"  Summary with aggregate row saved to: {summary_csv}")


# ============================================================================
# OUTPUT 5: Validation Figures (PDF)
# ============================================================================
print("\n" + "=" * 70)
print("GENERATING VALIDATION FIGURES")
print("=" * 70)

# Professional matplotlib styling
plt.style.use('seaborn-v0_8-whitegrid')
matplotlib.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

fig = plt.figure(figsize=(14, 10))
gs = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# ----- Plot 1: LOBO CV Results -----
# Subplot 1a: R2 and AUC per fold
ax1 = fig.add_subplot(gs[0, 0])
folds = [f'Fold {i+1}\n({SCENARIOS[i][:3]})' for i in range(3)]
x_pos = np.arange(3)
bar_width = 0.35

reg_bars = ax1.bar(x_pos - bar_width/2,
                   [lobo_results['regression']['fold_metrics'][i]['r2'] for i in range(3)],
                   bar_width, label='R2', color=BLUE, alpha=0.85)
cls_bars = ax1.bar(x_pos + bar_width/2,
                   [lobo_results['classification']['fold_metrics'][i]['auc'] for i in range(3)],
                   bar_width, label='AUC', color=ORANGE, alpha=0.85)

# Threshold lines
ax1.axhline(y=0.60, color=BLUE, linestyle='--', linewidth=1.5, alpha=0.7, label='R2 threshold (0.60)')
ax1.axhline(y=0.70, color=ORANGE, linestyle='--', linewidth=1.5, alpha=0.7, label='AUC threshold (0.70)')

ax1.set_xticks(x_pos)
ax1.set_xticklabels(folds)
ax1.set_ylabel('Score')
ax1.set_title('Layer 1: LOBO CV - R2 & AUC per Fold')
ax1.legend(fontsize=8, loc='lower right')
ax1.set_ylim(0, 1.05)

# Add value labels
for bar in reg_bars:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8, color=BLUE)
for bar in cls_bars:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8, color=ORANGE)

# ----- Plot 1b: LOBO aggregate summary -----
ax2 = fig.add_subplot(gs[0, 1])
metrics = ['R2', 'AUC', 'PR-AUC', 'MCC']
reg_agg = lobo_results['regression']['aggregate']
cls_agg = lobo_results['classification']['aggregate']

# Normalize to [0, 1] for comparison
normalized_vals = [
    reg_agg['r2_mean'],
    cls_agg['auc_mean'],
    cls_agg['pr_auc_cls_mean'],
    cls_agg['mcc_mean']
]
thresholds_norm = [0.60, 0.70, 0.50, 0.30]

colors_norm = []
for v, t in zip(normalized_vals, thresholds_norm):
    colors_norm.append(GREEN if v >= t else RED)

bars = ax2.barh(metrics, normalized_vals, color=colors_norm, alpha=0.8, height=0.5)
for bar, val, thr in zip(bars, normalized_vals, thresholds_norm):
    ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
             f'{val:.3f} (thr={thr})', va='center', ha='left', fontsize=8)
    ax2.axvline(x=thr, ymin=bar.get_y()/len(metrics), ymax=(bar.get_y()+bar.get_height())/len(metrics),
                color=GRAY, linestyle=':', linewidth=1)
ax2.set_xlim(0, 1.2)
ax2.set_xlabel('Score')
ax2.set_title('Layer 1: Aggregate LOBO Metrics')

# ----- Plot 2: Sensitivity Ranking -----
ax3 = fig.add_subplot(gs[0, 2])
agg_rank = uncertainty_results['aggregated_sensitivity_ranking']
param_names = [r['parameter'] for r in agg_rank]
param_pcts = [r['avg_pct_contribution'] for r in agg_rank]
param_colors = [BLUE if i < 3 else L_GRAY for i in range(len(param_names))]

bars = ax3.barh(param_names[::-1], param_pcts[::-1], color=param_colors[::-1], alpha=0.8, height=0.6)
for bar, val in zip(bars, param_pcts[::-1]):
    ax3.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
             f'{val:.1f}%', va='center', ha='left', fontsize=8)
ax3.set_xlabel('Avg. Variance Contribution (%)')
ax3.set_title('Layer 2: Sensitivity Ranking\n(All Scenarios)')
ax3.set_xlim(0, max(param_pcts) * 1.3)

# ----- Plot 3: Uncertainty per scenario -----
ax4 = fig.add_subplot(gs[1, 0])
sce_names_short = list(uncertainty_results['scenarios'].keys())
x_unc = np.arange(len(sce_names_short))
width_unc = 0.25

effect_means = [uncertainty_results['scenarios'][s]['base_effect'] for s in sce_names_short]
effect_stds = [np.sqrt(uncertainty_results['scenarios'][s]['total_output_variance']) for s in sce_names_short]

ax4.bar(x_unc, effect_means, width_unc, color=[SCENARIO_COLORS[s] for s in sce_names_short],
        alpha=0.8, label='Base Effect (Lu)')
ax4.errorbar(x_unc, effect_means, yerr=effect_stds, fmt='none', color='black',
             capsize=5, linewidth=1.5, label='Output Std')
ax4.set_xticks(x_unc)
ax4.set_xticklabels([s[:3].upper() for s in sce_names_short])
ax4.set_ylabel('Predicted delta_WP (Lu)')
ax4.set_title('Layer 2: Output Uncertainty\nper Scenario')
ax4.legend(fontsize=8)

# ----- Plot 4: Constraint heatmap -----
ax5 = fig.add_subplot(gs[1, 1])
constraint_names = ['g1\n(prob)', 'g2\n(GP)', 'g3\n(WCR)', 'g4\n(UIV)', 'g5\n(time)', 'g6\n(cubic)']
heatmap_data = []
for sce in SCENARIOS:
    sce_phys = physical_results['scenarios'].get(sce, {})
    row = [
        int(sce_phys.get('g1_prob_qualified', {}).get('pass', False)),
        int(sce_phys.get('g2_gp_pressure', {}).get('pass', False)),
        int(sce_phys.get('g3_wcr_bounds', {}).get('pass', False)),
        int(sce_phys.get('g4_uiv_bounds', {}).get('pass', False)),
        int(sce_phys.get('g5_time_bounds', {}).get('pass', False)),
        int(sce_phys.get('g6_cubic_law', {}).get('pass', False)),
    ]
    heatmap_data.append(row)

heatmap_arr = np.array(heatmap_data)
heatmap_cmap = LinearSegmentedColormap.from_list('RG',
    [RED, '#ffcccc', GREEN, '#ccffcc'])
im = ax5.imshow(heatmap_arr, cmap=heatmap_cmap, aspect='auto', vmin=0, vmax=1)
ax5.set_xticks(np.arange(6))
ax5.set_xticklabels(constraint_names, fontsize=8)
ax5.set_yticks(np.arange(len(SCENARIOS)))
ax5.set_yticklabels([s[:3].upper() for s in SCENARIOS])
ax5.set_title('Layer 3: Constraint Satisfaction\nHeatmap')

# Add check marks
for i in range(len(SCENARIOS)):
    for j in range(6):
        val = heatmap_arr[i, j]
        color = 'white'
        marker = 'X' if val == 0 else 'O'
        ax5.text(j, i, marker, ha='center', va='center', fontsize=9,
                 color=color, fontweight='bold')

# ----- Plot 5: SHAP favorable interval bar -----
ax6 = fig.add_subplot(gs[1, 2])
shap_vars = ['WCR', 'GP', 'time', 'UIV']
n_sc = len(SCENARIOS)
shap_pass_matrix = np.zeros((n_sc, len(shap_vars)))
for si, sce in enumerate(SCENARIOS):
    sce_phys = physical_results['scenarios'].get(sce, {})
    shap_int = sce_phys.get('shap_favorable_intervals', {})
    for vi, var in enumerate(shap_vars):
        shap_pass_matrix[si, vi] = int(shap_int.get(var, {}).get('in_favorable', False))

im2 = ax6.imshow(shap_pass_matrix, cmap=heatmap_cmap, aspect='auto', vmin=0, vmax=1)
ax6.set_xticks(np.arange(len(shap_vars)))
ax6.set_xticklabels(shap_vars, fontsize=8)
ax6.set_yticks(np.arange(n_sc))
ax6.set_yticklabels([s[:3].upper() for s in SCENARIOS])
ax6.set_title('Layer 3: SHAP Favorable\nInterval Check')

for i in range(n_sc):
    for j in range(len(shap_vars)):
        val = shap_pass_matrix[i, j]
        color = 'white'
        marker = 'X' if val == 0 else 'O'
        ax6.text(j, i, marker, ha='center', va='center', fontsize=9,
                 color=color, fontweight='bold')

# ----- Plot 6: Overall validation radar / summary -----
ax7 = fig.add_subplot(gs[2, :2])

# Build a summary bar chart showing pass/fail for each validation criterion
criteria = [
    'LOBO R2 >= 0.60',
    'LOBO AUC >= 0.70',
    'g1: Prob Qualified',
    'g2: GP Pressure',
    'g3: WCR Bounds',
    'g4: UIV Bounds',
    'g5: Time Bounds',
    'g6: Cubic Law',
    'SHAP WCR Favorable',
    'SHAP GP Favorable',
]

# Aggregate pass rates
criteria_pass_rates = [
    float(lobo_results['regression']['aggregate']['passes_r2_threshold']),
    float(lobo_results['classification']['aggregate']['passes_auc_threshold']),
]

# Count constraint pass across scenarios
for g_name in ['g1_prob_qualified', 'g2_gp_pressure', 'g3_wcr_bounds',
               'g4_uiv_bounds', 'g5_time_bounds', 'g6_cubic_law']:
    pass_count = sum(
        1 for sce in SCENARIOS
        if physical_results['scenarios'].get(sce, {}).get(g_name, {}).get('pass', False)
    )
    criteria_pass_rates.append(pass_count / len(SCENARIOS))

# SHAP favorable
for var in ['WCR', 'GP']:
    pass_count = sum(
        1 for sce in SCENARIOS
        if physical_results['scenarios'].get(sce, {}).get('shap_favorable_intervals', {}).get(var, {}).get('in_favorable', False)
    )
    criteria_pass_rates.append(pass_count / len(SCENARIOS))

criteria_colors = [GREEN if r == 1.0 else (ORANGE if r >= 0.5 else RED) for r in criteria_pass_rates]

bars = ax7.barh(criteria, criteria_pass_rates, color=criteria_colors, alpha=0.85, height=0.55)
for bar, val in zip(bars, criteria_pass_rates):
    ax7.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
             f'{val:.0%}', va='center', ha='left', fontsize=9)
ax7.axvline(x=1.0, color=GRAY, linestyle='--', linewidth=1, alpha=0.5)
ax7.set_xlim(0, 1.35)
ax7.set_xlabel('Pass Rate (across 3 scenarios)')
ax7.set_title('Stage 6: Three-Layer Validation Summary\n(All Criteria)')
ax7.tick_params(axis='y', labelsize=9)

# ----- Plot 7: Knee point parameter values -----
ax8 = fig.add_subplot(gs[2, 2])
# Show the recommended knee point values for each scenario
# Radar-style: show WCR, GP, UIV, time for each scenario
from matplotlib.patches import Patch

# Create grouped bar for key parameters
key_params = ['WCR', 'GP', 'UIV']
key_params_ranges = [(0.6, 1.2), (0.5, 2.0), (100, 800)]
n_kp = len(key_params)

x_kp = np.arange(n_kp)
w_kp = 0.25

for si, sce in enumerate(SCENARIOS):
    sce_rec = recommendations.get(sce, pd.Series(dtype=float))
    if not isinstance(sce_rec, pd.Series):
        if hasattr(sce_rec, 'empty') and not sce_rec.empty:
            sce_rec = sce_rec.iloc[0] if hasattr(sce_rec, 'iloc') else pd.Series(dtype=float)
        else:
            sce_rec = pd.Series(dtype=float)

    vals = [float(sce_rec.get(p, np.nan)) for p in key_params]
    offset = (si - 1) * w_kp
    ax8.bar(x_kp + offset, vals, w_kp, label=sce[:3].upper(),
            color=SCENARIO_COLORS[sce], alpha=0.8)

# Add favorable interval markers
for pi, (param, (lo, hi)) in enumerate(zip(key_params, key_params_ranges)):
    ax8.fill_between([pi - 0.35, pi + 0.35], lo, hi, color=L_GRAY, alpha=0.15, label='_nolegend_')

ax8.set_xticks(x_kp)
ax8.set_xticklabels(key_params, fontsize=9)
ax8.set_ylabel('Value')
ax8.set_title('Knee Point Values\n(Shaded: SHAP favorable)')
ax8.legend(fontsize=8, loc='upper right')

# Add y-axis span for favorable intervals
for pi, (param, (lo, hi)) in enumerate(zip(key_params, key_params_ranges)):
    ax8.fill_betweenx([lo, hi], pi - 0.35, pi + 0.35, color=L_GRAY, alpha=0.1)

# Add overall title
fig.suptitle('Stage 6: Three-Layer Validation of PIS-CMOO Recommendations', fontsize=14, fontweight='bold', y=1.02)

# Save figure
fig_pdf = FIG_DIR / "stage6_validation.pdf"
fig.savefig(fig_pdf, format='pdf', bbox_inches='tight')
fig_png = FIG_DIR / "stage6_validation.png"
fig.savefig(fig_png, format='png', dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"  Figures saved to:\n    {fig_pdf}\n    {fig_png}")


# ============================================================================
# FINAL SUMMARY REPORT
# ============================================================================
print("\n" + "=" * 70)
print("STAGE 6 VALIDATION COMPLETE")
print("=" * 70)

print(f"""
Layer 1 - LOBO Cross-Validation (3-fold, Leave-One-Scenario-Out):
  Regression surrogate (GBM, max_depth=5, n_estimators=200):
    R2 mean = {lobo_results['regression']['aggregate']['r2_mean']:.4f} (std = {lobo_results['regression']['aggregate']['r2_std']:.4f})
    RMSE mean = {lobo_results['regression']['aggregate']['rmse_mean']:.2f} Lu
    MAE mean = {lobo_results['regression']['aggregate']['mae_mean']:.2f} Lu
    Threshold R2 >= 0.60: {'PASS' if lobo_results['regression']['aggregate']['passes_r2_threshold'] else 'FAIL'}

  Classification surrogate (GBM):
    AUC mean = {lobo_results['classification']['aggregate']['auc_mean']:.4f} (std = {lobo_results['classification']['aggregate']['auc_std']:.4f})
    PR-AUC(cls) mean = {lobo_results['classification']['aggregate']['pr_auc_cls_mean']:.4f}
    MCC mean = {lobo_results['classification']['aggregate']['mcc_mean']:.4f}
    Threshold AUC >= 0.70: {'PASS' if lobo_results['classification']['aggregate']['passes_auc_threshold'] else 'FAIL'}

Layer 2 - Uncertainty Propagation (100 perturbations per scenario):
  Most sensitive parameters (avg across 3 scenarios):
    1. {agg_ranking[0][0]} ({agg_ranking[0][1]:.1f}%)
    2. {agg_ranking[1][0]} ({agg_ranking[1][1]:.1f}%)
    3. {agg_ranking[2][0]} ({agg_ranking[2][1]:.1f}%)

Layer 3 - Physical Twin Validation:
  Constraint satisfaction rate: {physical_results['summary']['pass_rate']:.1%}
  All scenarios pass all constraints: {'YES' if physical_results['summary']['scenarios_all_pass'] else 'NO'}

Output files:
  {lobo_output}
  {unc_output}
  {phys_output}
  {summary_csv}
  {fig_pdf}
""")

print("=" * 70)