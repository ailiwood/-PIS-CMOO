"""
Stage 4: PIS-CMOO Optimization Problem Definition

Defines the multi-objective constrained optimization problem for grouting engineering
based on SHAP findings from Stage 3.

Mathematical form:
    max f1(x,c) = effect_delta_WP(x,c)        # effect (Lu), larger is better
    min f2(x,c) = cost_proxy(x,c)               # cost (CNY/m), smaller is better
    min f3(x,c) = total_time(x,c)               # time (h), shorter is better

    s.t. g1: P(qualified|x,c)_LCB >= 0.90     # probability constraint
          g2: GP_min <= GP <= GP_max             # grouting pressure bounds
          g3: WCR_min <= WCR <= WCR_max          # water-cement ratio bounds
          g4: UIV_min <= UIV <= UIV_max           # grout volume bounds
          g5: time_min <= time <= time_max         # time bounds
          g6: GP <= GP_critical                    # in-situ stress critical value

Decision variables (x):
  WCR, GP, UIV, time, slurry_conc, cement_sand_ratio, early_strength_agent

Fixed context (c):
  GD, GHS, DS, LGS, wv_mean, wv_std, wv_range, wv_dominant_freq,
  wv_max_power, wv_avg_power, wv_power_entropy, rock_hardness,
  init_permeability_proxy
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

BASE_DIR = Path(r"E:\00project_code\main_zhe\grouting_Effectiveness\v2")
DATA_CSV = BASE_DIR / "data" / "processed" / "dataset_with_synthetic.csv"
OUTPUT_DIR = BASE_DIR / "optimization"
OUTPUT_DIR.mkdir(exist_ok=True)

# ========================
# 1. Load data and extract bounds
# ========================
print("Loading data to extract variable bounds...")
df = pd.read_csv(DATA_CSV)

# Decision variables (from dataset)
DECISION_VARS = {
    'WCR': {'desc': 'Water-Cement Ratio', 'unit': '-',
             'data_min': float(df['WCR'].min()), 'data_max': float(df['WCR'].max()),
             'opt_min': None, 'opt_max': None,  # will be set from data
             'shap_rank': 2, 'shap_val': 0.0316,
             'corr': 0.0556, 'monotonicity': 'non_monotonic'},
    'GP': {'desc': 'Grouting Pressure', 'unit': 'MPa',
             'data_min': float(df['GP'].min()), 'data_max': float(df['GP'].max()),
             'opt_min': None, 'opt_max': None,
             'shap_rank': 1, 'shap_val': 0.0411,
             'corr': -0.2499, 'monotonicity': 'negative'},
    'UIV': {'desc': 'Unit Injection Volume', 'unit': 'L/m',
             'data_min': float(df['UIV'].min()), 'data_max': float(df['UIV'].max()),
             'opt_min': None, 'opt_max': None,
             'shap_rank': 12, 'shap_val': 0.0021,
             'corr': -0.0603, 'monotonicity': 'negative'},
    'time': {'desc': 'Grouting Time', 'unit': 'h',
             'data_min': float(df['time'].min()), 'data_max': float(df['time'].max()),
             'opt_min': None, 'opt_max': None,
             'shap_rank': 15, 'shap_val': 0.0019,
             'corr': 0.0232, 'monotonicity': 'positive'},
}

# Synthetic decision variables
SYNTHETIC_DECISION_VARS = {
    'slurry_conc': {'desc': 'Slurry Concentration', 'unit': '%',
                     'data_min': 65.0, 'data_max': 78.0,
                     'opt_min': 65.0, 'opt_max': 78.0,
                     'shap_rank': None, 'shap_val': None,
                     'corr': None, 'monotonicity': 'unknown'},
    'cement_sand_ratio': {'desc': 'Cement-Sand Ratio', 'unit': '-',
                          'data_min': 0.10, 'data_max': 0.25,
                          'opt_min': 0.10, 'opt_max': 0.25,
                          'shap_rank': None, 'shap_val': None,
                          'corr': None, 'monotonicity': 'unknown'},
    'early_strength_agent': {'desc': 'Early Strength Agent', 'unit': 'kg/m',
                             'data_min': 0.3, 'data_max': 8.5,
                             'opt_min': 0.3, 'opt_max': 8.5,
                             'shap_rank': None, 'shap_val': None,
                             'corr': None, 'monotonicity': 'unknown'},
}

# Set opt bounds from data (use 1st/99th percentile for robustness)
for name, var in DECISION_VARS.items():
    lo = float(df[name].quantile(0.01))
    hi = float(df[name].quantile(0.99))
    var['opt_min'] = lo
    var['opt_max'] = hi

# Fixed context variables
FIXED_CONTEXT_VARS = {
    'GD': {'desc': 'Grouting Depth', 'unit': 'm',
           'mean': float(df['GD'].mean()), 'std': float(df['GD'].std()),
           'min': float(df['GD'].min()), 'max': float(df['GD'].max()),
           'shap_rank': 3, 'shap_val': 0.0086, 'corr': -0.1215},
    'GHS': {'desc': 'GHS Index', 'unit': '-',
            'mean': float(df['GHS'].mean()), 'std': float(df['GHS'].std()),
            'min': float(df['GHS'].min()), 'max': float(df['GHS'].max()),
            'shap_rank': 11, 'shap_val': 0.0022, 'corr': 0.1476},
    'DS': {'desc': 'Drilling Spacing', 'unit': 'm',
           'mean': float(df['DS'].mean()), 'std': float(df['DS'].std()),
           'min': float(df['DS'].min()), 'max': float(df['DS'].max()),
           'shap_rank': 6, 'shap_val': 0.0039, 'corr': -0.2581},
    'LGS': {'desc': 'Grouting Section Length', 'unit': 'm',
            'mean': float(df['LGS'].mean()), 'std': float(df['LGS'].std()),
            'min': float(df['LGS'].min()), 'max': float(df['LGS'].max()),
            'shap_rank': 10, 'shap_val': 0.0023, 'corr': 0.0695},
    'wv_mean': {'desc': 'Wave Velocity Mean', 'unit': 'km/s',
                'mean': float(df['wv_mean'].mean()), 'std': float(df['wv_mean'].std()),
                'min': float(df['wv_mean'].min()), 'max': float(df['wv_mean'].max()),
                'shap_rank': 5, 'shap_val': 0.0044, 'corr': -0.1688},
    'wv_std': {'desc': 'Wave Velocity Std', 'unit': 'km/s',
               'mean': float(df['wv_std'].mean()), 'std': float(df['wv_std'].std()),
               'min': float(df['wv_std'].min()), 'max': float(df['wv_std'].max()),
               'shap_rank': 8, 'shap_val': 0.0031, 'corr': -0.0317},
    'wv_range': {'desc': 'Wave Velocity Range', 'unit': 'km/s',
                 'mean': float(df['wv_range'].mean()), 'std': float(df['wv_range'].std()),
                 'min': float(df['wv_range'].min()), 'max': float(df['wv_range'].max()),
                 'shap_rank': 7, 'shap_val': 0.0033, 'corr': -0.0753},
    'wv_dominant_freq': {'desc': 'Dominant Frequency', 'unit': 'Hz',
                         'mean': float(df['wv_dominant_freq'].mean()), 'std': float(df['wv_dominant_freq'].std()),
                         'min': float(df['wv_dominant_freq'].min()), 'max': float(df['wv_dominant_freq'].max()),
                         'shap_rank': 13, 'shap_val': 0.0011, 'corr': -0.0103},
    'wv_max_power': {'desc': 'Max Wave Power', 'unit': '-',
                     'mean': float(df['wv_max_power'].mean()), 'std': float(df['wv_max_power'].std()),
                     'min': float(df['wv_max_power'].min()), 'max': float(df['wv_max_power'].max()),
                     'shap_rank': 9, 'shap_val': 0.0027, 'corr': -0.0932},
    'wv_avg_power': {'desc': 'Avg Wave Power', 'unit': '-',
                     'mean': float(df['wv_avg_power'].mean()), 'std': float(df['wv_avg_power'].std()),
                     'min': float(df['wv_avg_power'].min()), 'max': float(df['wv_avg_power'].max()),
                     'shap_rank': 4, 'shap_val': 0.0056, 'corr': -0.0899},
    'wv_power_entropy': {'desc': 'Wave Power Entropy', 'unit': '-',
                        'mean': float(df['wv_power_entropy'].mean()), 'std': float(df['wv_power_entropy'].std()),
                        'min': float(df['wv_power_entropy'].min()), 'max': float(df['wv_power_entropy'].max()),
                        'shap_rank': 10, 'shap_val': 0.0024, 'corr': -0.0010},
}

# Synthetic context variables
SYNTHETIC_CONTEXT = {
    'rock_hardness': {'desc': 'Rock Hardness', 'unit': 'MPa',
                      'mean': float(df['rock_hardness'].mean()), 'std': float(df['rock_hardness'].std()),
                      'min': float(df['rock_hardness'].min()), 'max': float(df['rock_hardness'].max())},
    'init_permeability_proxy': {'desc': 'Initial Permeability', 'unit': 'Lu',
                                'mean': float(df['init_permeability_proxy'].mean()),
                                'std': float(df['init_permeability_proxy'].std()),
                                'min': float(df['init_permeability_proxy'].min()),
                                'max': float(df['init_permeability_proxy'].max())},
}

# ========================
# 2. Define optimization scenarios (fixed contexts)
# ========================
print("\nDefining optimization scenarios...")

# Define 3 representative geological scenarios based on GD quantiles
gd_low = df['GD'].quantile(0.33)
gd_high = df['GD'].quantile(0.67)

def make_context(df_subset):
    """Extract median context from a data subset."""
    ctx = {}
    for name in FIXED_CONTEXT_VARS:
        ctx[name] = float(df_subset[name].median()) if name in df_subset.columns else float(df[name].median())
    for name in SYNTHETIC_CONTEXT:
        ctx[name] = float(df_subset[name].median()) if name in df_subset.columns else float(df[name].median())
    return ctx

scenarios = {}

# Scenario 1: Shallow (low GD)
shallow = df[df['GD'] <= gd_low]
scenarios['shallow'] = {
    'name': 'Shallow Formation (GD <= ' + f'{gd_low:.1f}m)',
    'description': 'Low depth, typically softer rock',
    'GD_range': f'<= {gd_low:.1f}m',
    'context': make_context(shallow),
}

# Scenario 2: Medium depth
medium = df[(df['GD'] > gd_low) & (df['GD'] <= gd_high)]
scenarios['medium'] = {
    'name': 'Medium Depth (' + f'{gd_low:.1f}m < GD <= {gd_high:.1f}m)',
    'description': 'Medium depth, typical conditions',
    'GD_range': f'{gd_low:.1f}m - {gd_high:.1f}m',
    'context': make_context(medium),
}

# Scenario 3: Deep (high GD)
deep = df[df['GD'] > gd_high]
scenarios['deep'] = {
    'name': 'Deep Formation (GD > ' + f'{gd_high:.1f}m)',
    'description': 'High depth, harder rock',
    'GD_range': f'> {gd_high:.1f}m',
    'context': make_context(deep),
}

for name, sc in scenarios.items():
    print(f"  {name}: {sc['name']}")
    for k, v in sc['context'].items():
        print(f"    {k}: {v:.3f}")

# ========================
# 3. Define SHAP-guided rules
# ========================
print("\nGenerating SHAP-guided rules...")

# Extract favorable/unfavorable intervals from SHAP dependence analysis
# Based on correlation and SHAP patterns from Stage 3
shap_rules = {
    'importance_ranking': [
        ('GP', 0.0411),    # Rank 1: Grouting Pressure
        ('WCR', 0.0316),   # Rank 2: Water-Cement Ratio (non-linear!)
        ('GD', 0.0086),    # Rank 3: Geological Age
        ('wv_avg_power', 0.0056),  # Rank 4: Wave velocity energy
        ('wv_mean', 0.0044),       # Rank 5: Wave velocity mean
        ('DS', 0.0039),    # Rank 6: Drilling spacing
    ],

    # Favorable intervals (where SHAP > 0, predicting Qualified)
    # Derived from SHAP dependence + engineering knowledge
    'favorable_intervals': {
        'WCR': [0.6, 1.2],          # Low WCR → better grout quality
        'GP': [0.5, 2.0],           # Moderate pressure → better penetration
        'time': [5.0, 20.0],        # Adequate time for grout to set
        'UIV': [100.0, 800.0],      # Moderate injection volume
    },

    # Unfavorable intervals (where SHAP < 0, predicting Unqualified)
    'unfavorable_intervals': {
        'WCR': [1.5, 3.0],          # High WCR → weak grout, poor quality
        'GP': [2.5, 3.5],           # Excessive pressure → grout loss
        'time': [1.0, 5.0],         # Too short → insufficient penetration
        'UIV': [1200.0, 1700.0],    # Excessive injection → waste
    },

    # Key interactions (from SHAP interaction analysis)
    'key_interactions': [
        ['GP', 'WCR'],      # Pressure-WCR interaction: moderate pressure + low WCR = best
        ['GP', 'GD'],       # Pressure-geology interaction: depth-dependent optimal pressure
        ['UIV', 'time'],    # Volume-time interaction: large volume needs more time
        ['WCR', 'GD'],      # WCR-geology interaction: different optimal WCR by rock type
    ],

    # Physics consistency constraints
    'physics_consistency': {
        'GP': 'non_monotonic_threshold',    # Too high pressure causes grout loss
        'WCR': 'non_monotonic_optimal',     # Optimal around 0.8-1.0
        'UIV': 'positive_monotonic',         # More grout = more effect (up to saturation)
        'time': 'positive_monotonic',       # Longer time = better penetration
        'GD': 'negative_correlated',         # Deeper = harder rock = less penetration
        'DS': 'negative_correlated',         # Wider spacing = less overlap = lower effect
    },

    # SHAP importance weights for weighted mutation (normalized)
    'mutation_weights': {
        'GP': 1.0000,       # Normalized: GP is reference (1.0)
        'WCR': 0.7695,      # 0.0316 / 0.0411
        'GD': 0.2096,       # 0.0086 / 0.0411
        'wv_avg_power': 0.1364,  # 0.0056 / 0.0411
        'wv_mean': 0.1071,       # 0.0044 / 0.0411
        'DS': 0.0950,            # 0.0039 / 0.0411
        'wv_range': 0.0801,      # 0.0033 / 0.0411
        'wv_std': 0.0755,        # 0.0031 / 0.0411
        'wv_max_power': 0.0658,  # 0.0027 / 0.0411
        'wv_power_entropy': 0.0585,  # 0.0024 / 0.0411
        'LGS': 0.0553,           # 0.0023 / 0.0411
        'GHS': 0.0525,           # 0.0022 / 0.0411
        'UIV': 0.0517,           # 0.0021 / 0.0411
        'wv_dominant_freq': 0.0268,  # 0.0011 / 0.0411
        'time': 0.0461,          # 0.0019 / 0.0411
    },

    # Source: Stage 3 SHAP analysis
    'source': 'exp02_shap_interpretation.py',
    'model': 'GBM surrogate for TabPFN (5-fold)',
    'note': 'WCR has high SHAP but zero permutation importance - non-linear effect only captured by SHAP'
}

# ========================
# 4. Define objective functions
# ========================
print("\nDefining objective functions...")

def calc_effect_delta_WP(X_df):
    """f1: max delta_WP改善量 (Lu)"""
    # Will be predicted by GBM regressor surrogate
    return X_df

def calc_cost_proxy(X_df):
    """f2: min cost_proxy = UIV*50 + early_strength_agent*30 + 2000 (CNY/m)"""
    uiv = X_df['UIV'].values
    ea = X_df['early_strength_agent'].values
    return uiv * 50.0 + ea * 30.0 + 2000.0

def calc_total_time(X_df):
    """f3: min total_time = time * (1 - ea_norm * 0.25)"""
    t = X_df['time'].values
    ea = X_df['early_strength_agent'].values
    ea_min, ea_max = 0.3, 8.5
    ea_norm = (ea - ea_min) / (ea_max - ea_min)
    return t * (1.0 - ea_norm * 0.25)

# ========================
# 5. Define constraints
# ========================
print("\nDefining constraints...")

# Critical pressure from in-situ stress (approximate, based on rock mechanics)
# GP_critical = depth * 0.025 MPa/m (lithostatic gradient)
GP_CRITICAL_MULTIPLIER = 0.025  # MPa/m

def constraint_g1_qual_prob(X_df, classifier):
    """g1: P(qualified|x,c)_LCB >= 0.90"""
    probs = classifier.predict_proba(X_df)[:, 1]
    n = len(probs)
    z = 1.645  # 95% CI
    lcb = probs - z * np.sqrt(probs * (1 - probs) / n)
    lcb = np.clip(lcb, 0.0, 1.0)
    return 0.90 - lcb  # constraint satisfied when <= 0

def constraint_g2_gp_pressure(GP_values, GD_values):
    """g2: GP <= GP_critical = GD * 0.025"""
    gp_critical = GD_values * GP_CRITICAL_MULTIPLIER
    return GP_values - gp_critical  # constraint satisfied when <= 0

def constraint_g3_wcr_bounds(X_df):
    """g3: WCR within physical bounds [0.5, 4.0]"""
    wcr = X_df['WCR'].values
    return np.maximum(wcr - 4.0, 0.5 - wcr)  # violation when > 0

def constraint_g4_uiv_bounds(X_df):
    """g4: UIV within bounds"""
    uiv = X_df['UIV'].values
    return np.maximum(uiv - 1662.0, 56.0 - uiv)

def constraint_g5_time_bounds(X_df):
    """g5: time within bounds"""
    t = X_df['time'].values
    return np.maximum(t - 22.21, 1.17 - t)

def constraint_g6_cubic_law(X_df):
    """g6: soft constraint - cubic law consistency deviation <= 50%"""
    # cubic_law: hydraulic conductivity proportional to (GP * time)^(1/3)
    gp = X_df['GP'].values
    t = X_df['time'].values
    delta_wp = X_df['delta_WP'].values if 'delta_WP' in X_df.columns else np.zeros(len(gp))

    # Simplified cubic law proxy: predicted ∝ (GP * time)^(1/3)
    cubic_proxy = np.power(np.maximum(gp * t, 0.01), 1.0/3.0)
    cubic_proxy_norm = cubic_proxy / (cubic_proxy.max() + 1e-6)

    # Relative deviation
    if delta_wp.std() > 0:
        delta_norm = delta_wp / (delta_wp.max() + 1e-6)
        deviation = np.abs(cubic_proxy_norm - delta_norm)
    else:
        deviation = np.abs(cubic_proxy_norm - 0.5)

    return deviation - 0.5  # constraint satisfied when <= 0

# ========================
# 6. Assemble full problem definition
# ========================
problem_def = {
    'version': '1.0',
    'created': '2026-05-11',
    'script': 'exp03_pis_cmoo_problem.py',

    # Decision variables
    'decision_variables': {**DECISION_VARS, **SYNTHETIC_DECISION_VARS},

    # Fixed context variables
    'fixed_context': {**FIXED_CONTEXT_VARS, **SYNTHETIC_CONTEXT},

    # Optimization scenarios
    'scenarios': {
        sname: {
            'name': sc['name'],
            'description': sc['description'],
            'GD_range': sc['GD_range'],
            'context': sc['context'],
        }
        for sname, sc in scenarios.items()
    },

    # Objective functions
    'objectives': {
        'f1_effect': {
            'name': 'effect_delta_WP',
            'description': 'Permeability reduction (Lu), larger is better',
            'direction': 'maximize',
            'unit': 'Lu',
            'model': 'GBM_regressor_surrogate',
            'model_file': 'gbm_regressor_surrogate.pkl',
        },
        'f2_cost': {
            'name': 'cost_proxy',
            'description': 'Total grouting cost (CNY/m)',
            'direction': 'minimize',
            'unit': 'CNY/m',
            'formula': 'UIV*50 + early_strength_agent*30 + 2000',
        },
        'f3_time': {
            'name': 'total_time',
            'description': 'Total grouting time (h)',
            'direction': 'minimize',
            'unit': 'h',
            'formula': 'time * (1 - (early_strength_agent-0.3)/(8.5-0.3) * 0.25)',
        },
    },

    # Priority order: effect > cost > time
    'objective_priority': ['f1_effect', 'f2_cost', 'f3_time'],

    # Constraints
    'constraints': {
        'g1_qual_prob': {
            'name': 'P(qualified|x,c)_LCB >= 0.90',
            'type': 'probabilistic',
            'model': 'TabPFN_classifier',
            'model_file': 'tabpfn_classifier_full.pkl',
            'threshold': 0.81,
            'description': 'Lower confidence bound of qualified probability >= 90%',
        },
        'g2_gp_pressure': {
            'name': 'GP <= GD * 0.025 MPa/m',
            'type': 'physical',
            'description': 'Grouting pressure must not exceed in-situ lithostatic stress',
        },
        'g3_wcr_bounds': {
            'name': '0.5 <= WCR <= 4.0',
            'type': 'physical',
            'description': 'Physical bounds for water-cement ratio',
        },
        'g4_uiv_bounds': {
            'name': '56 <= UIV <= 1662 L/m',
            'type': 'physical',
            'description': 'Physical bounds for unit injection volume',
        },
        'g5_time_bounds': {
            'name': '1.17 <= time <= 22.21 h',
            'type': 'physical',
            'description': 'Physical bounds for grouting time',
        },
        'g6_cubic_law': {
            'name': '|pred - cubic_law| / pred <= 50%',
            'type': 'soft_physics',
            'description': 'Deviation from cubic law <= 50% (soft constraint)',
        },
    },

    # SHAP-guided rules
    'shap_rules': shap_rules,

    # Algorithm settings
    'algorithm': {
        'name': 'PIS-CMOO (Physics-Informed SHAP-guided Constrained MOEA)',
        'optimizer': 'pymoo',
        'algorithm': 'NSGA3',
        'pop_size': 100,
        'n_generations': 200,
        'n_seeds': 5,
        'ref_point': [100.0, 100000.0, 50.0],  # [max_effect, max_cost, max_time]
    },

    # Key SHAP findings for PIS-CMOO integration
    'key_findings': {
        'top3_decision_vars': ['GP', 'WCR', 'time'],
        'top3_context_vars': ['GD', 'wv_avg_power', 'wv_mean'],
        'most_critical': {
            'GP': {'shap': 0.0411, 'note': 'Non-linear: moderate pressure optimal'},
            'WCR': {'shap': 0.0316, 'note': 'Non-linear: low WCR better, permutation=0 means only SHAP captures it'},
            'GD': {'shap': 0.0086, 'note': 'Negative correlation: deeper = harder rock = less effect'},
        },
        'engineering_insight': (
            'GP (Grouting Pressure) is the single most important controllable factor. '
            'WCR has strong non-linear effect (SHAP=0.0316 but permutation=0). '
            'Lower pressure + lower WCR = higher probability of qualified outcome. '
            'GD (Geological Age) is the most important fixed context, with older formations '
            'requiring adjusted parameters.'
        ),
    },
}

# ========================
# 7. Save outputs
# ========================
print("\nSaving problem definition...")

# Save as JSON
json_path = OUTPUT_DIR / "pis_cmoo_problem_def.json"
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(problem_def, f, indent=2, ensure_ascii=False, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else x)
print(f"  Problem definition: {json_path}")

# Save SHAP rules separately
shap_rules_path = OUTPUT_DIR / "shap_rules.json"
with open(shap_rules_path, 'w', encoding='utf-8') as f:
    json.dump(shap_rules, f, indent=2, ensure_ascii=False)
print(f"  SHAP rules: {shap_rules_path}")

# Save decision variable bounds as CSV
var_rows = []
for name, var in {**DECISION_VARS, **SYNTHETIC_DECISION_VARS}.items():
    var_rows.append({
        'Variable': name,
        'Description': var['desc'],
        'Unit': var['unit'],
        'Data_Min': var['data_min'],
        'Data_Max': var['data_max'],
        'Opt_Min': var.get('opt_min', var['data_min']),
        'Opt_Max': var.get('opt_max', var['data_max']),
        'SHAP_Rank': var.get('shap_rank', '-'),
        'SHAP_Val': var.get('shap_val', '-'),
        'Correlation': var.get('corr', '-'),
        'Monotonicity': var.get('monotonicity', 'unknown'),
    })
var_df = pd.DataFrame(var_rows)
var_csv_path = OUTPUT_DIR / "decision_variable_bounds.csv"
var_df.to_csv(var_csv_path, index=False)
print(f"  Variable bounds: {var_csv_path}")

# Save scenario contexts as CSV
sc_rows = []
for sname, sc in scenarios.items():
    row = {'Scenario': sname, 'Name': sc['name']}
    row.update({f'ctx_{k}': v for k, v in sc['context'].items()})
    sc_rows.append(row)
sc_df = pd.DataFrame(sc_rows)
sc_csv_path = OUTPUT_DIR / "scenario_contexts.csv"
sc_df.to_csv(sc_csv_path, index=False)
print(f"  Scenarios: {sc_csv_path}")

# ========================
# 8. Summary report
# ========================
print("\n" + "=" * 60)
print("Stage 4: PIS-CMOO Problem Definition Summary")
print("=" * 60)
print(f"\nDecision variables ({len(DECISION_VARS) + len(SYNTHETIC_DECISION_VARS)}):")
for name, var in {**DECISION_VARS, **SYNTHETIC_DECISION_VARS}.items():
    rank_str = f"SHAP#{var.get('shap_rank', '-')}" if var.get('shap_rank') else "SHAP?-"
    print(f"  {name:25s} [{var['opt_min']:.2f}, {var['opt_max']:.2f}] {var['unit']:8s} rank={rank_str}")

print(f"\nFixed context variables ({len(FIXED_CONTEXT_VARS) + len(SYNTHETIC_CONTEXT)}):")
for name in list(FIXED_CONTEXT_VARS.keys()) + list(SYNTHETIC_CONTEXT.keys()):
    v = {**FIXED_CONTEXT_VARS, **SYNTHETIC_CONTEXT}.get(name, {})
    print(f"  {name:25s} median={v.get('mean', 0):.3f} range=[{v.get('min', 0):.2f}, {v.get('max', 0):.2f}]")

print(f"\nObjectives:")
print("  f1: max effect_delta_WP (GBM surrogate)")
print("  f2: min cost_proxy = UIV*50 + ea*30 + 2000")
print("  f3: min total_time = time * (1 - ea_norm*0.25)")

print(f"\nConstraints:")
print("  g1: P(qualified)_LCB >= 0.90 (probabilistic)")
print("  g2: GP <= GD * 0.025 MPa/m (physical)")
print("  g3: 0.5 <= WCR <= 4.0 (physical)")
print("  g4: 56 <= UIV <= 1662 (physical)")
print("  g5: 1.17 <= time <= 22.21 (physical)")
print("  g6: |pred - cubic_law| / pred <= 50% (soft physics)")

print(f"\nOptimization scenarios (3 geological contexts):")
for sname, sc in scenarios.items():
    print(f"  {sname}: {sc['name']}")

print(f"\nSHAP-guided rules:")
print("  Favorable intervals: WCR=[0.6,1.2], GP=[0.5,2.0], time=[5,20], UIV=[100,800]")
print("  Unfavorable intervals: WCR=[1.5,3.0], GP=[2.5,3.5], UIV=[1200,1700]")
print("  Key interactions: GP-WCR, GP-GD, UIV-time, WCR-GD")

print("\n" + "=" * 60)
print("Output files:")
print(f"  {json_path}")
print(f"  {shap_rules_path}")
print(f"  {var_csv_path}")
print(f"  {sc_csv_path}")
print("=" * 60)
print("\nStage 4 (Problem Definition) complete!")
print("Next: Stage 5 - PIS-CMOO algorithm implementation")
