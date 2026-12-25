# -*- coding: utf-8 -*-
"""
4_reanalysis.py   (formerly reanalysis.py; v4 -- pipeline step 4, now including the
                   round-3 revision extras formerly in the separate 5_revision_extras.py,
                   so that the whole re-analysis lives in one script)
============================
FILE CHECK: v2.6 (2026-12-25). This line (line 7) must start with "FILE CHECK".
If python throws a SyntaxError mentioning non-English text near the top, you are running a
stale copy -- replace it with this file.
CHANGELOG v2.6 (additions only; every number of v2.5 is unchanged by a normal run):
  (1) NEW BLOCK 13, BORROWING VERSUS LOCAL CALIBRATION: how many local specimens of a new system are
      needed before a model borrowed from the other systems stops helping. It reuses block 3b's
      eligibility rule, harmonised stress basis and censored (Tobit) fit, so the "borrowed" row
      reproduces the block-3b transfer RMSE of each held-out system. Four strategies per k:
      borrowed (k = 0), level shift, shrinkage (empirical-Bayes update of all three coefficients),
      local only. Local and shrinkage fits use failures only. Results ->
      Results/reanalysis_borrow_vs_local.csv, Figures/fig_borrow_vs_local.*. Skip with --skip-borrow.
  (2) Results/reanalysis_stress_rule.csv lists the systems the stress-design rule drops, with the
      reason and the thresholds, so the paper can report them without copying from the console.
  (3) --selftest gains three checks for the shrinkage update and the centring used by block 13.
  (4) Figure fix for block 13: the figure uses the file's constrained layout, so the extra tight_layout()
      call is removed (it raised a UserWarning and clipped the y-axis label); shorter y label, legend
      placed below the panels. New flag --borrow-only: reload the data, run block 13 alone, rewrite
      Results/reanalysis_borrow_vs_local.csv and the figure (all other outputs are left untouched).
CHANGELOG v2.5 (corrections to v2.4; all downstream numbers are recomputed by a normal run):
  (1) STRESS-DESIGN RULE: distinct stress levels are now counted with a 2 % clustering tolerance
      (STRESS_LEVEL_TOL). v2.4 rounded to 3 decimals, so Xu2013 (117.00 vs 116.98 MPa ...) counted
      as "6 levels"; it now counts as 2. The thresholds (3 levels, span 1.15) are declared design
      requirements that were fixed AFTER Xu2013 was seen: state this in the paper, and use
      --no-stress-rule to reproduce the run without the rule (sensitivity). Each dropped system is
      listed once.
  (2) NESTED LOGO: the inner model selection now uses an inner LOGO over the training groups
      (inner LOO only when fewer than MIN_GROUPS_LOGO training groups remain). v2.4 selected with an
      inner LOO, which ignores the group structure and favours over-flexible models (Lan2018:
      plain LOGO 0.118 vs nested 0.357). The old inner-LOO variant is still reported
      (nested_logo_rmse_innerLOO / selection_gap_innerLOO) so the two can be compared.
  (3) SYSTEM-LEVEL SUMMARY: systems without an evaluable LOGO result (e.g. Wang2020, 2 groups) are no
      longer counted as "NO": they are listed as n/a and left out of the denominator.
CHANGELOG v2.4: three reviewer-hardening changes (all downstream numbers change):
  (1) STRESS-DESIGN RULE (in load_rows, uniform over every fitting block): a dataset-steel
      system is only fitted when its stress design can identify an S-N slope -- at least
      MIN_STRESS_LEVELS distinct stress levels and a max/min span of MIN_STRESS_SPAN within
      one stress definition. Motivation: Xu2013 has 22/23 rows at ~117 MPa (span 1.06) -- its
      slope is not identifiable, the LOGO RMSE explodes (4.7-6.9) and the ratio-based verdicts
      become meaningless. Failing systems are skipped with a printed reason; the provenance /
      duplication audit still reads the raw data (include_all=True bypasses the rule).
  (2) SYSTEM-LEVEL REPLICATION SUMMARY: the counting unit is now the dataset-steel system, not
      the (dataset, steel, metric) row -- steels fitted with two metrics were counted twice
      before. The matrix CSV gains claim='system_summary' rows.
  (3) NESTED LOGO (reanalysis_models.csv, columns nested_logo_rmse / selection_gap): within
      each outer LOGO fold the model is re-selected by the same parsimony rule on the INNER
      LOO of the training folds only, then predicts the held-out group. The gap between the
      plain LOGO RMSE of the globally chosen model and the nested RMSE quantifies the
      selection optimism of picking the best model on the same folds it is reported on.
CHANGELOG v2.3: PIT_GEOMETRY filled from the source papers (Jiang2018 D=7, Li2021 D=5,
Miyachi2023 D=7, Wang2020 D=7 with the notch-width option); Route B accepts an optional
notch mouth width (width_2c_mm) and uses the projected half-ellipse defect area when given;
GEOMETRY_CLASS completed for the four systems that were missing (Miyachi2023, Xue2020 = wire,
Jiang2023, LiQi2023 = weld). Works with the updated data file that now carries the Wang2020
notch-geometry series (Tables 5-7 of Appl. Sci. 10:2293) as m_pit_depth_pct records.

Config-driven, dataset-agnostic reanalysis of corrosion-fatigue S-N data (all real data, not synthetic).

What it does:
  0. Data verification summary + PROVENANCE CHECK (detects duplicated / rescaled data) and the
     duplication evidence table (side-by-side rows for the supplement).
  1. Fits 5 model families for every (dataset, steel, corrosion metric); LOO and
     leave-one-corrosion-group-out (LOGO) CV with percentile bootstrap 95% CIs; slope coefficients
     with t-based 95% CIs; the selection rule is stated in advance. Runouts = censored (Tobit).
  2. Checks the published equations (PRINTED_EQUATIONS) against the data.
  3. Cross-grade: pooled/normalised/transfer across steels sharing the same (stress_def, R); with
     --harmonise, a common Goodman basis allows cross-material pairs (only when the S/f_u ranges overlap).
  3b. STUDY-TO-STUDY TRANSFER: leave-one-study-out on the harmonised basis -- fit on all studies but
     one, predict the held-out study; quantifies the study-to-study transfer gap with bootstrap CIs.
  4. BASE-METAL block: f_u vs f_y normalisation on the corrosion-free (rho=0) steels
     (leave-one-steel-out).
  5. DUPLICATION AUDIT: cleaned vs uncleaned pooled fits for the duplication-flagged pairs -- how much
     do near-duplicate / rescaled copies inflate the apparent precision (Kapoor-Narayanan style check).
  6. SCARCE-DATA LEARNING CURVE on real records: stratified real-record subsampling + refit +
     evaluation on the held-out complement (no synthetic sampling involved).
  7. Sensitivity: note-coded / exclude_reason / ambiguous-N / lower-branch / runout exclusions --
     how much the results change.
  8. REPLICATION MATRIX: whether claims (i)(ii)(v) hold on every dataset, in one table.
  9. ROUND-3 REVISION EXTRAS (formerly the separate 5_revision_extras.py, merged here so the
     whole pipeline lives in the four numbered scripts): matched study-vs-series transfer
     ratios, series-stratified and joint-fold duplication audits, the three readings of the
     ambiguous "750,97" record, and the 29-specimen aggregate of the refitted law
     -> Results/revision_extras.csv.
  10. SCATTER VS CORROSION: heteroscedasticity test -- is the residual scatter sigma constant
      (the assumption of every fit above) or does it grow with the corrosion level? One-parameter
      variance laws (linear and log-linear in the metric) fitted by censored MLE, nested
      likelihood-ratio test (Wilks 1938) + AIC (Akaike 1974), per-group sigmas with a Spearman
      trend test and a bootstrap CI on the variance parameter -> Results/reanalysis_scatter.csv.
  11. STRENGTH/GEOMETRY DECOMPOSITION: cross-steel meta-analysis of the fitted systems -- does
      the corrosion benefit order with tensile strength f_u, specimen geometry (wire/plate/weld)
      or the corrosion measure? Spearman correlations with leave-one-steel-out stability and
      geometry-class medians -> Results/reanalysis_strength_geometry.csv.
  12. PIT-DEFECT PILOT: converts each steel's measured life knock-down into the equivalent defect
      size it implies, via two cited routes (Murakami sqrt-area; El Haddad/Kitagawa-Takahashi
      threshold), with every literature constant swept over its published range (no single guessed
      constant) -> Results/reanalysis_pit_pilot.csv. Forward prediction for the pit-metric steels
      becomes available once their specimen geometry is filled into PIT_GEOMETRY from the source
      papers (the code never guesses these values).
  13. BORROWING VERSUS LOCAL CALIBRATION (v2.6): leave-one-system-out; k random specimens of the
      held-out system update the model borrowed from the other systems (level shift, shrinkage,
      or a local-only fit); error on the remaining specimens, median and 90th percentile over
      random draws -> Results/reanalysis_borrow_vs_local.csv.

Run:
    python 4_reanalysis.py                     # full analysis (CSV -> Results/, figures -> Figures/)
    python 4_reanalysis.py --harmonise         # + cross-material pairs
    python 4_reanalysis.py --skip-extras2      # skip blocks 10-12 (scatter / decomposition / pit pilot)
    python 4_reanalysis.py --skip-borrow       # skip block 13 (borrowing versus local calibration)
    python 4_reanalysis.py --borrow-only       # run ONLY block 13 (and rewrite its CSV and figure)
    python 4_reanalysis.py --no-stress-rule    # sensitivity: run without the v2.4/v2.5 stress-design rule
    python 4_reanalysis.py --selftest          # verify the code itself (Tobit, Goodman, LOO)
    python reanalysis.py --data my.csv --include-all --include-low-branch --drop-runouts --no-figs

Figure outputs:
    Figures/fig1_sn_fits.*, Figures/fig2_logo_pred_vs_obs.*   (pipeline figures, all systems)
    Figures/fig_sn_fits.*, Figures/fig_logo_pred_obs.*        (summary set, 9 systems)
    (fig_fem_verification from 1_fem_pipeline.py; fig_prior_robustness / fig_real_validation
     from 3_train_models.py)

Data file: corrosion_fatigue_data.xlsx (read directly from the 'Data' sheet -- no need to build a CSV;
needs: pip install openpyxl)
or .csv (UTF-8 / Excel 'CSV UTF-8' / comma or semicolon -- all supported).

DATA SCHEMA (a new dataset = new entries; the code does not need changes):
    dataset, steel, group, specimen, n_rep, S, stress_def, R, N, runout, f_u, f_y, f_u_goodman,
    m_<name> ... (corrosion metric, percent), branch, footnote, exclude_reason, source, note
  group: the LOGO unit (corrosion level); n_rep: number of specimens averaged in an entry (weight);
  stress_def: amplitude|range|max;
  runout=1: censored; branch='low': the lower branch of the S-N curve below the authors' knee --
  excluded by default, included with --include-low-branch; entries with a non-empty exclude_reason
  are excluded (included with --include-all).
NOTE limitations: (a) results for group-mean entries refer to "mean values"; (b) the Tobit interval is
approximate; (c) the Goodman conversion is an engineering estimate; (d) a single-line model is wrong for
a bilinear S-N curve -- hence the branch below the knee is separated.
"""
import csv
import math
import os
import sys
from collections import OrderedDict

import numpy as np

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')   # safe piping/redirect on Windows (non-ASCII symbols)
except Exception:
    pass

try:
    from scipy import stats as _st
except ImportError:
    _st = None
try:
    from scipy.optimize import minimize
    from scipy.special import log_ndtr
    HAVE_TOBIT = True
except ImportError:
    HAVE_TOBIT = False

# =====================================================================
# CONFIG
# =====================================================================
DATA_FILES = ['corrosion fatigue data.csv', 'corrosion fatigue data.xlsx',
              'corrosion_fatigue_data.csv', 'corrosion_fatigue_data.xlsx']   # order = priority (deterministic)
OUT_PREFIX = 'reanalysis'
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(_SCRIPT_DIR, 'Results')
FIGURES_DIR = os.path.join(_SCRIPT_DIR, 'Figures')


def _ensure_dirs():
    for d in (RESULTS_DIR, FIGURES_DIR):
        if not os.path.isdir(d):
            os.makedirs(d)


# ---------------------------------------------------------------------
# Figure-style and save helpers (previously in a separate figstyle.py -- now inlined here;
# the separate style file was dropped to keep the script self-contained)
# ---------------------------------------------------------------------
_RC_PIPELINE = {   # pipeline figures (fig1/fig2) -- exactly the earlier figstyle.py settings
    'font.size': 9.5,
    'axes.titlesize': 10,
    'axes.labelsize': 10,
    'axes.titlepad': 6,
    'legend.fontsize': 7.5,
    'legend.title_fontsize': 8,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'lines.linewidth': 1.4,
    'lines.markersize': 5,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
    'grid.alpha': 0.35,
    'legend.framealpha': 0.9,
    'legend.edgecolor': '0.8',
    'savefig.dpi': 300,
    'figure.constrained_layout.use': True,
    'axes.unicode_minus': False,
}
_RC_SUMMARY = {   # summary-figure style (same family as the pipeline figures)
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.4,
    'savefig.dpi': 300,
    'figure.constrained_layout.use': True,
    'axes.unicode_minus': False,
}


def _fig_style(summary=False):
    """Apply the figure style and return plt (idempotent). summary=True gives the
    summary-figure style (same family as the pipeline figures)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update(_RC_SUMMARY if summary else _RC_PIPELINE)
    _ensure_dirs()
    return plt


def _fig_save(fig, *names):
    """Save Figures/<name>.png (300 dpi) + Figures/<name>.pdf for each name."""
    out = []
    for name in names:
        for ext in ('.png', '.pdf'):
            p = os.path.join(FIGURES_DIR, name + ext)
            fig.savefig(p)
            out.append(p)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out


R_REF = 0.5                 # --harmonise basis: stress RANGE at R=0.5 (following Bai et al. 2021)

MODELS = ['none', 'parallel_lin', 'slope_lin', 'parallel_quad', 'full_quad']   # increasing complexity order

# v2.4 stress-design rule: the minimum stress design for an identifiable S-N slope. A system
# whose entries sit at essentially ONE stress level has no identifiable slope; its LOGO RMSE is
# then dominated by whatever slope the fit guesses (the Xu2013 case: 22/23 rows at ~117 MPa).
MIN_STRESS_LEVELS = 3          # distinct stress levels within one stress definition
MIN_STRESS_SPAN = 1.15         # max/min stress ratio within one stress definition
STRESS_LEVEL_TOL = 0.02        # v2.5: stresses within 2 % of a level's first value are the SAME level
STRESS_RULE_ON = True          # --no-stress-rule switches the rule off (sensitivity run)

# systems dropped by the stress-design rule (filled by load_rows, printed by data_summary)
_STRESS_DESIGN_DROPS = []
PARSIMONY_TOL = 1.05        # simplest model whose LOGO RMSE <= 1.05 x the best -- rule stated in advance
NORMALISERS = ['raw', 'f_u', 'f_y']
MIN_ROWS = 12
MIN_ROWS_BASE = 6
MIN_GROUPS_LOGO = 3
BASE_N_MAX = 2.0e6          # base-metal block: finite-life part only (N <= this); a single-line model is wrong on the fatigue-limit plateau
OVERLAP_MIN = 0.5           # --harmonise: pairs dropped when the S/f_u range overlap (relative to the smaller) is below this
DUP_N_TOL = 0.05            # provenance: tolerance on the relative difference in N
METRIC_KIND = {'m_rho_me': 'average', 'm_mass_loss': 'average', 'm_rho_A': 'local', 'm_pit_depth_pct': 'local'}

# ---- statistics configuration (stated in advance) ----
BOOT_N = 2000               # percentile bootstrap resamples for the LOGO RMSE / transfer CIs
BOOT_SEED = 20240           # fixed bootstrap seed (reproducibility)
Z95 = 1.959964              # two-sided 95% normal quantile (Wilson intervals)
SCARCE_FRACTIONS = (0.25, 0.5, 0.75)   # real-record learning-curve points (1.0 = full data = the LOGO reference)
SCARCE_SEEDS = 30           # subsample draws per fraction
DUP_MARKERS = ('near-duplicate', 'rescaling')   # exclude_reason markers of duplication-flagged rows
BORROW_METRIC = 'm_mass_loss'        # block 13: same measure and eligibility as block 3b
BORROW_NORM = 'raw'                 # block 13: same stress basis as the headline transfer table (harmonised range, R=0.5)
BORROW_KS = (1, 2, 3, 5, 8, 12)     # block 13: number of local specimens drawn from the held-out system
BORROW_DRAWS = 1000                 # block 13: random draws per (system, k)
BORROW_SEED = 20261                 # block 13: fixed seed (reproducibility)
BORROW_VSCALES = (0.25, 4.0)        # block 13 sensitivity: prior variances x0.25 and x4 (shrinkage only)
SLOPE_IDX = {'none': 1, 'parallel_lin': 2, 'slope_lin': 2, 'parallel_quad': 3, 'full_quad': 3}

PRINTED_EQUATIONS = [
    dict(dataset='Liu2021', steel='Q550E', metric='m_rho_A', A=(-0.0033, 0.2065, 17.216), m=(0.0015, 0.0975, 5.2662),
         source='Liu et al. 2021, Table 5/Eq.5 as printed (Q550E, quadratic)'),
    dict(dataset='Liu2021', steel='Q460D', metric='m_rho_A', A=(0.0, 0.1261, 22.692), m=(0.0, 0.0638, 7.9959),
         source='Liu et al. 2021, Table 5/Eq.4 as printed (Q460D, linear)'),
]

# ---- configuration of blocks 10-12 (references inside each block) ----
SCAT_BOOT_N = 300            # bootstrap resamples for the variance-parameter CI (block 10)
SCAT_BOOT_SEED = 20241       # fixed seed (reproducibility)
SCAT_MIN_N = 15              # minimum entries per system for the heteroscedastic MLE (block 10)
SCAT_MIN_GROUPS = 4          # minimum corrosion groups for the Spearman trend test (block 10)

# Geometry class of every system (provenance = the steel names themselves, checked against the
# source column of the data file: 'HSW*' series are high-strength bridge/cable WIRES; names
# containing '-weld' are WELDED joints; 'Q...-weld' likewise; the rest are machined PLATE
# specimens; Xu2013 'Q235-8mm' is an 8 mm Q235 plate). Nothing here is guessed: every entry is
# directly readable from the dataset/steel name in the registry.
GEOMETRY_CLASS = {
    ('Deng2022', 'HSW-Deng'): 'wire',
    ('Jiang2018', 'HSW-Jiang'): 'wire',
    ('Jiang2023', 'Q345QD-weld'): 'weld',   # geometry class from the steel name (same rule as above)
    ('Lan2018', 'HSW-Lan'): 'wire',
    ('Li2021', 'HSW-Li5'): 'wire',
    ('Liu2017', 'HSW-III'): 'wire',
    ('Miyachi2023', 'galv-wire-1570'): 'wire',   # galvanized bridge wire, D=7 mm (Miyachi 2023)
    ('Wang2020', 'HSW-Wang'): 'wire',
    ('Xue2020', 'HSW-Xue'): 'wire',         # HSW name = high-strength wire (near-dup of Jiang2018 per the registry)
    ('Yang2026', 'HSW-Yang'): 'wire',
    ('Gkatz2021', 'S355J2N-weld'): 'weld',
    ('Guo2021', 'Q690D-weld'): 'weld',
    ('Knysh2018', '15KhSND-weld'): 'weld',
    ('Knysh2023', '15KhSND-weld'): 'weld',
    ('Lemos2012', 'X65-weld'): 'weld',
    ('LiQi2023', 'Q690QE-weld'): 'weld',    # geometry class from the steel name (same rule as above)
    ('Shojai2023', 'S355ML-weld'): 'weld',
    ('Soape2012', 'A36-weld'): 'weld',
    ('Spyro2024', 'S700MC-weld'): 'weld',
    ('Su2023', 'EH36-weld'): 'weld',
    ('Weinert2021', 'S355J2N-weld'): 'weld',
    ('Zhao2015', 'U75V-weld'): 'weld',
    ('Liu2021', 'Q460D'): 'plate',
    ('Liu2021', 'Q550E'): 'plate',
    ('Xu2013', 'Q235-8mm'): 'plate',
    ('Zhou2024', 'Q420'): 'plate',
    ('Razmkhah2023', 'S235-8mm'): 'plate',
    ('Razmkhah2023', 'S235-10mm'): 'plate',
    ('Razmkhah2023', 'S235-12mm'): 'plate',
    ('Razmkhah2023', 'S235-15mm'): 'plate',
    ('Razmkhah2023', 'S235-20mm'): 'plate',
    ('Razmkhah2023', 'S355-10mm'): 'plate',
    ('Razmkhah2023', 'S460-10mm'): 'plate',   # duplication-flagged (excluded from the default fits)
    ('Razmkhah2023', 'S690-10mm'): 'plate',   # duplication-flagged (excluded from the default fits)
}

# --- Block 12: literature constants. Every constant is swept over its published range; no single
# guessed value is used anywhere. Full citations in the block-12 header comment. ---
MURAKAMI_C_SURFACE = 1.43          # Murakami (2002) surface-defect coefficient (internal = 1.56, unused here)
FL_UTS_RATIO_SWEEP = (0.45, 0.50)  # defect-free fatigue limit sigma_w0 = gamma * f_u, wrought steels ~0.4-0.5 f_u
KTH_SWEEP_MPA = (2.5, 4.0, 6.0)    # fatigue threshold range of ferritic steels, MPa*sqrt(m), ~2.2-6.0
HV_CONV_SWEEP = (3.0, 3.2, 3.4)    # UTS[MPa] = conv * HV[kgf/mm2], empirical steel conversions
# Forward (route B) pit geometry: read from the source papers (never guessed). Each entry enables
# the Murakami forward prediction in block 12 for that system. diameter_mm = wire diameter;
# width_2c_mm (optional) = full mouth width of the depth-defining notch/pit series -> the defect
# area becomes the projected half-ellipse (pi/2)*a*c with c = width_2c_mm/2 (Murakami's area
# definition: projection onto the plane normal to the stress; a hemispherical pit a=c=r
# reproduces the default). Without width_2c_mm the code keeps the hemispherical-pit /
# half-penny-crack default area (pi/2)*a^2.
# Sources (every value read directly from the papers; where a paper does not restate its wire
# diameter it is cross-checked via Bai et al. 2021, Struct. Infrastruct. Eng., Table 1):
PIT_GEOMETRY = {
    ('Jiang2018', 'HSW-Jiang'): dict(diameter_mm=7.0,
                                     basis='pit depth, % of wire diameter D=7 mm '
                                           '(Jiang, Wu, Jiang 2018, CBM 187:681-690; D=7 cross-checked '
                                           'via Bai et al. 2021 SIE Table 1)'),
    ('Li2021', 'HSW-Li5'): dict(diameter_mm=5.0,
                                basis='prefabricated pit depth, % of wire diameter D=5 mm '
                                      '(Li, Miao, Feng, Wei 2021, JCSR 176:106375, sec. 2.1 and Fig 10; '
                                      'NOTE: the paper reports no tensile strength, so f_u is missing '
                                      'in the data file and block 12 skips this steel until f_u is '
                                      'supplied from another source -- do not guess it)'),
    ('Miyachi2023', 'galv-wire-1570'): dict(diameter_mm=7.0,
                                            basis='max pit depth, % of wire diameter D=7 mm '
                                                  '(Miyachi 2023, Bridge Structures 19:79; galvanized '
                                                  '1570-grade wire)'),
    ('Wang2020', 'HSW-Wang'): dict(diameter_mm=7.0, width_2c_mm=4.0,
                                   basis='machine-cut semi-ellipsoidal notch depth, % of D=7 mm '
                                         '(Wang, Zhang, Zheng 2020, Appl. Sci. 10(7):2293, Tables 5-6; '
                                         'width_2c_mm=4 mm is the depth-series width; the width series '
                                         '2c=3-7 mm enters the fits separately)'),
}
# NOT included -- no pit-depth records in the data file (mass-loss / roughness metrics only):
# Deng2022 (eta + Ra only), Lan2018, Liu2017, Xue2020, Yang2026 (scanned pits, eta only).
# If the Wang2020 notch-series rows are ever reverted in the data file, remove its entry here
# (Route B would skip it with a printed reason anyway).


# =====================================================================
# Data
# =====================================================================
def wilson_ci(k, n, z=Z95):
    """Wilson score interval for a binomial proportion (two-sided, alpha = 0.05); returns fractions."""
    if n <= 0:
        return float('nan'), float('nan')
    p = float(k) / n
    d = 1.0 + z * z / n
    c = p + z * z / (2.0 * n)
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return ((c - h) / d, (c + h) / d)


def bootstrap_rmse_ci(errs, n_boot=BOOT_N, seed=BOOT_SEED):
    """Percentile bootstrap CI of the (unweighted) RMSE from held-out errors -- the same estimator
    as the LOGO RMSE, so the CI is directly comparable (two-sided, alpha = 0.05)."""
    errs = np.asarray(errs, float)
    errs = errs[errs == errs]
    if len(errs) == 0:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(errs), (n_boot, len(errs)))
    vals = np.sqrt((errs[idx] ** 2).mean(axis=1))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _is_dup_reason(txt):
    t = (txt or '').strip().lower()
    return any(m in t for m in DUP_MARKERS)


def _f(v):
    try:
        if isinstance(v, str):
            v = v.replace(',', '').replace('\u00a0', '').strip()
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def _pos(v):
    return 1.0 if (v != v or v <= 0) else v


_KNOWN = ['dataset', 'steel', 'group', 'specimen', 'n_rep', 'S', 'stress_def', 'R', 'N', 'runout', 'f_u', 'f_y',
          'f_u_goodman', 'branch', 'footnote', 'exclude_reason', 'source', 'note']
_KNOWN_LC = {k.lower(): k for k in _KNOWN}
_TABLE_CACHE = {}


def _canon(h):
    """Clean the header: strip BOM/whitespace; ignore letter case (names like m_rho_A stay intact)"""
    h = str(h).replace('\ufeff', '').strip()
    lc = h.lower()
    if lc in _KNOWN_LC:
        return _KNOWN_LC[lc]
    if lc.startswith('m_'):
        return 'm_' + h[2:]
    return h


def _cell(v):
    if v is None:
        return ''
    if isinstance(v, bool):
        return '1' if v else '0'
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(int(v)) if (v == int(v) and abs(v) < 1e15) else repr(v)
    return str(v)


def read_table(path):
    """Read a .xlsx (directly the 'Data' sheet) or a .csv (UTF-8/BOM/cp1252; comma/semicolon/tab); returns (header, rows)"""
    if not os.path.exists(path):
        raise SystemExit("'%s' not found -- put the file in the script folder or pass --data <file>." % path)
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key in _TABLE_CACHE:
        return _TABLE_CACHE[key]
    ext = os.path.splitext(path)[1].lower()
    rows = []
    if ext in ('.xlsx', '.xlsm'):
        try:
            from openpyxl import load_workbook
        except ImportError:
            raise SystemExit("reading xlsx needs openpyxl:  pip install openpyxl   (or save the 'Data' sheet as CSV UTF-8 in Excel)")
        wb = load_workbook(path, read_only=True, data_only=True)
        names = wb.sheetnames
        ws = None
        for n in [x for x in names if x.lower() == 'data'] + names:
            first = next(wb[n].iter_rows(min_row=1, max_row=1, values_only=True), None)
            if first and any(_canon(c) == 'dataset' for c in first if c is not None):
                ws = wb[n]
                break
        if ws is None:
            raise SystemExit("no sheet with a 'dataset' header in the xlsx (sheets: %s). The 'Data' sheet is required." % names)
        it = ws.iter_rows(values_only=True)
        header = [_canon(c) if c is not None else '' for c in next(it)]
        for r in it:
            d = {h: _cell(v) for h, v in zip(header, r) if h}
            if d.get('dataset', '').strip():
                rows.append(d)
        header = [h for h in header if h]
    else:
        raw = open(path, 'rb').read()
        try:
            text = raw.decode('utf-8-sig')
        except UnicodeDecodeError:
            text = raw.decode('cp1252', errors='replace')
        lines = text.splitlines()
        if not lines:
            raise SystemExit("'%s' is empty." % path)
        delim = max([',', ';', '\t'], key=lambda d: lines[0].count(d))
        rd = csv.reader(lines, delimiter=delim)
        header = [_canon(c) for c in next(rd)]
        for rec in rd:
            d = {h: (rec[i].strip() if i < len(rec) else '') for i, h in enumerate(header) if h}
            if d.get('dataset', '').strip():
                rows.append(d)
    _TABLE_CACHE[key] = (header, rows)
    return header, rows


def to_range_at_R(S, stress_def, R, su, R_ref=R_REF):
    """Any (stress_def, R) -> equivalent stress RANGE at R_ref (Goodman, sigma_u = su)."""
    if stress_def == 'amplitude':
        sa = S
    elif stress_def == 'range':
        sa = S / 2.0
    elif stress_def == 'max':
        sa = S * (1.0 - R) / 2.0
    else:
        return float('nan')
    if not (su > 0) or math.isnan(R):
        return float('nan')
    sm = sa * (1.0 + R) / (1.0 - R)
    if sm >= su:
        return float('nan')
    sar = sa / (1.0 - sm / su)
    k = (1.0 + R_ref) / (1.0 - R_ref)
    return 2.0 * sar / (1.0 + k * sar / su)


def stress_design_check(rs):
    """v2.5 rule: an S-N fit (and every CV that evaluates it) needs a stress design that can
    identify a slope. The check runs per (stress definition) group of the system and passes if
    the BEST group has enough distinct levels (stresses closer than STRESS_LEVEL_TOL count as one
    level) and enough span. Returns (ok, reason). The thresholds were fixed after seeing Xu2013."""
    best_levels, best_span = 0, 0.0
    by_sd = {}
    for r in rs:
        by_sd.setdefault(r['stress_def'], []).append(r['S'])
    for ss in by_sd.values():
        vals = sorted(ss)
        levels = []
        for v in vals:
            if not levels or v > levels[-1] * (1.0 + STRESS_LEVEL_TOL):
                levels.append(v)
        best_levels = max(best_levels, len(levels))
        if len(vals) >= 2 and vals[0] > 0:
            best_span = max(best_span, vals[-1] / vals[0])
    if best_levels < MIN_STRESS_LEVELS or best_span < MIN_STRESS_SPAN:
        return False, ("only %d distinct stress level(s) (2%% clustering), span %.2f (need >= %d levels, span >= %.2f)"
                       % (best_levels, best_span, MIN_STRESS_LEVELS, MIN_STRESS_SPAN))
    return True, ''


def load_rows(path, include_all=False, exclude_fn=(), drop_runouts=False, include_low_branch=False,
              restore_dup=False, include_ambiguous=False):
    header, table = read_table(path)
    mcols = [c for c in header if c.startswith('m_')]
    miss = [c for c in ['dataset', 'steel', 'group', 'n_rep', 'S', 'stress_def', 'R', 'N'] if c not in header]
    if miss:
        raise SystemExit("required columns missing from the data file: %s\n  header found: %s\n  (file: %s)" % (miss, header[:12], path))
    if True:
        rows, skipped = [], OrderedDict()
        for raw in table:
            def skip(why):
                skipped[why] = skipped.get(why, 0) + 1
            why_e = (raw.get('exclude_reason') or '').strip()
            # two targeted restorations (used by the dedicated audit sections):
            if why_e and restore_dup and _is_dup_reason(why_e):
                why_e = ''                                  # duplication-flagged rows enter as if clean
            if why_e and include_ambiguous and why_e.startswith('ambiguous'):
                raw = dict(raw, runout='1')                 # ambiguous N: kept as a censored lower bound
                why_e = ''
            if why_e and not include_all:
                skip('exclude_reason'); continue
            if (raw.get('branch') or '').strip() == 'low' and not include_low_branch:
                skip('lower branch (below the knee)'); continue
            is_ro = str(raw.get('runout') or '0').strip().lower() in ('1', 'true', 'yes', 'y')
            if is_ro and (drop_runouts or not HAVE_TOBIT):
                skip('runout (dropped)'); continue
            if (raw.get('footnote') or '').strip() in exclude_fn:
                skip('footnote %s' % raw['footnote'].strip()); continue
            N, S = _f(raw['N']), _f(raw['S'])
            if not (N > 0 and S > 0):
                skip('N or S missing'); continue
            f_u = _f(raw.get('f_u'))
            su = _f(raw.get('f_u_goodman'))
            su = f_u if math.isnan(su) else su
            sd, R = raw['stress_def'], _f(raw['R'])
            rows.append(dict(dataset=raw['dataset'], steel=raw['steel'], group=raw['group'], specimen=raw.get('specimen', ''),
                             n_rep=_pos(_f(raw['n_rep'])), S=S, S_h=to_range_at_R(S, sd, R, su), stress_def=sd, R=R, N=N,
                             cens=is_ro, f_u=f_u, f_y=_f(raw.get('f_y')), footnote=(raw.get('footnote') or '').strip(),
                             branch=(raw.get('branch') or '').strip(), m={c: _f(raw[c]) for c in mcols}))
    if (not include_all) and STRESS_RULE_ON:
        # v2.4 stress-design rule: drop whole dataset-steel systems whose stress design cannot
        # identify an S-N slope. The dropped systems are reported in the data summary; the
        # provenance/duplication audit (include_all=True) still sees the raw data.
        by_sys = OrderedDict()
        for r in rows:
            by_sys.setdefault((r['dataset'], r['steel']), []).append(r)
        kept = []
        for (ds, st), rs in sorted(by_sys.items()):
            ok, why = stress_design_check(rs)
            if ok:
                kept.extend(rs)
            else:
                if not any(d[0] == ds and d[1] == st for d in _STRESS_DESIGN_DROPS):
                    _STRESS_DESIGN_DROPS.append((ds, st, len(rs), why))
                skipped['stress design too narrow'] = skipped.get('stress design too narrow', 0) + len(rs)
        rows = kept
    return rows, mcols, skipped


def subsets(rows):
    d = OrderedDict()
    for r in rows:
        d.setdefault((r['dataset'], r['steel']), []).append(r)
    return d


def data_summary(rows, mcols, skipped, path=None):
    print("=" * 100)
    print("DATA SUMMARY")
    if not HAVE_TOBIT:
        print("  WARNING scipy missing: runout entries were dropped (censored fit unavailable).")
    for (ds, st), rs in subsets(rows).items():
        phys = int(sum(r['n_rep'] for r in rs))
        print("  %-12s %-11s entries=%-3d (~%d specimens) groups=%d censored=%d R=%s %s"
              % (ds, st, len(rs), phys, len(set(r['group'] for r in rs)), sum(r['cens'] for r in rs),
                 sorted(set(round(r['R'], 2) for r in rs)), sorted(set(r['stress_def'] for r in rs))))
        mets = [m for m in mcols if not all(math.isnan(r['m'][m]) for r in rs)]
        print("               S: %.0f..%.0f | N: %.3g..%.3g | metrics: %s | note-coded: %d"
              % (min(r['S'] for r in rs), max(r['S'] for r in rs), min(r['N'] for r in rs), max(r['N'] for r in rs),
                 mets, sum(1 for r in rs if r['footnote'])))
    if skipped:
        print("  skipped entries:", dict(skipped))
    if _STRESS_DESIGN_DROPS:
        print("  v2.4 STRESS-DESIGN RULE -- systems NOT fitted (no identifiable S-N slope):")
        for ds, st, n, why in _STRESS_DESIGN_DROPS:
            print("    %-12s %-11s (%2d entries): %s" % (ds, st, n, why))
    if path is not None:
        _, raw = read_table(path)
        n_raw = len(raw)
        n_excl = sum(1 for r in raw if (r.get('exclude_reason') or '').strip())
        n_amb = sum(1 for r in raw if (r.get('exclude_reason') or '').strip().startswith('ambiguous'))
        n_dup = sum(1 for r in raw if _is_dup_reason(r.get('exclude_reason')))
        n_phys = int(sum(max(_pos(_f(r.get('n_rep'))), 1.0) for r in rows))
        print("  BOOKKEEPING: registry entries = %d; entering the default fits = %d (~%d specimens);"
              " excluded but preserved in the registry = %d" % (n_raw, len(rows), n_phys, n_excl))
        print("               of the excluded: duplication-flagged = %d (side-by-side evidence in the" % n_dup)
        print("               duplication audit), ambiguous-N = %d (quantified in the sensitivity section as a" % n_amb)
        print("               censored lower bound; the record stays in the registry either way).")
    print("=" * 100)


# =====================================================================
# Fitting (WLS + censored Tobit)
# =====================================================================
def tq(df, p=0.975):
    if df < 1:
        return float('nan')
    if _st is not None:
        return float(_st.t.ppf(p, df))
    z = 1.959964
    return z + (z ** 3 + z) / (4.0 * df)


def design(model, r, x):
    one = np.ones_like(x)
    if model == 'none':
        return np.column_stack([one, -x])
    if model == 'parallel_lin':
        return np.column_stack([one, r, -x])
    if model == 'slope_lin':
        return np.column_stack([one, r, -x, -r * x])
    if model == 'parallel_quad':
        return np.column_stack([one, r, r ** 2, -x])
    if model == 'full_quad':
        return np.column_stack([one, r, r ** 2, -x, -r * x, -(r ** 2) * x])
    raise ValueError(model)


def wls(X, y, w):
    n, p = X.shape
    sw = np.sqrt(w)
    coef, _, rank, _ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    if rank < p or n <= p:
        return None
    res = y - X @ coef
    s2 = float((w * res ** 2).sum() / (n - p))
    V = np.linalg.pinv((X * w[:, None]).T @ X)
    h = w * np.einsum('ij,jk,ik->i', X, V, X)
    return dict(coef=coef, res=res, s2=s2, V=V, h=h, n=n, p=p, df=n - p, tobit=False)


def fit_tobit(X, y, w, c):
    """Censored Gaussian MLE (on log10 N): a runout entry = 'greater than N'; variance = s^2 / w"""
    n, p = X.shape
    u = ~c
    nu = int(u.sum())
    if nu <= p:
        return None
    f0 = wls(X[u], y[u], w[u] / w[u].mean())
    if f0 is None:
        return None

    def nll(th):
        # overflow guard (same as _hetero_nll): a runaway line search must not raise
        lp = float(th[p])
        if not (-100.0 <= lp <= 100.0):
            return 1e12
        b, s = th[:p], math.exp(lp)
        sd = s / np.sqrt(w)
        z = (y - X @ b) / sd
        ll = np.where(c, log_ndtr(-z), -0.5 * z * z - np.log(sd) - 0.9189385332046727)
        return -float(ll.sum())
    r = minimize(nll, np.r_[f0['coef'], 0.5 * math.log(max(f0['s2'], 1e-12))], method='BFGS')
    if not np.isfinite(r.fun):
        return None
    b, s = r.x[:p], math.exp(r.x[p])
    s_corr = s * math.sqrt(nu / max(nu - p, 1))
    V = np.linalg.pinv((X[u] * w[u, None]).T @ X[u])
    return dict(coef=b, res=y - X @ b, s2=s_corr ** 2, V=V, h=None, n=n, p=p, df=nu - p, tobit=True)


def fit_any(X, y, w, c):
    if c is not None and c.any():
        return fit_tobit(X, y, w, c) if HAVE_TOBIT else None
    return wls(X, y, w)


def arrays(rs, metric, norm='raw', basis='native'):
    """metric=None => without a corrosion metric (base metal): m = 0"""
    keyS = 'S' if basis == 'native' else 'S_h'
    if metric is not None:
        rs = [r for r in rs if not math.isnan(r['m'].get(metric, float('nan')))]
    rs = [r for r in rs if not math.isnan(r[keyS])]
    if norm != 'raw':
        rs = [r for r in rs if not math.isnan(r[norm])]
    if not rs:                                   # no data for this metric -- empty arrays (without a warning)
        e = np.array([])
        return [], e, e, e, e, np.array([]), np.array([], bool)
    y = np.log10([r['N'] for r in rs])
    S = np.array([r[keyS] if norm == 'raw' else r[keyS] / r[norm] for r in rs])
    x = np.log10(S)
    m = np.array([r['m'][metric] for r in rs]) / 10.0 if metric is not None else np.zeros(len(rs))
    w = np.array([r['n_rep'] for r in rs], float)
    w = w / w.mean()
    g = np.array([r['group'] for r in rs])
    c = np.array([r['cens'] for r in rs], bool)
    return rs, y, x, m, w, g, c


def loo_generic(X, y, w, c):
    """Leave-one-out RMSE (on uncensored entries). Without censoring: hat-matrix; otherwise refit."""
    if not c.any():
        f = wls(X, y, w)
        if f is None:
            return float('nan')
        e = f['res'] / np.maximum(1.0 - f['h'], 1e-9)
        return math.sqrt(float((w * e ** 2).sum() / w.sum()))
    es, ws = [], []
    for i in np.where(~c)[0]:
        keep = np.arange(len(y)) != i
        f = fit_any(X[keep], y[keep], w[keep] / w[keep].mean(), c[keep])
        if f is None:
            continue
        es.append(float(X[i] @ f['coef'] - y[i])); ws.append(w[i])
    if not es:
        return float('nan')
    es, ws = np.array(es), np.array(ws)
    return math.sqrt(float((ws * es ** 2).sum() / ws.sum()))


def logo(model, y, x, m, w, g, c):
    errs, werrs, hit, hw, ok, tot = [], [], [], [], 0, 0
    for grp in sorted(set(g)):
        te, tr = g == grp, g != grp
        tot += 1
        if tr.sum() < 4:
            continue
        f = fit_any(design(model, m[tr], x[tr]), y[tr], w[tr] / w[tr].mean(), c[tr])
        if f is None or f['df'] < 1:
            continue
        tu = te & ~c
        if not tu.any():
            continue
        ok += 1
        Xte = design(model, m[tu], x[tu])
        e = Xte @ f['coef'] - y[tu]
        w0 = w[tu] / w[tr].mean()
        se = np.sqrt(f['s2'] * (1.0 / w0 + np.einsum('ij,jk,ik->i', Xte, f['V'], Xte)))
        t = tq(f['df'])
        errs += list(e); werrs += list(w0); hit += list(np.abs(e) <= t * se); hw += list(t * se)
    if not errs:
        return dict(rmse=float('nan'), cov=float('nan'), hw=float('nan'), w2=float('nan'), ok=0, tot=tot,
                    err=np.array([]), werr=np.array([]))
    errs, werrs = np.array(errs), np.array(werrs)
    return dict(rmse=math.sqrt(float((errs ** 2).mean())), cov=float(np.mean(hit)), hw=float(np.mean(hw)),
                w2=float(np.mean(np.abs(errs) <= math.log10(2))), ok=ok, tot=tot, err=errs, werr=werrs)


_NOLOGO = dict(rmse=float('nan'), cov=float('nan'), hw=float('nan'), w2=float('nan'), ok=0, tot=0,
               err=np.array([]), werr=np.array([]))


def evaluate(model, y, x, m, w, g, c):
    X = design(model, m, x)
    f = fit_any(X, y, w, c)
    if f is None:
        return None
    out = dict(model=model, p=f['p'], n=f['n'], n_cens=int(c.sum()), sigma=math.sqrt(f['s2']), loo=loo_generic(X, y, w, c), coef=f['coef'])
    lg = logo(model, y, x, m, w, g, c) if len(set(g)) >= MIN_GROUPS_LOGO else _NOLOGO
    out.update(logo_rmse=lg['rmse'], logo_cov=lg['cov'], logo_hw=lg['hw'], logo_w2=lg['w2'], logo_ok=lg['ok'], logo_tot=lg['tot'])
    lo, hi = bootstrap_rmse_ci(lg.get('err', np.array([])))
    out.update(logo_rmse_lo=lo, logo_rmse_hi=hi)
    si = SLOPE_IDX.get(model)
    if si is not None and f.get('V') is not None and f['df'] >= 1:
        se = math.sqrt(max(f['s2'] * float(f['V'][si, si]), 0.0))
        t = tq(f['df'])
        out.update(slope=float(f['coef'][si]), slope_se=se,
                   slope_lo=float(f['coef'][si]) - t * se, slope_hi=float(f['coef'][si]) + t * se)
    else:
        out.update(slope=float('nan'), slope_se=float('nan'), slope_lo=float('nan'), slope_hi=float('nan'))
    return out


def pick(results):
    ok = [r for r in results if not math.isnan(r['logo_rmse'])]
    if not ok:
        return None, None
    best = min(ok, key=lambda r: r['logo_rmse'])
    for r in ok:
        if r['logo_rmse'] <= PARSIMONY_TOL * best['logo_rmse']:
            return best, r
    return best, best


def nested_logo(y, x, m, w, g, c, tol=PARSIMONY_TOL, inner='logo'):
    """Nested LOGO with in-fold model selection. Within each outer fold the model is re-selected by
    the SAME parsimony rule, scored on the training groups ONLY (the held-out group never touches
    the selection). inner='logo' (v2.5, default): the inner score is a leave-one-group-out RMSE over
    the training groups (falls back to LOO when fewer than MIN_GROUPS_LOGO training groups remain);
    inner='loo': the v2.4 inner leave-one-out score (ignores the group structure). MODELS is ordered
    by increasing complexity, so the first model within the tolerance is the simplest. The selected
    model predicts the held-out group; the pooled RMSE is an honest estimate of the whole
    fit+select pipeline, and 'selection gap' = plain LOGO RMSE of the globally chosen model minus
    this RMSE (negative = the plain LOGO flatters the chosen model)."""
    errs = []
    for grp in sorted(set(g)):
        te, tr = g == grp, g != grp
        if tr.sum() < 4:
            continue
        use_logo = (inner == 'logo') and len(set(g[tr])) >= MIN_GROUPS_LOGO
        inner_sc = []
        for mod in MODELS:                       # increasing complexity order
            if use_logo:
                l = logo(mod, y[tr], x[tr], m[tr], w[tr], g[tr], c[tr])['rmse']
            else:
                Xtr = design(mod, m[tr], x[tr])
                l = loo_generic(Xtr, y[tr], w[tr] / w[tr].mean(), c[tr])
            if l == l:
                inner_sc.append((mod, l))
        if not inner_sc:
            continue
        best_l = min(l for _, l in inner_sc)
        sel = next((mod for mod, l in inner_sc if l <= tol * best_l), inner_sc[-1][0])
        f = fit_any(design(sel, m[tr], x[tr]), y[tr], w[tr] / w[tr].mean(), c[tr])
        if f is None or f['df'] < 1:
            continue
        tu = te & ~c
        if not tu.any():
            continue
        errs += list(design(sel, m[tu], x[tu]) @ f['coef'] - y[tu])
    if not errs:
        return float('nan')
    return math.sqrt(float((np.array(errs) ** 2).mean()))


def use_rows(rs, mcols):
    """When one steel carries several metrics, keep only the entries where all metrics are present --
    so the metric comparison uses the same entry set (otherwise a metric supported by a single
    reference entry gains an unfair advantage or disadvantage in LOGO)."""
    act = [mc for mc in mcols if any(not math.isnan(r['m'][mc]) for r in rs)]
    if len(act) > 1:
        return [r for r in rs if all(not math.isnan(r['m'][mc]) for mc in act)]
    return rs


def _is_metric_free(rs, mcols):
    for mc in mcols:
        vals = [r['m'][mc] for r in rs if not math.isnan(r['m'][mc])]
        if vals and (max(vals) - min(vals)) > 0:
            return False
    return True


# =====================================================================
# 0) PROVENANCE CHECK
# =====================================================================
def provenance_check(path):
    rows, _, _ = load_rows(path, include_all=True, include_low_branch=True)
    subs = subsets(rows)
    keys = list(subs.keys())
    print("\n" + "=" * 100)
    print("0) PROVENANCE CHECK  (detect duplicated / rescaled data -- over all entries, exclude_reason included)")
    flagged = False
    evidence = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            A, B = subs[keys[i]], subs[keys[j]]
            a_un = [r for r in A if not r['cens']]
            b_un = [r for r in B if not r['cens']]
            if len(a_un) < 8 or len(b_un) < 8:
                continue
            pair = '%s/%s vs %s/%s' % (keys[i][0], keys[i][1], keys[j][0], keys[j][1])
            # (1) nearly equal N in the same stress cells
            if A[0]['stress_def'] == B[0]['stress_def'] and abs(A[0]['R'] - B[0]['R']) < 0.05:
                small, big = (a_un, b_un) if len(a_un) <= len(b_un) else (b_un, a_un)
                sm_key, bg_key = (keys[i], keys[j]) if len(a_un) <= len(b_un) else (keys[j], keys[i])
                match = 0
                for ra in small:
                    cand = [rb for rb in big if abs(rb['S'] / ra['S'] - 1.0) < 0.01]
                    hit = next((rb for rb in cand if abs(rb['N'] / ra['N'] - 1.0) < DUP_N_TOL), None)
                    if hit is not None:
                        match += 1
                        evidence.append(dict(kind='near-duplicate cell', pair=pair,
                                             dataset_a=sm_key[0], steel_a=sm_key[1], dataset_b=bg_key[0], steel_b=bg_key[1],
                                             S_a=round(ra['S'], 3), S_b=round(hit['S'], 3), N_a=ra['N'], N_b=hit['N'],
                                             N_ratio=round(hit['N'] / ra['N'], 4)))
                if match / len(small) >= 0.6:
                    flagged = True
                    print("  WARNING NEAR-DUPLICATE: %s -- %d/%d entries match in N within +/-%.0f%% at the same stress"
                          % (pair, match, len(small), 100 * DUP_N_TOL))
                    evidence.append(dict(kind='near-duplicate pair summary', pair=pair,
                                         dataset_a=sm_key[0], steel_a=sm_key[1], dataset_b=bg_key[0], steel_b=bg_key[1],
                                         matched_cells=match, n_small=len(small), tolerance_pct=round(100 * DUP_N_TOL, 1)))
            # (2) constant-factor rescaled copy
            n = min(len(a_un), len(b_un))
            if n >= 8 and abs(len(a_un) - len(b_un)) <= 3:
                sa = sorted(a_un, key=lambda r: r['N'])[:n]
                sb = sorted(b_un, key=lambda r: r['N'])[:n]
                ratio = np.array([q['S'] / p['S'] for p, q in zip(sa, sb)])
                dn = np.array([abs(math.log10(q['N'] / p['N'])) for p, q in zip(sa, sb)])
                cv = float(ratio.std() / ratio.mean())
                if cv < 0.02 and np.median(dn) < 0.02 and abs(ratio.mean() - 1.0) > 0.05:
                    flagged = True
                    print("  WARNING RESCALED COPY: %s vs %s -- nearly constant stress ratio (%.3f, CV %.1f%%), median difference in N %.1f%%"
                          % (keys[i][1], keys[j][1], ratio.mean(), 100 * cv, 100 * (10 ** np.median(dn) - 1)))
                    evidence.append(dict(kind='rescaled-copy pair', pair=pair,
                                         dataset_a=keys[i][0], steel_a=keys[i][1], dataset_b=keys[j][0], steel_b=keys[j][1],
                                         stress_ratio=round(float(ratio.mean()), 4), stress_ratio_cv_pct=round(100 * cv, 2),
                                         median_rel_diff_N_pct=round(100 * (10 ** float(np.median(dn)) - 1), 2)))
    if not flagged:
        print("  no duplicated/rescaled pair found.")
    else:
        write_csv('duplication_evidence.csv', evidence)
        print("  (the side-by-side rows behind each warning are in the CSV above -- a numerical-similarity")
        print("   warning only, not a cause finding on its own.)")


# =====================================================================
# 1) model selection
# =====================================================================
def model_selection(subs, mcols, store):
    print("\n" + "=" * 100)
    print("1) MODEL SELECTION  (sigma = residual about the group mean; LOO/LOGO = out-of-sample RMSE, log10 N; cov = 95%-interval coverage)")
    print("   Selection rule (stated in advance): the simplest model whose LOGO RMSE <= %.2f x the best LOGO RMSE" % PARSIMONY_TOL)
    print("   Statistics: LOGO RMSE with percentile bootstrap 95%% CI (two-sided, alpha = 0.05, %d resamples);" % BOOT_N)
    print("   slope m with a t-based 95% CI from the weighted normal equations (Tobit fits: approximate).")
    chosen = {}
    skipped_free = []
    for (ds, st), rs in subs.items():
        if _is_metric_free(rs, mcols):
            skipped_free.append("%s/%s" % (ds, st))
            continue
        seen = {}
        for metric in mcols:
            rsm, y, x, m, w, g, c = arrays(use_rows(rs, mcols), metric)
            if len(rsm) < MIN_ROWS or np.ptp(m) == 0:
                continue
            key = tuple(np.round(m, 9)) + tuple(np.round(y, 9))
            if key in seen:                      # repeated metric with identical values (e.g. m_mass_loss = m_rho_me) -- skip
                print("\n  [%s | %s | %s]  = %s (identical values -- duplicate skipped)" % (ds, st, metric, seen[key]))
                continue
            seen[key] = metric
            res = [e for e in (evaluate(mod, y, x, m, w, g, c) for mod in MODELS) if e is not None]
            best, par = pick(res)
            nl_rmse = nested_logo(y, x, m, w, g, c, inner='logo')
            nl_loo = nested_logo(y, x, m, w, g, c, inner='loo')
            sel_gap = (best['logo_rmse'] - nl_rmse) if (best is not None and nl_rmse == nl_rmse) else float('nan')
            sel_gap_loo = (best['logo_rmse'] - nl_loo) if (best is not None and nl_loo == nl_loo) else float('nan')
            ng = len(set(g))
            print("\n  [%s | %s | %s]  n=%d entries (%d censored), %d groups" % (ds, st, metric, len(rsm), int(c.sum()), ng))
            if ng < 5:
                print("  WARNING: LOGO has only %d groups -- predictions for unseen groups are extrapolation-dominated; higher-order (quadratic) models can be unstable, read with care" % ng)
            print("  %-14s %2s %7s %7s %15s %6s %7s %8s" % ("model", "p", "sigma", "LOO", "LOGO [95% CI]", "x2%", "cov95", "halfwid"))
            for r in res:
                tag = (" <- best LOGO" if r is best else "") + (" <- PARSIMONIOUS CHOICE" if r is par else "")
                logo_txt = "%9.3f" % r['logo_rmse']
                if r['logo_rmse'] == r['logo_rmse'] and r['logo_rmse_lo'] == r['logo_rmse_lo']:
                    logo_txt = "%6.3f [%5.3f,%5.3f]" % (r['logo_rmse'], r['logo_rmse_lo'], r['logo_rmse_hi'])
                print("  %-14s %2d %7.3f %7.3f %15s %5.0f%% %6.0f%% %8.3f%s" % (
                    r['model'], r['p'], r['sigma'], r['loo'], logo_txt, 100 * r['logo_w2'], 100 * r['logo_cov'], r['logo_hw'], tag))
                lf = round(10 ** r['coef'][1], 3) if r['model'] == 'parallel_lin' else ''
                sm = dict(slope_m='', slope_m_lo='', slope_m_hi='')
                if r['slope'] == r['slope']:
                    sm = dict(slope_m=round(r['slope'], 4), slope_m_lo=round(r['slope_lo'], 4), slope_m_hi=round(r['slope_hi'], 4))
                store.append(dict(dataset=ds, steel=st, metric=metric, model=r['model'], p=r['p'], n=r['n'], n_censored=r['n_cens'],
                                  sigma=round(r['sigma'], 4), loo=round(r['loo'], 4), logo_rmse=round(r['logo_rmse'], 4),
                                  logo_rmse_lo=round(r['logo_rmse_lo'], 4), logo_rmse_hi=round(r['logo_rmse_hi'], 4),
                                  logo_within_x2=round(r['logo_w2'], 3), logo_cov95=round(r['logo_cov'], 3),
                                  logo_halfwidth=round(r['logo_hw'], 4), best_logo=int(r is best), parsimonious=int(r is par),
                                  nested_logo_rmse=(round(nl_rmse, 4) if nl_rmse == nl_rmse else ''),
                                  selection_gap=(round(sel_gap, 4) if sel_gap == sel_gap else ''),
                                  nested_logo_rmse_innerLOO=(round(nl_loo, 4) if nl_loo == nl_loo else ''),
                                  selection_gap_innerLOO=(round(sel_gap_loo, 4) if sel_gap_loo == sel_gap_loo else ''),
                                  life_factor_per_plus10pp=lf, n_groups=ng, coef=";".join("%.5g" % v for v in r['coef']), **sm))
            if nl_rmse == nl_rmse and best is not None:
                print("    nested LOGO (model re-selected inside each fold by inner LOGO): RMSE=%.3f | "
                      "selection gap = plain-LOGO %.3f - nested %.3f = %+.3f%s"
                      % (nl_rmse, best['logo_rmse'], nl_rmse, sel_gap,
                         '' if not (sel_gap == sel_gap and abs(sel_gap) >= 0.02)
                         else '  <-- plain LOGO flatters the globally chosen model'))
                if nl_loo == nl_loo:
                    print("    (same, with the v2.4 inner LOO selection: nested RMSE=%.3f, gap %+.3f)" % (nl_loo, sel_gap_loo))
            if par is not None:
                chosen[(ds, st, metric)] = par['model']
                cf = par['coef']
                if par['model'] == 'parallel_lin':
                    print("    -> S-N slope m = %.2f [%.2f, %.2f] (fixed); a +10 percentage-point change of the metric"
                          " multiplies life by %.2f (i.e. %.0f%% lower)"
                          % (cf[2], par['slope_lo'], par['slope_hi'], 10 ** cf[1], 100 * (1 - 10 ** cf[1])))
                elif par['model'] == 'parallel_quad':
                    print("    -> S-N slope m = %.2f [%.2f, %.2f] (fixed); from 0 to +10 percentage points of the metric life is multiplied by %.2f"
                          % (cf[3], par['slope_lo'], par['slope_hi'], 10 ** (cf[1] + cf[2])))
                elif par['model'] == 'slope_lin':
                    print("    -> S-N slope at metric = 0: m = %.2f [%.2f, %.2f]; slope change per +10 pp of the metric: %+.3f (log10)"
                          % (cf[2], par['slope_lo'], par['slope_hi'], cf[3]))
    if skipped_free:
        print("\n  (steels without a corrosion metric -- see the base-metal block: %s)" % ", ".join(skipped_free))
    return chosen


# =====================================================================
# 2) printed equations
# =====================================================================
def eq_check(subs, mcols, store):
    print("\n" + "=" * 100)
    print("2) PRINTED-EQUATION CHECK  (error = log10 N predicted - real; uncensored entries only)")
    any_eq = False
    for eq in PRINTED_EQUATIONS:
        rs = subs.get((eq['dataset'], eq['steel']))
        if not rs:
            continue
        any_eq = True
        print("\n  %s  [%s %s]" % (eq['source'], eq['dataset'], eq['steel']))
        variants = [("%s (percent, as printed)" % eq['metric'], eq['metric'], 1.0), ("%s / 100 (fraction)" % eq['metric'], eq['metric'], 0.01)]
        variants += [("%s (percent) [alternative metric]" % mc, mc, 1.0) for mc in mcols if mc != eq['metric']]
        for label, mc, scale in variants:
            use = [r for r in rs if not r['cens'] and not math.isnan(r['m'].get(mc, float('nan')))]
            if not use:
                continue
            e = []
            for r in use:
                v = r['m'][mc] * scale
                A = eq['A'][0] * v * v + eq['A'][1] * v + eq['A'][2]
                mm = eq['m'][0] * v * v + eq['m'][1] * v + eq['m'][2]
                e.append(A - mm * math.log10(r['S']) - math.log10(r['N']))
            e = np.array(e)
            rm = math.sqrt(float((e ** 2).mean()))
            print("    %-42s RMSE=%6.2f  median|e|=%5.2f  worst=%6.2f  bias=%+6.2f" % (label, rm, np.median(np.abs(e)), np.abs(e).max(), e.mean()))
            store.append(dict(source=eq['source'], dataset=eq['dataset'], steel=eq['steel'], variant=label, rmse=round(rm, 3),
                              median_abs=round(float(np.median(np.abs(e))), 3), worst=round(float(np.abs(e).max()), 3), bias=round(float(e.mean()), 3)))
    if any_eq:
        print("  (RMSE <= 0.15 means the equation is consistent with the data; several log10 units means inconsistency.)")
    else:
        print("  (no dataset of PRINTED_EQUATIONS is present in this file.)")


# =====================================================================
# 3) cross-grade / cross-material
# =====================================================================
def _pool(subs, keys, metric, norm, basis):
    ys, xs, ms, ws, cs, ids = [], [], [], [], [], []
    for i, k in enumerate(keys):
        rsm, y, x, m, w, g, c = arrays(subs[k], metric, norm, basis)
        if len(y) == 0:
            return None
        ys.append(y); xs.append(x); ms.append(m); ws.append(w); cs.append(c); ids.append(np.full(len(y), i))
    y, x, m, w, c, ids = map(np.concatenate, (ys, xs, ms, ws, cs, ids))
    return y, x, m, w / w.mean(), c, ids


def _cross_block(title, subs, keys, mcols, basis, store):
    done = False
    for metric in mcols:
        if not all(any(not math.isnan(r['m'][metric]) for r in subs[k]) for k in keys):
            continue
        if any(np.ptp([r['m'][metric] for r in subs[k] if not math.isnan(r['m'][metric])]) == 0 for k in keys):
            continue
        for norm in NORMALISERS:
            if norm != 'raw' and not all(all(not math.isnan(r[norm]) for r in subs[k]) for k in keys):
                continue
            pl = _pool(subs, keys, metric, norm, basis)
            if pl is None:
                continue
            y, x, m, w, c, ids = pl
            for model in ('parallel_lin', 'slope_lin'):
                X = design(model, m, x)
                D = np.column_stack([(ids == i).astype(float) for i in range(1, len(keys))])
                X1 = np.column_stack([X, D])
                f0, f1 = fit_any(X, y, w, c), fit_any(X1, y, w, c)
                if f0 is None or f1 is None:
                    continue
                done = True
                l0, l1 = loo_generic(X, y, w, c), loo_generic(X1, y, w, c)
                print("  [%s | %s | stress/%s | %s]  pooled σ=%.3f LOO=%.3f | + steel-dummy σ=%.3f LOO=%.3f"
                      % (title, metric, norm, model, math.sqrt(f0['s2']), l0, math.sqrt(f1['s2']), l1))
                store.append(dict(kind='pooled', basis=basis, steels=title, metric=metric, normaliser=norm, model=model,
                                  sigma_pooled=round(math.sqrt(f0['s2']), 4), loo_pooled=round(l0, 4),
                                  sigma_dummy=round(math.sqrt(f1['s2']), 4), loo_dummy=round(l1, 4)))
            for a in range(len(keys)):
                for b in range(len(keys)):
                    if a == b:
                        continue
                    _, ya, xa, ma, wa, _, ca = arrays(subs[keys[a]], metric, norm, basis)
                    _, yb, xb, mb, wb, _, cb = arrays(subs[keys[b]], metric, norm, basis)
                    fa = fit_any(design('parallel_lin', ma, xa), ya, wa, ca)
                    if fa is None or (~cb).sum() == 0:
                        continue
                    e = (design('parallel_lin', mb, xb) @ fa['coef'] - yb)[~cb]
                    rm = math.sqrt(float((e ** 2).mean()))
                    print("      transfer %s -> %s (stress/%s, %s): RMSE=%.2f (x%.1f), bias=%+.2f"
                          % (keys[a][1], keys[b][1], norm, metric, rm, 10 ** rm, e.mean()))
                    store.append(dict(kind='transfer', basis=basis, steels="%s->%s" % (keys[a][1], keys[b][1]), metric=metric,
                                      normaliser=norm, model='parallel_lin', rmse=round(rm, 3), bias=round(float(e.mean()), 3)))
    return done


def _norm_range(rs):
    v = [r['S_h'] / r['f_u'] for r in rs if not math.isnan(r['S_h']) and not math.isnan(r['f_u'])]
    return (min(v), max(v)) if v else None


def cross_grade(subs, mcols, store, harmonise):
    print("\n" + "=" * 100)
    print("3) CROSS-GRADE  (native basis: steels with a corrosion metric sharing the same stress_def and R)")
    combos = OrderedDict()
    for key, rs in subs.items():
        if _is_metric_free(rs, mcols):
            continue
        combos.setdefault((rs[0]['stress_def'], round(rs[0]['R'], 1)), []).append(key)
    done = False
    for (sd, R), keys in combos.items():
        if len(keys) >= 2:
            done |= _cross_block(" vs ".join(k[1] for k in keys), subs, keys, mcols, 'native', store)
    if not done:
        print("  (no two corrosion steels share the same (stress_def, R).)")
    if harmonise:
        print("\n  --- HARMONISED basis: stress RANGE at R=%.1f via Goodman; pairs kept only when the S/f_u ranges overlap by at least %.0f%% ---"
              % (R_REF, 100 * OVERLAP_MIN))
        keys = [k for k, rs in subs.items() if not _is_metric_free(rs, mcols) and all(not math.isnan(r['S_h']) for r in rs)]
        used = skipped = 0
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                ra, rb = _norm_range(subs[keys[i]]), _norm_range(subs[keys[j]])
                if ra is None or rb is None:
                    continue
                inter = min(ra[1], rb[1]) - max(ra[0], rb[0])
                ov = inter / min(ra[1] - ra[0], rb[1] - rb[0]) if inter > 0 else 0.0
                if ov < OVERLAP_MIN:
                    skipped += 1
                    print("  (excluded: %s vs %s -- S/f_u range overlap only %.0f%%)" % (keys[i][1], keys[j][1], 100 * ov))
                    continue
                used += 1
                _cross_block("%s vs %s" % (keys[i][1], keys[j][1]), subs, [keys[i], keys[j]], mcols, 'harmonised', store)
        if not used:
            print("  (no suitable pair).")


# =====================================================================
# 4) BASE-METAL block  (steels without corrosion: f_u vs f_y)
# =====================================================================
def base_metal_block(subs, mcols, store):
    free = [k for k, rs in subs.items() if _is_metric_free(rs, mcols) and len(rs) >= MIN_ROWS_BASE]
    if not free:
        return
    print("\n" + "=" * 100)
    print("4) BASE-METAL BLOCK  (steels without corrosion; model: y = a - m x; 'LOSO' = leave-one-steel-out RMSE)")
    print("   finite-life part only: N <= %.1e and runouts excluded (a single-line model is wrong on the fatigue-limit plateau) -- stated in advance" % BASE_N_MAX)
    subs = OrderedDict((k, [r for r in rs if not r['cens'] and r['N'] <= BASE_N_MAX]) for k, rs in subs.items() if k in free)
    free = [k for k in free if len(subs[k]) >= MIN_ROWS_BASE - 2]
    bad_steels = []
    for k in free:
        rsm, y, x, m, w, g, c = arrays(subs[k], None)
        X = design('none', m, x)
        f = fit_any(X, y, w, c)
        if f is None:
            continue
        flags = []
        if len(y) < 6:
            flags.append("n<6")
        if not (1.5 <= f['coef'][1] <= 12.0):
            flags.append("implausible slope m")
        if flags:
            bad_steels.append(k[1])
        print("  %-12s %-11s n=%-3d (censored %d)  m=%.2f  σ=%.3f  LOO=%.3f%s" % (k[0], k[1], len(y), int(c.sum()), f['coef'][1], math.sqrt(f['s2']), loo_generic(X, y, w, c),
                                                                                "   ⚠ " + ", ".join(flags) if flags else ""))
        store.append(dict(kind='single', dataset=k[0], steel=k[1], n=len(y), slope_m=round(float(f['coef'][1]), 3),
                          sigma=round(math.sqrt(f['s2']), 4), loo=round(loo_generic(X, y, w, c), 4)))
    combos = OrderedDict()
    for k in free:
        combos.setdefault((subs[k][0]['stress_def'], round(subs[k][0]['R'], 1)), []).append(k)
    for (sd, R), keys in combos.items():
        if len(keys) < 3:
            continue
        fams = sorted(set(k[1].split('-')[0] for k in keys))
        low_ev = len(fams) < 3 or any(k[1] in bad_steels for k in keys)
        print("\n  pooled across %d steels (stress_def=%s, R=%s): %s" % (len(keys), sd, R, ", ".join(k[1] for k in keys)))
        print("  independent grade families = %d (%s); steels marked weak: %s" % (len(fams), ", ".join(fams), ", ".join(k[1] for k in keys if k[1] in bad_steels) or "none"))
        if low_ev:
            print("  WARNING EVIDENCE LOW: fewer than 3 grade families and/or sparse or implausible data for some steels -- do not claim f_u vs f_y normalisation from the comparison below (exploratory)")
        print("  %-8s %9s %9s %9s %s" % ("stress/", "pooled σ", "LOO", "LOSO", "worst held-out steel"))
        for norm in NORMALISERS:
            if norm != 'raw' and not all(all(not math.isnan(r[norm]) for r in subs[k]) for k in keys):
                continue
            pl = _pool(subs, keys, None, norm, 'native')
            if pl is None:
                continue
            y, x, m, w, c, ids = pl
            X = design('none', m, x)
            f0 = fit_any(X, y, w, c)
            if f0 is None:
                continue
            l0 = loo_generic(X, y, w, c)
            errs_all, worst = [], ('', 0.0)
            for b in range(len(keys)):
                tr, te = ids != b, ids == b
                fb = fit_any(X[tr], y[tr], w[tr] / w[tr].mean(), c[tr])
                tu = te & ~c
                if fb is None or not tu.any():
                    continue
                e = X[tu] @ fb['coef'] - y[tu]
                errs_all += list(e)
                rm = math.sqrt(float((e ** 2).mean()))
                if rm > worst[1]:
                    worst = (keys[b][1], rm)
            loso = math.sqrt(float((np.array(errs_all) ** 2).mean())) if errs_all else float('nan')
            print("  %-8s %9.3f %9.3f %9.3f %s (RMSE %.2f)" % (norm, math.sqrt(f0['s2']), l0, loso, worst[0], worst[1]))
            store.append(dict(kind='pooled_base', evidence='LOW' if low_ev else 'OK', steels=",".join(k[1] for k in keys), normaliser=norm,
                              sigma_pooled=round(math.sqrt(f0['s2']), 4), loo_pooled=round(l0, 4), loso_rmse=round(loso, 4)))
    print("  (a small LOSO means the normalisation predicts an unseen steel well. The S460/S690 pairs of Razmkhah are excluded -- see the duplication audit.)")


# =====================================================================
# 3b) STUDY-TO-STUDY TRANSFER (leave-one-study-out on the harmonised basis)
# =====================================================================
def _pool_arrays(subs, keys, metric, norm, basis, level='study'):
    """Concatenate the arrays() blocks of several systems. Group labels carry the study tag
    ('dataset|steel' or 'dataset|steel|group') so leave-one-out can hold out whole studies
    or corrosion groups without label collisions between studies."""
    ys, xs, ms, ws, cs, gs = [], [], [], [], [], []
    for k in keys:
        rsm, y, x, m, w, g, c = arrays(subs[k], metric, norm, basis)
        if len(y) == 0:
            continue
        tag = '%s|%s' % k
        glab = np.array([tag] * len(y)) if level == 'study' else np.array(['%s|%s' % (tag, gg) for gg in g])
        ys.append(y); xs.append(x); ms.append(m); ws.append(w); cs.append(c); gs.append(glab)
    if not ys:
        return None
    y, x, m, w, c, g = map(np.concatenate, (ys, xs, ms, ws, cs, gs))
    return y, x, m, w / w.mean(), g, c


def study_transfer(subs, mcols, store):
    """Leave-one-STUDY-out transfer: fit the parallel model on all studies but one (same corrosion
    metric, stresses brought to a common Goodman basis), predict the held-out study. The gap
    between the study-level LOGO RMSE and the within-study (group-level) LOGO RMSE quantifies how
    much of the total error is study-to-study variability rather than the corrosion-level effect.
    This is the direct test of 'fit on one study, predict another' (e.g. Lan -> Deng)."""
    did = False
    for metric in mcols:
        keys = []
        for k, rs in subs.items():
            vals = [r['m'][metric] for r in rs if not math.isnan(r['m'].get(metric, float('nan')))]
            if len(vals) < MIN_ROWS or (max(vals) - min(vals)) == 0:
                continue
            if any(math.isnan(r['S_h']) for r in rs if not math.isnan(r['m'].get(metric, float('nan')))):
                continue                          # every entry needs a harmonised stress
            keys.append(k)
        if len(keys) < 2:
            continue
        for norm in ('raw', 'f_u'):
            pl = _pool_arrays(subs, keys, metric, norm, 'harmonised', level='study')
            if pl is None:
                continue
            y, x, m, w, g, c = pl
            if len(set(g)) < 2 or int((~c).sum()) < 8:
                continue
            f = fit_any(design('parallel_lin', m, x), y, w, c)
            if f is None:
                continue
            did = True
            pl_grp = _pool_arrays(subs, keys, metric, norm, 'harmonised', level='group')
            lg_grp = logo('parallel_lin', pl_grp[0], pl_grp[1], pl_grp[2], pl_grp[3], pl_grp[4], pl_grp[5])
            print("\n  [metric %s | stress basis: harmonised range at R=%.1f, normaliser %s | pooled n=%d"
                  " entries (%d censored), %d studies]" % (metric, R_REF, norm, len(y), int(c.sum()), len(set(g))))
            print("  %-26s %5s %8s %8s %9s" % ("held-out study", "n", "RMSE", "bias", "within x2"))
            errs_study = []
            for key in keys:
                tag = '%s|%s' % key
                te, tr = g == tag, g != tag
                ft = fit_any(design('parallel_lin', m[tr], x[tr]), y[tr], w[tr] / w[tr].mean(), c[tr])
                tu = te & ~c
                if ft is None or not tu.any():
                    continue
                e = design('parallel_lin', m[tu], x[tu]) @ ft['coef'] - y[tu]
                errs_study += list(e)
                rm = math.sqrt(float((e ** 2).mean()))
                w2k = float(np.mean(np.abs(e) <= math.log10(2)))
                print("  %-26s %5d %8.3f %+8.3f %8.0f%%" % ('%s %s' % key, int(tu.sum()), rm, float(e.mean()), 100 * w2k))
                store.append(dict(kind='study_transfer', metric=metric, normaliser=norm, held_out='%s %s' % key,
                                  n=int(tu.sum()), rmse=round(rm, 4), bias=round(float(e.mean()), 4),
                                  within_x2=round(w2k, 3)))
            if errs_study:
                es = np.array(errs_study)
                rm = math.sqrt(float((es ** 2).mean()))
                lo, hi = bootstrap_rmse_ci(es)
                grp = lg_grp['rmse']
                infl = (rm / grp) if (grp == grp and grp > 0) else float('nan')
                print("  POOLED study-level LOGO RMSE = %.3f [%.3f, %.3f] (95%% bootstrap CI, %d resamples);"
                      " bias %+.3f" % (rm, lo, hi, BOOT_N, float(es.mean())))
                print("  within-study reference (same model, LOGO by corrosion group) = %.3f"
                      "  ->  study-to-study inflation = x%.2f" % (grp, infl))
                print("  (interpretation: the inflation factor is how much error is added by moving to an unseen"
                      " laboratory/steel; a factor near 1 means the corrosion effect generalises across studies.)")
                store.append(dict(kind='study_transfer_pooled', metric=metric, normaliser=norm, held_out='POOLED',
                                  n=len(es), rmse=round(rm, 4), bias=round(float(es.mean()), 4),
                                  ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                                  within_study_logo=round(grp, 4) if grp == grp else '',
                                  inflation_x=round(infl, 2) if infl == infl else ''))
    if not did:
        print("\n  (3b skipped: fewer than two studies share a corrosion metric with harmonisable stresses.)")


# =====================================================================
# 5) DUPLICATION AUDIT (evidence table + cleaned vs uncleaned inflation)
# =====================================================================
def duplication_inflation(path, store):
    """For every duplication-flagged system: restore the flagged rows into the pool ('uncleaned'
    arm) and compare the pooled parallel fit against the default ('cleaned') arm. Reports the
    slope, its t-based CI, sigma and the group-level LOGO RMSE for both arms; the ratio of the
    slope-CI half-widths is the duplication-inflation factor (Kapoor-Narayanan style check:
    duplicated rows must not buy apparent precision)."""
    _, raw = read_table(path)
    flagged = sorted(set((r['dataset'], r['steel']) for r in raw if _is_dup_reason(r.get('exclude_reason'))))
    if not flagged:
        print("  (no duplication-flagged rows -- audit skipped)")
        return
    clean_rows, _, _ = load_rows(path)
    unclean_rows, _, _ = load_rows(path, restore_dup=True)
    clean_subs, unclean_subs = subsets(clean_rows), subsets(unclean_rows)
    print("  flagged systems: %s" % ", ".join('%s %s' % k for k in flagged))
    seen_pools = set()
    for ds_f, st_f in flagged:
        fraw = [r for r in raw if (r['dataset'], r['steel']) == (ds_f, st_f)]
        sd, R = fraw[0]['stress_def'], round(_f(fraw[0]['R']), 2)
        metric = next((mc for mc in ['m_mass_loss', 'm_rho_me', 'm_rho_A', 'm_pit_depth_pct']
                       if any(not math.isnan(_f(r.get(mc))) for r in fraw)), None)
        use_metric = None
        if metric is not None:
            vals = [_f(r.get(metric)) for r in fraw if not math.isnan(_f(r.get(metric)))]
            if vals and (max(vals) - min(vals)) > 0:
                use_metric = metric
        model = 'parallel_lin' if use_metric else 'none'
        si = SLOPE_IDX[model]

        def family(subs_d):
            out = []
            for k, rs in subs_d.items():
                if rs[0]['stress_def'] != sd or round(rs[0]['R'], 2) != R:
                    continue
                if use_metric:
                    if not all(not math.isnan(r['m'].get(use_metric, float('nan'))) for r in rs):
                        continue
                    v = [r['m'][use_metric] for r in rs]
                    if (max(v) - min(v)) <= 0:
                        continue
                elif k[0] != ds_f:
                    continue                      # metric-free audit: keep the family inside the flagged dataset
                out.append(k)
            return out
        keys_c, keys_u = family(clean_subs), family(unclean_subs)
        pool_sig = (model, frozenset(keys_c), frozenset(keys_u))
        if pool_sig in seen_pools:
            continue                       # identical pool already audited (e.g. S460/S690 rescale pair)
        seen_pools.add(pool_sig)
        pl_c = _pool_arrays(clean_subs, keys_c, use_metric, 'raw', 'native', level='group')
        pl_u = _pool_arrays(unclean_subs, keys_u, use_metric, 'raw', 'native', level='group')
        if pl_c is None or pl_u is None:
            continue
        audit_kind = ('corrosion metric %s, model %s' % (use_metric, model)) if use_metric else \
                     ('base S-N audit (no corrosion metric; model %s)' % model)
        print("\n  family of %s %s (%s, R=%.2f; %s): cleaned pool = %s | uncleaned pool = %s"
              % (ds_f, st_f, sd, R, audit_kind,
                 ", ".join(k[1] for k in keys_c) or '(empty)', ", ".join(k[1] for k in keys_u)))
        arm_res = {}
        for label, pl, keys in (('cleaned', pl_c, keys_c), ('uncleaned', pl_u, keys_u)):
            y, x, m, w, g, c = pl
            f = fit_any(design(model, m, x), y, w, c)
            if f is None:
                print("    %-10s fit not possible (n=%d)" % (label, len(y)))
                continue
            se = math.sqrt(max(f['s2'] * float(f['V'][si, si]), 0.0))
            t = tq(f['df'])
            lg = logo(model, y, x, m, w, g, c)
            llo, lhi = bootstrap_rmse_ci(lg.get('err', np.array([])))
            slope, hw = float(f['coef'][si]), t * se
            arm_res[label] = dict(slope=slope, hw=hw, sigma=math.sqrt(f['s2']), logo=lg['rmse'])
            print("    %-10s n=%3d entries (%d censored): slope m = %.2f +/-%.2f | sigma = %.3f |"
                  " LOGO RMSE = %.3f [%.3f, %.3f]"
                  % (label, len(y), int(c.sum()), slope, hw, math.sqrt(f['s2']), lg['rmse'], llo, lhi))
            store.append(dict(kind='dup_inflation', family='%s %s' % ((ds_f, st_f)), arm=label,
                              metric=use_metric or '', model=model, basis='native (%s, R=%.2f)' % (sd, R),
                              steels=";".join('%s %s' % k for k in keys),
                              n=len(y), n_censored=int(c.sum()), slope_m=round(slope, 4),
                              slope_ci_halfwidth=round(hw, 4), sigma=round(math.sqrt(f['s2']), 4),
                              logo_rmse=round(lg['rmse'], 4), logo_ci_lo=round(llo, 4), logo_ci_hi=round(lhi, 4)))
        if 'cleaned' in arm_res and 'uncleaned' in arm_res:
            ac, au = arm_res['cleaned'], arm_res['uncleaned']
            ratio = (au['hw'] / ac['hw']) if ac['hw'] > 0 else float('nan')
            print("    -> duplication-inflation factor (slope-CI half-width, uncleaned/cleaned) = %.2f;"
                  " slope shift %+.3f; LOGO shift %+.3f"
                  % (ratio, au['slope'] - ac['slope'],
                     (au['logo'] - ac['logo']) if (au['logo'] == au['logo'] and ac['logo'] == ac['logo']) else float('nan')))
            print("       (a factor clearly below 1 means the duplicated copies make the slope look more"
                  " precise than the independent evidence supports -- the reason these rows are excluded"
                  " by default and reported separately.)")
            store.append(dict(kind='dup_inflation_factor', family='%s %s' % ((ds_f, st_f)), metric=use_metric or '',
                              model=model, ci_halfwidth_ratio=round(ratio, 3),
                              slope_shift=round(au['slope'] - ac['slope'], 4)))


# =====================================================================
# 6) SCARCE-DATA LEARNING CURVE (real-record subsampling, no synthetic data)
# =====================================================================
def scarce_data(path, chosen, mcols, store):
    """Learning curve on REAL records: for every selected system, subsample the entries stratified
    by corrosion group (group minima preserved), refit the selected model, and evaluate on the
    held-out complement (uncensored entries). Mean +/- s.d. over SCARCE_SEEDS draws per fraction;
    the full-data group-level LOGO RMSE is printed as the reference point."""
    rows, _, _ = load_rows(path)
    subs = subsets(rows)
    print("   (real-record subsampling: stratified by corrosion group; evaluation on the held-out"
          " complement; %d draws per fraction; two-sided 95%% reference intervals are not added because" % SCARCE_SEEDS)
    print("    the quantity of interest is the mean curve, reported with its across-draw s.d.)")
    for (ds, st, metric), model in chosen.items():
        rs = subs.get((ds, st))
        if not rs:
            continue
        rsm, y, x, m, w, g, c = arrays(use_rows(rs, mcols), metric)
        if len(y) == 0 or int((~c).sum()) < 12 or len(set(g)) < 2:
            continue
        X = design(model, m, x)
        lg = logo(model, y, x, m, w, g, c) if len(set(g)) >= MIN_GROUPS_LOGO else _NOLOGO
        print("\n  [%s | %s | %s | %s]  n=%d entries (%d groups), full-data LOGO RMSE = %.3f"
              % (ds, st, metric, model, len(y), len(set(g)), lg['rmse']))
        for frac in SCARCE_FRACTIONS:
            rms, ntr, nte = [], [], []
            for seed in range(SCARCE_SEEDS):
                rng = np.random.default_rng(7919 * int(round(100 * frac)) + seed)
                tr_idx = []
                for grp in sorted(set(g)):
                    gi = np.where(g == grp)[0]
                    k = max(1, int(round(frac * len(gi))))
                    tr_idx += list(rng.choice(gi, size=min(k, len(gi)), replace=False))
                tr_idx = np.array(sorted(tr_idx))
                te_mask = np.ones(len(y), bool)
                te_mask[tr_idx] = False
                tu = te_mask & ~c
                if len(tr_idx) < 6 or not tu.any():
                    continue
                f = fit_any(X[tr_idx], y[tr_idx], w[tr_idx] / w[tr_idx].mean(), c[tr_idx])
                if f is None or f['df'] < 1:
                    continue
                e = X[tu] @ f['coef'] - y[tu]
                rms.append(math.sqrt(float((e ** 2).mean())))
                ntr.append(len(tr_idx)); nte.append(int(tu.sum()))
            if not rms:
                continue
            print("    %-16s n_train ~ %2d  ->  held-out RMSE = %.3f +/- %.3f (n_test ~ %d; %d/%d draws valid)"
                  % ('%d%% of records' % round(100 * frac), float(np.mean(ntr)), float(np.mean(rms)),
                     float(np.std(rms)), float(np.mean(nte)), len(rms), SCARCE_SEEDS))
            store.append(dict(dataset=ds, steel=st, metric=metric, model=model, fraction=frac,
                              n_train_mean=round(float(np.mean(ntr)), 1), n_test_mean=round(float(np.mean(nte)), 1),
                              rmse_mean=round(float(np.mean(rms)), 4), rmse_sd=round(float(np.std(rms)), 4),
                              n_valid_draws=len(rms), full_logo_rmse=round(lg['rmse'], 4) if lg['rmse'] == lg['rmse'] else ''))


# =====================================================================
# 7) sensitivity
# =====================================================================
def sensitivity(path, chosen, mcols):
    print("\n" + "=" * 100)
    print("7) SENSITIVITY  (chosen model; how the results change when the treatment of questionable entries / runouts / the lower branch changes)")
    full, _, _ = load_rows(path, include_all=True, include_low_branch=True)
    codes = sorted(set(r['footnote'] for r in full if r['footnote']))
    has_low = any(r['branch'] == 'low' for r in full)
    has_ro = any(r['cens'] for r in full)
    base_all, _, _ = load_rows(path)
    has_excl = len(full) != len(base_all) + sum(1 for r in full if r['branch'] == 'low')
    _, raw_all = read_table(path)
    has_amb = any((r.get('exclude_reason') or '').strip().startswith('ambiguous') for r in raw_all)
    variants = [("base (runout = censored Tobit)", dict())]
    for cd in codes:
        variants.append(("exclude note '%s'" % cd, dict(exclude_fn=(cd,))))
    if len(codes) > 1:
        variants.append(("exclude all note-coded", dict(exclude_fn=tuple(codes))))
    if has_low:
        variants.append(("INCLUDE lower branch (points below the knee)", dict(include_low_branch=True)))
    variants.append(("include all (ignore exclude_reason)", dict(include_all=True)))
    if has_amb:
        variants.append(("ambiguous record INCLUDED (censored lower bound)", dict(include_ambiguous=True)))
    variants.append(("DROP runouts (naive)", dict(drop_runouts=True)))
    out = []
    for (ds, st, metric), model in chosen.items():
        print("\n  [%s | %s | %s | %s]" % (ds, st, metric, model))
        print("  %-52s %4s %7s %7s %9s %9s" % ("variant", "n", "sigma", "LOO", "LOGO", "slope m"))
        seen = set()
        for label, kw in variants:
            rows, _, _ = load_rows(path, **kw)
            rs = subsets(rows).get((ds, st))
            if not rs:
                continue
            rsm, y, x, m, w, g, c = arrays(use_rows(rs, mcols), metric)
            sig = (len(y), int(c.sum()), round(float(y.sum()), 6))
            if sig in seen:
                continue
            seen.add(sig)
            e = evaluate(model, y, x, m, w, g, c)
            if e is None:
                continue
            mi = {'none': 1, 'parallel_lin': 2, 'slope_lin': 2, 'parallel_quad': 3, 'full_quad': 3}[model]
            print("  %-52s %4d %7.3f %7.3f %9.3f %9.2f" % (label, e['n'], e['sigma'], e['loo'], e['logo_rmse'], e['coef'][mi]))
            out.append(dict(dataset=ds, steel=st, metric=metric, model=model, variant=label, n=e['n'], sigma=round(e['sigma'], 4),
                            loo=round(e['loo'], 4), logo_rmse=round(e['logo_rmse'], 4), slope_m=round(float(e['coef'][mi]), 3)))
    return out


# =====================================================================
# 8) REPLICATION MATRIX
# =====================================================================
def replication_matrix(models_out, base_out):
    print("\n" + "=" * 100)
    print("8) REPLICATION MATRIX  (LOGO RMSE, log10 N; smaller = better)")
    print("   'corrosion helps?' = best corrosion model / none model (<=0.80 YES, <=0.95 WEAK, otherwise NO)")
    print("   the slope direction is reported only when the parallel model is not sufficient in CV -- otherwise 'n.s.' (no evidence;")
    print("   'n.s.' = the parsimony rule finds no benefit beyond the parallel model; it is a model-selection statement, not a null test)")
    by = OrderedDict()
    for r in models_out:
        by.setdefault((r['dataset'], r['steel'], r['metric']), {})[r['model']] = r

    def logo_of(d, mod):
        v = d.get(mod, {}).get('logo_rmse')
        return float('nan') if v is None else v
    rows = []
    print("  %-10s %-11s %-15s %3s %2s | %6s %8s %6s | %-13s | %-9s | %-26s | %5s" % (
        "dataset", "steel", "metric", "n", "G", "none", "parallel", "slope", "corrosion helps?", "parallel", "slope direction", "cov95"))
    for (ds, st, mt), d in by.items():
        ln, lp, ls = logo_of(d, 'none'), logo_of(d, 'parallel_lin'), logo_of(d, 'slope_lin')
        corr = [v for v in (lp, ls, logo_of(d, 'parallel_quad'), logo_of(d, 'full_quad')) if not math.isnan(v)]
        ratio = (min(corr) / ln) if (corr and not math.isnan(ln) and ln > 0) else float('nan')
        helps = 'n/a' if math.isnan(ratio) else ('YES' if ratio <= 0.80 else ('WEAK' if ratio <= 0.95 else 'NO'))
        helps_txt = "%s (x%.2f)" % (helps, ratio) if helps != 'n/a' else 'n/a'
        others = [v for v in (ls, logo_of(d, 'parallel_quad'), logo_of(d, 'full_quad')) if not math.isnan(v)]
        adequate = ''
        if not math.isnan(lp) and others:
            adequate = 'YES' if lp <= PARSIMONY_TOL * min(others + [lp]) else 'NO'
        raw_dm = ''
        if 'slope_lin' in d:
            cf = [float(v) for v in d['slope_lin']['coef'].split(';')]
            raw_dm = "%+.2f" % cf[3]
        if helps == 'NO':
            sd_txt = 'n/a (corrosion not predictive)'
        elif adequate == 'NO' and raw_dm:
            sd_txt = "m %s (%s per 10pp)" % ('rises' if float(raw_dm) > 0 else 'FALLS', raw_dm)
        else:
            sd_txt = 'n.s. (parallel suffices)'
        par = next((v for v in d.values() if v['parsimonious']), None)
        cov = par['logo_cov95'] if par else float('nan')
        n = next(iter(d.values()))['n']
        ng = next(iter(d.values())).get('n_groups', '')
        cov_txt = ("%3.0f%%%s" % (100 * cov, '⚠' if cov < 0.90 else ' ')) if not math.isnan(cov) else '  n/a'
        print("  %-10s %-11s %-15s %3d %2s | %6.3f %8.3f %6.3f | %-16s | %-9s | %-26s | %s" % (
            ds, st, mt, n, ng, ln, lp, ls, helps_txt, adequate, sd_txt, cov_txt))
        row = dict(claim='corrosion/slope', dataset=ds, steel=st, metric=mt, n=n, n_groups=ng, logo_none=ln, logo_parallel=lp, logo_slope=ls,
                   corrosion_helps=helps, ratio_best_over_none=round(ratio, 3) if not math.isnan(ratio) else '',
                   parallel_adequate=adequate, slope_change_raw=raw_dm, slope_direction=sd_txt, cov95=cov)
        if par is not None and par.get('logo_rmse_lo') not in (None, ''):
            row.update(parsimonious_model=par['model'], logo_ci_lo=par['logo_rmse_lo'], logo_ci_hi=par['logo_rmse_hi'])
        if par is not None and par.get('logo_cov95') == par.get('logo_cov95') and par.get('logo_ok'):
            cl, ch = wilson_ci(int(round(float(par['logo_cov95']) * par['logo_ok'])), par['logo_ok'])
            row.update(cov95_wilson_lo=round(cl, 3), cov95_wilson_hi=round(ch, 3), cov95_n_folds=par['logo_ok'])
        rows.append(row)
    print("  LOGO 95% bootstrap CIs for the parsimonious model of each system:")
    for (ds, st, mt), d in by.items():
        par = next((v for v in d.values() if v.get('parsimonious')), None)
        if par is not None and par.get('logo_rmse') == par.get('logo_rmse') and par.get('logo_rmse_lo') == par.get('logo_rmse_lo'):
            print("     %-10s %-11s %-15s %.3f [%.3f, %.3f]" % (ds, st, mt, float(par['logo_rmse']), float(par['logo_rmse_lo']), float(par['logo_rmse_hi'])))
    # v2.4 SYSTEM-LEVEL SUMMARY: dataset-steel is the counting unit. The (dataset, steel, metric)
    # rows above are NOT independent -- steels fitted with two metrics (e.g. Liu2021 Q460D with
    # m_rho_A AND m_rho_me) were double-counted by the old metric-row count.
    sysmap = OrderedDict()
    for r in rows:
        if r.get('claim') == 'corrosion/slope':
            sysmap.setdefault((r['dataset'], r['steel']), []).append(r.get('corrosion_helps'))
    n_metric_rows = sum(len(hs) for hs in sysmap.values())
    k_metric_yes = sum(1 for hs in sysmap.values() for h in hs if h == 'YES')
    if sysmap:
        print("  (metric-row level, rows NOT independent: %d/%d metric rows YES)" % (k_metric_yes, n_metric_rows))
    n_any = n_all = n_eval = n_na = 0
    for (ds, st), hs in sorted(sysmap.items()):
        evaluable = any(h in ('YES', 'WEAK', 'NO') for h in hs)
        if not evaluable:
            n_na += 1
            rows.append(dict(claim='system_summary', dataset=ds, steel=st, metric='%d metric(s)' % len(hs),
                             corrosion_helps='n/a'))
            print("     %-10s %-11s %d metric(s) -> n/a (no evaluable LOGO result; left out of the count)" % (ds, st, len(hs)))
            continue
        n_eval += 1
        yes_any = any(h == 'YES' for h in hs)
        yes_all = all(h == 'YES' for h in hs)
        n_any += int(yes_any)
        n_all += int(yes_all)
        rows.append(dict(claim='system_summary', dataset=ds, steel=st, metric='%d metric(s)' % len(hs),
                         corrosion_helps='YES(any)' if yes_any else ('YES(all)' if yes_all else 'NO')))
        print("     %-10s %-11s %d metric(s) -> any=%-5s all=%s" % (ds, st, len(hs), yes_any, yes_all))
    if n_eval:
        wlo, whi = wilson_ci(n_any, n_eval)
        print("  SUMMARY: corrosion improves LOGO (ratio <= 0.80) in %d/%d evaluable dataset-steel systems "
              "(any metric; Wilson 95%% CI %.0f%%..%.0f%%); all-metric YES: %d/%d; not evaluable (n/a, excluded): %d."
              % (n_any, n_eval, 100 * wlo, 100 * whi, n_all, n_eval, n_na))
    print("  (G = number of LOGO groups; the flag marks interval coverage below 90%.)")
    print("\n  (ii) average vs local corrosion metric -- best LOGO within the same steel:")
    groups = OrderedDict()
    for (ds, st, mt), d in by.items():
        best = min([v['logo_rmse'] for v in d.values() if not math.isnan(v['logo_rmse'])] or [float('nan')])
        groups.setdefault((ds, st), {})[mt] = best
    found = False
    for (ds, st), dm_ in groups.items():
        avg = {k: v for k, v in dm_.items() if METRIC_KIND.get(k) == 'average'}
        loc = {k: v for k, v in dm_.items() if METRIC_KIND.get(k) == 'local'}
        if avg and loc:
            found = True
            ba, bl = min(avg.items(), key=lambda t: t[1]), min(loc.items(), key=lambda t: t[1])
            ratio = ba[1] / bl[1]
            verdict = 'average metric sufficient (<=1.15x)' if ratio <= 1.15 else 'local metric better'
            print("     %-10s %-11s average %-12s %.3f  vs  local %-16s %.3f   ratio %.2f -> %s" % (ds, st, ba[0], ba[1], bl[0], bl[1], ratio, verdict))
            rows.append(dict(claim='average_vs_local', dataset=ds, steel=st, metric="%s|%s" % (ba[0], bl[0]), logo_none=ba[1], logo_parallel=bl[1],
                             parallel_adequate=verdict, slope_direction='ratio %.2f' % ratio))
    if not found:
        print("     (no steel carries both metric types)")
    base = [r for r in base_out if r.get('kind') == 'pooled_base']
    if base:
        print("\n  (iv) base-metal normalization (leave-one-steel-out RMSE) -- evidence: %s" % base[0].get('evidence', '?'))
        for r in base:
            print("     stress/%-4s  LOSO=%.3f  pooled σ=%.3f   [%s]" % (r['normaliser'], r['loso_rmse'], r['sigma_pooled'], r['steels']))
            rows.append(dict(claim='normaliser_base_metal', dataset='base', steel=r['steels'], metric=r['normaliser'], logo_none=r['loso_rmse'],
                             slope_direction='evidence ' + r.get('evidence', '?')))
        if base[0].get('evidence') == 'LOW':
            print("     WARNING evidence LOW: do not claim f_u/f_y normalisation from this comparison.")
    write_csv('%s_matrix.csv' % OUT_PREFIX, rows)


# =====================================================================
# Figures
# =====================================================================
def figures(subs, mcols, chosen):
    """Pipeline figures: fig1_sn_fits and fig2_logo_pred_vs_obs (all systems, per dataset).
    The summary figures fig_sn_fits / fig_logo_pred_obs are drawn by summary_figures()."""
    try:
        plt = _fig_style()
        from matplotlib.ticker import ScalarFormatter, NullFormatter
    except ImportError:
        print("\n(matplotlib missing -- figures skipped)")
        return
    keys = [k for k, rs in subs.items() if not _is_metric_free(rs, mcols)]
    if not keys:
        return

    # ---------------- Figure 1: S-N fit per dataset ----------------
    n1 = len(keys)
    ncol = min(n1, 4)
    nrow = int(math.ceil(n1 / float(ncol)))
    last = n1 - (nrow - 1) * ncol
    start = (ncol - last) // 2
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.7 * ncol, 3.7 * nrow), squeeze=False)
    targets = [(r, c) for r in range(nrow - 1) for c in range(ncol)]
    targets += [(nrow - 1, c) for c in range(start, start + last)]
    used = set(targets)
    for r in range(nrow):
        for c in range(ncol):
            if (r, c) not in used:
                axs[r][c].axis('off')
    row_left = {}
    for r, c in targets:
        row_left[r] = min(row_left.get(r, c), c)
    sf = ScalarFormatter()
    sf.set_powerlimits((-3, 4))
    for (ri, ci), k in zip(targets, keys):
        ax = axs[ri][ci]
        metric = next((mc for mc in mcols if any(not math.isnan(r['m'][mc]) for r in subs[k])), None)
        rsm, y, x, m, w, g, c = arrays(use_rows(subs[k], mcols), metric)
        if len(y) == 0:
            ax.axis('off')
            continue
        f = fit_any(design('parallel_lin', m, x), y, w, c) if len(y) > 4 else None
        cmap = plt.get_cmap('tab20')
        for gi, grp in enumerate(sorted(set(g))):
            sel = g == grp
            col = cmap(gi % 20)
            ax.scatter(10 ** x[sel & ~c], 10 ** y[sel & ~c], s=13, color=col, label=grp, zorder=3)
            if (sel & c).any():
                ax.scatter(10 ** x[sel & c], 10 ** y[sel & c], s=26, marker='>', facecolors='none',
                           edgecolors='k', linewidths=0.8, zorder=3)
            if f is not None and sel.any():
                xs = np.linspace(x.min(), x.max(), 20)
                ax.plot(10 ** xs, 10 ** (f['coef'][0] + f['coef'][1] * m[sel].mean() - f['coef'][2] * xs),
                        lw=1.1, color=col, zorder=2)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.xaxis.set_major_formatter(sf)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=9)
        ax.set_xlabel('Stress (MPa, native)', fontsize=10)
        if ci == row_left[ri]:
            ax.set_ylabel('N (cycles)', fontsize=10)
        ax.set_title('%s %s\nmetric: %s%s' % (k[0], k[1], METRIC_LABEL.get(metric, metric),
                    '   (> marks runouts)' if c.any() else ''), fontsize=10)
        n_grp = len(set(g))
        if 2 <= n_grp <= 7:
            ax.legend(fontsize=7.5, loc='best', handlelength=1.2, handletextpad=0.4,
                      borderaxespad=0.2, labelspacing=0.25)
    paths = _fig_save(fig, 'fig1_sn_fits')
    print("Figure 1 saved: %s" % ", ".join(os.path.basename(p) for p in paths))

    # ---------------- Figure 2: LOGO predicted vs observed ----------------
    n = max(len(chosen), 1)
    ncol = min(n, 5)
    nrow = int(math.ceil(n / float(ncol)))
    last = n - (nrow - 1) * ncol
    start = (ncol - last) // 2
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.7 * nrow), squeeze=False)
    targets = [(r, c) for r in range(nrow - 1) for c in range(ncol)]
    targets += [(nrow - 1, c) for c in range(start, start + last)]
    used = set(targets)
    for r in range(nrow):
        for c in range(ncol):
            if (r, c) not in used:
                axs[r][c].axis('off')
    row_left = {}
    for r, c in targets:
        row_left[r] = min(row_left.get(r, c), c)
    for (ri, ci), ((ds, st, metric), model) in zip(targets, chosen.items()):
        ax = axs[ri][ci]
        rsm, y, x, m, w, g, c = arrays(use_rows(subs[(ds, st)], mcols), metric)
        if len(y) == 0:
            ax.axis('off')
            continue
        pr, ob = [], []
        for grp in sorted(set(g)):
            te, tr = g == grp, g != grp
            f = fit_any(design(model, m[tr], x[tr]), y[tr], w[tr] / w[tr].mean(), c[tr])
            tu = te & ~c
            if f is None or not tu.any():
                continue
            pr += list(design(model, m[tu], x[tu]) @ f['coef'])
            ob += list(y[tu])
        if not ob:
            ax.axis('off')
            continue
        err = np.array(pr) - np.array(ob)
        rmse = math.sqrt(float((err ** 2).mean()))
        lo = min(min(ob), min(pr)) - 0.2
        hi = max(max(ob), max(pr)) + 0.2
        band = [lo, hi]
        ax.fill_between(band, [l - math.log10(2) for l in band], [l + math.log10(2) for l in band],
                        color='0.87', zorder=0)
        ax.plot(band, band, 'k-', lw=0.9, zorder=1)
        ax.plot(band, [l + math.log10(2) for l in band], 'k:', lw=0.7, zorder=1)
        ax.plot(band, [l - math.log10(2) for l in band], 'k:', lw=0.7, zorder=1)
        ax.scatter(ob, pr, s=13, c='#3b6db4', alpha=0.85, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect('equal')
        ax.tick_params(labelsize=9)
        ax.text(0.04, 0.94, 'RMSE = %.2f' % rmse, transform=ax.transAxes, fontsize=9.5,
                va='top', bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='0.7', alpha=0.9))
        ax.set_xlabel('Observed log$_{10}$N', fontsize=10)
        if ci == row_left[ri]:
            ax.set_ylabel('LOGO predicted\nlog$_{10}$N', fontsize=10)
        ax.set_title('%s %s\n%s (%s)' % (ds, st, METRIC_LABEL.get(metric, metric),
                    MODEL_LABEL.get(model, model)), fontsize=10)
    paths = _fig_save(fig, 'fig2_logo_pred_vs_obs')
    print("Figure 2 saved: %s" % ", ".join(os.path.basename(p) for p in paths))


# =====================================================================
# Summary figures (fig_sn_fits, fig_logo_pred_obs) -- same style as the pipeline
# figures. 9 reanalysis systems, in the display order, built with this script's own
# fit/LOGO machinery.
# =====================================================================
SUMMARY_SYSTEMS = [
    ('Liu2021',   'Q460D',      'm_rho_A',         'Liu et al. (2021) Q460D plate'),
    ('Liu2021',   'Q550E',      'm_rho_A',         'Liu et al. (2021) Q550E plate'),
    ('Jiang2018', 'HSW-Jiang',  'm_mass_loss',     'Jiang et al. (2018) wire'),
    ('Lan2018',   'HSW-Lan',    'm_mass_loss',     'Lan et al. (2018) wire'),
    ('Liu2017',   'HSW-III',    'm_mass_loss',     'Liu et al. (2017) wire'),
    ('Guo2021',   'Q690D-weld', 'm_mass_loss',     'Guo et al. (2021) Q690D weld'),
    ('Zhou2024',  'Q420',       'm_mass_loss',     'Zhou et al. (2024) Q420 plate'),
    ('Deng2022',  'HSW-Deng',   'm_mass_loss',     'Deng et al. (2022) suspender wire'),
    ('Li2021',    'HSW-Li5',    'm_pit_depth_pct', 'Li et al. (2021) bridge wire'),
]

MODEL_LABEL = {
    'none':          'baseline (no corrosion)',
    'parallel_lin':  'parallel fit',
    'slope_lin':     'slope fit',
    'parallel_quad': 'parallel quadratic fit',
    'full_quad':     'full quadratic fit',
}
METRIC_LABEL = {
    'm_rho_A':         'max. section loss $\\rho_A$ (%)',
    'm_rho_me':        'mean section loss $\\rho_{me}$ (%)',
    'm_mass_loss':     'mass loss (%)',
    'm_pit_depth_pct': 'pit depth (%)',
}
XLBL = {'amplitude': 'Stress amplitude (MPa)', 'range': 'Stress range (MPa)', 'max': 'Maximum stress (MPa)'}


def _summary_fit(subs, mcols, ds, st, metric):
    """Fit the 5 model families for one system + parsimony selection stated in advance (the model_selection rule)."""
    rs = subs.get((ds, st))
    if not rs:
        return None
    rsm, y, x, m, w, g, c = arrays(use_rows(rs, mcols), metric)
    if len(rsm) < MIN_ROWS or np.ptp(m) == 0:
        return None
    res = [e for e in (evaluate(mod, y, x, m, w, g, c) for mod in MODELS) if e is not None]
    if not res:
        return None
    best, par = pick(res)
    if par is None:
        return None
    return dict(rs=rsm, y=y, x=x, m=m, w=w, g=g, c=c, model=par['model'], coef=par['coef'],
                rmse=par['logo_rmse'], stress_def=rsm[0]['stress_def'])


def summary_figures(subs, mcols):
    """Summary figures fig_sn_fits and fig_logo_pred_obs -- the 9 reanalysis systems.
    Same fit/LOGO machinery as this script, so the figure RMSE / model selection
    match reanalysis_models.csv exactly."""
    fits = []
    for ds, st, metric, label in SUMMARY_SYSTEMS:
        f = _summary_fit(subs, mcols, ds, st, metric)
        if f is None:
            print("  [warning] %s %s (%s) could not be fitted -- panel dropped from the summary figures" % (ds, st, metric))
        else:
            f['label'] = label
            f['metric'] = metric
            fits.append(f)
    if not fits:
        print("  (summary figures skipped -- no system could be fitted)")
        return
    try:
        plt = _fig_style(summary=True)
        from matplotlib.ticker import ScalarFormatter, NullFormatter
        import matplotlib.colors as mcolors
        import matplotlib.cm as cmx
    except ImportError as e:
        print("(matplotlib missing -- summary figures skipped: %s)" % e)
        return
    n = len(fits)
    ncol = 3
    nrow = int(math.ceil(n / float(ncol)))
    sf = ScalarFormatter()
    sf.set_powerlimits((-1, 7))
    # [rev3] plain integer tick labels on the log axis: fixes the duplicated "100000"
    # tick label (ScalarFormatter rounding on log axes) flagged in review round 3.
    from matplotlib.ticker import FuncFormatter
    int_fmt = FuncFormatter(lambda v, _p: '%d' % round(v) if v >= 1 else '')

    # ---------------- fig_sn_fits: S-N fit for the 9 systems ----------------
    fig, axs = plt.subplots(nrow, ncol, figsize=(10.4, 3.1 * nrow), squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    for pi, (ax, f) in enumerate(zip(axs.ravel(), fits)):
        y, x, m, w, g, c = f['y'], f['x'], f['m'], f['w'], f['g'], f['c']
        gmean = {grp: float(m[g == grp].mean()) * 10.0 for grp in sorted(set(g))}
        vmin, vmax = min(gmean.values()), max(gmean.values())
        if vmax - vmin < 1e-9:
            vmax = vmin + 1.0
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        cmap = plt.get_cmap('viridis')
        model = f['model']
        # [rev3] fit the selected model whatever it is, so panels whose selected family is
        # the no-corrosion baseline (Guo 2021 weld, Li 2021 bridge wire) also show their curve.
        ffull = fit_any(design(model, m, x), y, w, c)
        for grp in sorted(set(g)):
            sel = g == grp
            col = cmap(norm(gmean[grp]))
            ax.scatter(10 ** x[sel & ~c], 10 ** y[sel & ~c], s=16, color=col, zorder=3, linewidths=0)
            if (sel & c).any():
                ax.scatter(10 ** x[sel & c], 10 ** y[sel & c], s=26, marker='^', color=col,
                           edgecolors='k', linewidths=0.5, zorder=4)
            if model != 'none' and sel.any():
                xs = np.linspace(x.min(), x.max(), 30)
                Xd = design(model, np.full_like(xs, m[sel].mean()), xs)
                ax.plot(10 ** xs, 10 ** (Xd @ ffull['coef']), lw=1.0, color=col, zorder=2)
        if model == 'none':
            # single no-corrosion baseline curve (one line, neutral colour)
            xs = np.linspace(x.min(), x.max(), 60)
            Xd = design('none', np.zeros_like(xs), xs)
            ax.plot(10 ** xs, 10 ** (Xd @ ffull['coef']), lw=1.0, color='0.35', zorder=2)
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(int_fmt)
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(XLBL.get(f['stress_def'], 'Stress (MPa, native)'))
        if pi % ncol == 0:
            ax.set_ylabel('Life $N$ (cycles)')
        ax.set_title(f['label'], pad=5)
        ax.text(0.04, 0.06, MODEL_LABEL[model], transform=ax.transAxes, fontsize=9,
                style='italic', va='bottom')
        sm = cmx.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cl = plt.colorbar(sm, ax=ax, fraction=0.055, pad=0.03)
        cl.set_label(METRIC_LABEL.get(f.get('metric', ''), ''), fontsize=8.5)
        cl.ax.tick_params(labelsize=8)
    paths = _fig_save(fig, 'fig_sn_fits')
    print("Figure saved: %s" % ", ".join(os.path.basename(p) for p in paths))

    # ---------------- fig_logo_pred_obs: LOGO predicted vs observed ----------------
    fig, axs = plt.subplots(nrow, ncol, figsize=(11.0, 3.2 * nrow), squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    for pi, (ax, f) in enumerate(zip(axs.ravel(), fits)):
        y, x, m, w, g, c = f['y'], f['x'], f['m'], f['w'], f['g'], f['c']
        model = f['model']
        pr, ob, gr = [], [], []
        for grp in sorted(set(g)):
            te, tr = g == grp, g != grp
            ff = fit_any(design(model, m[tr], x[tr]), y[tr], w[tr] / w[tr].mean(), c[tr])
            tu = te & ~c
            if ff is None or not tu.any():
                continue
            pr += list(design(model, m[tu], x[tu]) @ ff['coef'])
            ob += list(y[tu])
            gr += [grp] * int(tu.sum())
        if not ob:
            ax.axis('off')
            continue
        pr, ob = np.array(pr), np.array(ob)
        err = pr - ob
        rmse = math.sqrt(float((err ** 2).mean()))
        lo = min(min(ob), min(pr)) - 0.25
        hi = max(max(ob), max(pr)) + 0.25
        band = [lo, hi]
        ax.fill_between(band, [l - math.log10(2) for l in band], [l + math.log10(2) for l in band],
                        color='#cfe0f2', zorder=0)
        ax.plot(band, band, '--', color='0.35', lw=1.1, zorder=1)
        pct = {grp: float(m[g == grp].mean()) * 10.0 for grp in set(gr)}
        vmin, vmax = min(pct.values()), max(pct.values())
        if vmax - vmin < 1e-9:
            vmax = vmin + 1.0
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        cmap = plt.get_cmap('viridis')
        cols = cmap(norm(np.array([pct[grp] for grp in gr])))
        ax.scatter(ob, pr, s=22, c=cols, zorder=3, linewidths=0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect('equal')
        ax.text(0.05, 0.93, 'RMSE %.3f' % rmse, transform=ax.transAxes, fontsize=10, va='top',
                bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='0.5', alpha=0.95))
        ax.set_xlabel('Observed log$_{10}N$')
        if pi % ncol == 0:
            ax.set_ylabel('LOGO predicted\nlog$_{10}N$')
        ax.set_title(f['label'], pad=5)
        sm = cmx.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cl = plt.colorbar(sm, ax=ax, fraction=0.055, pad=0.03)
        cl.set_label('corrosion level (%)', fontsize=8.5)
        cl.ax.tick_params(labelsize=8)
        print('    LOGO %-34s %-12s RMSE=%.3f (%d pts)' % (f['label'], model, rmse, len(ob)))
    paths = _fig_save(fig, 'fig_logo_pred_obs')
    print("Figure saved: %s" % ", ".join(os.path.basename(p) for p in paths))


def write_csv(path, rows):
    if not rows:
        return
    _ensure_dirs()
    path = os.path.join(RESULTS_DIR, path)
    keys = list(OrderedDict((k, 0) for r in rows for k in r).keys())
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print("Saved: %s" % path)


# =====================================================================
# 9) ROUND-3 REVISION EXTRAS  (formerly the separate 5_revision_extras.py --
#    merged into this script so that the whole pipeline lives in the four
#    numbered scripts; the framework-figure generator stays a separate file)
# =====================================================================
def revision_extras(subs, mcols, path):
    """Round-3 reviewer computations; writes Results/revision_extras.csv.

    E1  matched transfer ratios: per-study own-error = parallel_lin, mass-loss metric,
        harmonised (R=0.5) stress basis, LOGO by corrosion group, runouts excluded --
        the same model family, metric, stress basis and specimen set as the transfer numerator.
    E2  Jiang transfer row on the matched 18-record set (uncorroded reference row removed
        everywhere: pool refit without it, held-out prediction on the 18).
    E3  duplication audit, stratified: Razmkhah {S355} vs {S355 + S690 copies} and
        {S235 pool} vs {+ S460 copies} (model 'none', native basis).
    E4  Xue/Jiang uncleaned arm with JOINT duplicate folds (Xue group + Jiang counterpart
        held out together) -- removes the leakage the reviewer suspected in the 0.136 LOGO.
    E5  "750,97" sensitivity, three readings: censored 75,097 / point 75,097 / point 750,970.
    E6  29-specimen aggregate for the refitted law (in-domain + out-of-domain); needs
        Results/real_validation.csv (written by `python 3_train_models.py --realval`) --
        skipped with a note when that file is absent.

    Reads Results/reanalysis_transfer.csv (written earlier in the same run) for the E1
    transfer numerators. Runs automatically at the end of main() in the default mode
    (not with --include-all / --drop-runouts / --exclude-fn / --include-low-branch).
    """
    import pandas as pd
    p = print
    OUT = []
    p('\n' + '=' * 90)
    p('ROUND-3 REVISION EXTRAS (E1-E6; formerly the separate 5_revision_extras.py)')

    # ------------------------------------------------------------------
    # E1 matched transfer ratios
    # ------------------------------------------------------------------
    p('\n' + '=' * 90)
    p('E1) MATCHED TRANSFER RATIOS (own error = parallel_lin, mass loss, harmonised R=0.5, LOGO by group, runouts excluded)')
    metric = 'm_mass_loss'
    keys = []
    for k, rs in subs.items():
        vals = [r['m'][metric] for r in rs if not math.isnan(r['m'].get(metric, float('nan')))]
        if len(vals) < MIN_ROWS or (max(vals) - min(vals)) == 0:
            continue
        if any(math.isnan(r['S_h']) for r in rs if not math.isnan(r['m'].get(metric, float('nan')))):
            continue
        keys.append(k)
    p('  studies in the harmonised mass-loss pool: %s' % ', '.join('%s %s' % k for k in keys))

    # the transfer numerators come from the study-to-study transfer block written just above
    tr = pd.read_csv(os.path.join(RESULTS_DIR, '%s_transfer.csv' % OUT_PREFIX))
    trm = tr[(tr.kind == 'study_transfer') & (tr.metric == 'm_mass_loss') & (tr.normaliser == 'raw')]
    trnum = {}
    for _, r in trm.iterrows():
        trnum[r['held_out']] = (r['n'], r['rmse'])

    matched_rows = []
    for k in keys:
        tag = '%s %s' % k
        if tag not in trnum:
            continue
        n_tr, rm_tr = trnum[tag]
        # matched own error: this study alone, parallel, harmonised, LOGO by group, runouts excluded from scoring
        rsm, y, x, m, w, g, c = arrays(subs[k], metric, 'raw', 'harmonised')
        uu = ~c
        lg = logo('parallel_lin', y[uu], x[uu], m[uu], w[uu], g[uu], c[uu])
        own = lg['rmse']
        ratio = rm_tr / own if own == own and own > 0 else float('nan')
        p('  %-28s transfer n=%3d RMSE=%.3f | matched own LOGO n=%3d RMSE=%.3f | ratio %.2f' % (tag, n_tr, rm_tr, int(uu.sum()), own, ratio))
        matched_rows.append(dict(kind='matched_transfer', study=tag, transfer_n=n_tr, transfer_rmse=rm_tr,
                                 matched_own_n=int(uu.sum()), matched_own_logo=round(own, 4), matched_ratio=round(ratio, 2)))
    ok = [r for r in matched_rows if r['matched_ratio'] == r['matched_ratio']]
    vals = sorted(r['matched_ratio'] for r in ok)
    p('  matched ratios: %s | median %.2f | range %.1f-%.1f' % (
        ['%.2f' % v for v in vals], (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2 if len(vals) % 2 == 0 else vals[len(vals) // 2],
        min(vals), max(vals)))
    OUT += matched_rows

    # ------------------------------------------------------------------
    # E2 Jiang transfer on matched 18-record subset
    # ------------------------------------------------------------------
    p('\n' + '=' * 90)
    p('E2) BRIDGE-WIRE TRANSFER ROW WITH THE UNCORRODED ROW REMOVED (matched n=18)')
    jk = ('Jiang2018', 'HSW-Jiang')
    pool_keys = [k for k in keys]
    rows_j = subs[jk]
    p('  Jiang records in pool: %d (uncorroded J-0 rows: %d)' % (len(rows_j), sum(1 for r in rows_j if r['group'] == 'J-0')))
    # rebuild pool without the uncorroded row of Jiang
    subs2 = dict(subs)
    rest_rows = []
    for k in pool_keys:
        rr = subs[k]
        if k == jk:
            rr = [r for r in rr if r['group'] != 'J-0']
        rest_rows.append((k, rr))
    pl = {'ys': [], 'xs': [], 'ms': [], 'ws': [], 'cs': [], 'gs': []}
    for k, rr in rest_rows:
        rsm, y, x, m, w, g, c = arrays(rr, metric, 'raw', 'harmonised')
        if len(y) == 0:
            continue
        tagg = '%s|%s' % k
        pl['ys'].append(y); pl['xs'].append(x); pl['ms'].append(m); pl['ws'].append(w); pl['cs'].append(c)
        pl['gs'].append(np.array([tagg] * len(y)))
    y = np.concatenate(pl['ys']); x = np.concatenate(pl['xs']); m = np.concatenate(pl['ms'])
    w = np.concatenate(pl['ws']); c = np.concatenate(pl['cs']); g = np.concatenate(pl['gs'])
    w = w / w.mean()
    tag = '%s|%s' % jk
    te = g == tag; tr_ = ~te
    tu = te & ~c
    f = fit_any(design('parallel_lin', m[tr_], x[tr_]), y[tr_], w[tr_] / w[tr_].mean(), c[tr_])
    e = design('parallel_lin', m[tu], x[tu]) @ f['coef'] - y[tu]
    rm = math.sqrt(float((e ** 2).mean()))
    p('  transfer RMSE on n=%d (matched set): %.3f (shipped value on n=19: %.3f)' % (int(tu.sum()), rm, trnum.get('%s %s' % jk, (0, float('nan')))[1]))
    OUT.append(dict(kind='jiang_matched_transfer', study='Jiang2018 HSW-Jiang', transfer_n=int(tu.sum()),
                    transfer_rmse=round(rm, 4)))

    # ------------------------------------------------------------------
    # E3 stratified duplication audit (Razmkhah)
    # ------------------------------------------------------------------
    p('\n' + '=' * 90)
    p('E3) STRATIFIED DUPLICATION AUDIT (Razmkhah, model none, native basis)')
    clean_rows, _, _ = load_rows(path)
    unclean_rows, _, _ = load_rows(path, restore_dup=True)
    clean_subs = subsets(clean_rows)
    unclean_subs = subsets(unclean_rows)

    def audit_arm(label, keys_c, subs_c, keys_u, subs_u, model='none', metric=None):
        for arm, ks, sd_ in (('cleaned', keys_c, subs_c), ('uncleaned', keys_u, subs_u)):
            pl = _pool_arrays(sd_, ks, metric, 'raw', 'native', level='group')
            if pl is None:
                p('  %s %s: empty' % (label, arm)); continue
            y, x, m, w, g, c = pl
            f = fit_any(design(model, m, x), y, w, c)
            si = SLOPE_IDX[model]
            se = math.sqrt(max(f['s2'] * float(f['V'][si, si]), 0.0))
            t = tq(f['df'])
            hw = t * se
            lg = logo(model, y, x, m, w, g, c)
            p('  %-24s %-10s n=%3d (%2d censored, %d folds): slope %.2f +/-%.2f | sigma %.3f | LOGO %s' % (
                label, arm, len(y), int(c.sum()), len(set(g)), f['coef'][si], hw, math.sqrt(f['s2']),
                ('%.3f' % lg['rmse']) if lg['rmse'] == lg['rmse'] else 'n/a (<3 folds)'))
            OUT.append(dict(kind='strat_audit', family=label, arm=arm, n=len(y), n_cens=int(c.sum()),
                            slope=round(float(f['coef'][si]), 3), hw=round(hw, 3), sigma=round(math.sqrt(f['s2']), 4),
                            logo=round(lg['rmse'], 4) if lg['rmse'] == lg['rmse'] else '',
                            folds=len(set(g))))

    s235 = tuple([('Razmkhah2023', 'S235-10mm'), ('Razmkhah2023', 'S235-8mm'), ('Razmkhah2023', 'S235-12mm'),
                  ('Razmkhah2023', 'S235-15mm'), ('Razmkhah2023', 'S235-20mm')])
    s355 = (('Razmkhah2023', 'S355-10mm'),)
    s460 = (('Razmkhah2023', 'S460-10mm'),)
    s690 = (('Razmkhah2023', 'S690-10mm'),)
    audit_arm('S355-10mm', s355, clean_subs, s355 + s690, unclean_subs)
    audit_arm('S235 pool', s235, clean_subs, s235 + s460, unclean_subs)

    # ------------------------------------------------------------------
    # E4 Xue/Jiang uncleaned arm with JOINT duplicate folds
    # ------------------------------------------------------------------
    p('\n' + '=' * 90)
    p('E4) XUE/JIANG UNCLEANED AUDIT WITH JOINT DUPLICATE FOLDS (parallel_lin, mass loss, native)')
    unc = unclean_subs
    keys_u = [('Jiang2018', 'HSW-Jiang'), ('Xue2020', 'HSW-Xue')]
    pl = _pool_arrays(unc, keys_u, 'm_mass_loss', 'raw', 'native', level='group')
    y, x, m, w, g, c = pl
    p('  uncleaned n=%d, groups=%d' % (len(y), len(set(g))))
    # shipped (separate) folds:
    lg_sep = logo('parallel_lin', y, x, m, w, g, c)
    p('  separate folds (as shipped): LOGO = %.3f' % lg_sep['rmse'])
    # joint folds: map Xue X-* group i to Jiang J-* group i
    gmap = {'X-15d': 'J-A', 'X-30d': 'J-B', 'X-45d': 'J-C', 'X-60d': 'J-D', 'X-75d': 'J-E', 'X-90d': 'J-F'}
    g2 = np.array([gg.split('|')[0] + '|' + (gmap.get(gg.split('|')[2], gg.split('|')[2])) if 'Xue' in gg else gg for gg in g])
    lg_joint = logo('parallel_lin', y, x, m, w, g2, c)
    p('  joint duplicate folds:        LOGO = %.3f' % lg_joint['rmse'])
    # also joint folds + parallel arm details
    f = fit_any(design('parallel_lin', m, x), y, w, c)
    si = SLOPE_IDX['parallel_lin']
    se = math.sqrt(max(f['s2'] * float(f['V'][si, si]), 0.0))
    t = tq(f['df'])
    p('  slope %.2f +/-%.2f | sigma %.3f' % (f['coef'][si], t * se, math.sqrt(f['s2'])))
    OUT.append(dict(kind='joint_fold_audit', arm='uncleaned_separate', logo=round(lg_sep['rmse'], 4)))
    OUT.append(dict(kind='joint_fold_audit', arm='uncleaned_joint', logo=round(lg_joint['rmse'], 4)))

    # ------------------------------------------------------------------
    # E5 "750,97" three readings
    # ------------------------------------------------------------------
    p('\n' + '=' * 90)
    p('E5) AMBIGUOUS "750,97" RECORD: THREE READINGS (Q550E, rho_A, parallel_lin LOGO)')
    amb = [r for r in pd.read_csv(path).to_dict('records') if str(r.get('exclude_reason', '')).startswith('ambiguous')]
    p('  ambiguous rows: %s' % [(r['specimen'], r['S'], r['group']) for r in amb])
    a0 = amb[0]
    base_rm = {}
    for mod in ['parallel_lin', 'none']:
        rsm, y, x, m, w, g, c = arrays(subs[('Liu2021', 'Q550E')], 'm_rho_A', 'raw', 'native')
        lg = logo(mod, y, x, m, w, g, c)
        base_rm[mod] = lg['rmse']
    p('  base (29 records): parallel LOGO = %.4f' % base_rm['parallel_lin'])
    for label, N_val, as_runout in (('censored lower bound 75,097', 75097, True),
                                    ('point 75,097', 75097, False),
                                    ('point 750,970', 750970, False)):
        # build the restored record in raw row form
        row = dict(a0)
        row['N'] = N_val
        row['runout'] = '1' if as_runout else '0'
        row['exclude_reason'] = ''
        # restore = append to the Q550E subset (m_rho_A present)
        rest = subs[('Liu2021', 'Q550E')]
        r2 = dict(dataset='Liu2021', steel='Q550E', group=row['group'], specimen=row['specimen'],
                  n_rep=_pos(_f(row['n_rep'])), S=_f(row['S']), S_h=to_range_at_R(_f(row['S']), row['stress_def'], _f(row['R']), _f(row['f_u'])),
                  stress_def=row['stress_def'], R=_f(row['R']), N=N_val, cens=as_runout,
                  f_u=_f(row['f_u']), f_y=_f(row.get('f_y')), footnote='', branch='',
                  m={mc: _f(row.get(mc)) for mc in mcols})
        rsm, y, x, m, w, g, c = arrays(rest + [r2], 'm_rho_A', 'raw', 'native')
        lg = logo('parallel_lin', y, x, m, w, g, c)
        p('  %-28s -> LOGO = %.4f' % (label, lg['rmse']))
        OUT.append(dict(kind='ambiguous_check', variant=label, logo=round(lg['rmse'], 4)))

    # ------------------------------------------------------------------
    # E6 29-specimen aggregate
    # ------------------------------------------------------------------
    rv_path = os.path.join(RESULTS_DIR, 'real_validation.csv')
    if os.path.exists(rv_path):
        p('\n' + '=' * 90)
        p('E6) LAW ON ALL 29 REAL SPECIMENS (in-domain + out-of-grid)')
        rv = pd.read_csv(rv_path)
        e = rv['law_pred'] - rv['log10N_real']
        rm = float(np.sqrt((e ** 2).mean()))
        w2 = int((np.abs(e) <= math.log10(2)).sum())
        lo2, hi2 = wilson_ci(w2, len(e))
        bias = float(e.mean())
        p('  RMSE = %.3f | within x2 = %d/29 (%.1f%%; Wilson %.1f-%.1f%%) | bias (pred - obs) = %+.4f' % (
            rm, w2, 100 * w2 / len(e), 100 * lo2, 100 * hi2, bias))
        OUT.append(dict(kind='law_all29', rmse=round(rm, 4), within2=w2, n=len(e), wilson_lo=round(100 * lo2, 1),
                        wilson_hi=round(100 * hi2, 1), bias=round(bias, 4)))
    else:
        p('\n(E6 skipped: Results/real_validation.csv not found -- run `python 3_train_models.py --realval` first;')
        p(' the law_all29 row is then added to Results/revision_extras.csv on the next run of this script.)')

    # ------------------------------------------------------------------
    _ensure_dirs()
    out_path = os.path.join(RESULTS_DIR, 'revision_extras.csv')
    with open(out_path, 'w', newline='', encoding='utf-8') as fh:
        keys_ = sorted({k for r in OUT for k in r})
        w = csv.DictWriter(fh, fieldnames=keys_)
        w.writeheader()
        for r in OUT:
            w.writerow({k: r.get(k, '') for k in keys_})
    p('Saved: %s' % out_path)


# =====================================================================
# 10) SCATTER VS CORROSION  (is the residual scatter constant, or does corrosion widen it?)
# =====================================================================
# Statistics references:
#   - Censored Gaussian likelihood (a runout = lower bound on log10 N): Tobin, J. (1958),
#     "Estimation of relationships for limited dependent variables", Econometrica 26(1):24-36
#     (the same Tobit construction as fit_tobit() above).
#   - Likelihood-ratio test for nested models, large sample: Wilks, S.S. (1938), "The
#     large-sample distribution of the likelihood ratio for testing composite hypotheses",
#     Annals of Mathematical Statistics 9(1):60-62.
#   - AIC: Akaike, H. (1974), "A new look at the statistical model identification",
#     IEEE Transactions on Automatic Control 19(6):716-723.
#   - Rank correlation: Spearman, C. (1904), "The proof and measurement of association between
#     two things", American Journal of Psychology 15(1):72-101.
# Variance model (stated in advance, a design choice -- not a law from the literature):
#     sd_i = s0 * g(rho_i) / sqrt(w_i),  g = 1 + k*(rho_i/10)   [linear form]
#     or                                  g = exp(k2*(rho_i/10)) [log-linear sensitivity form]
# where rho_i is the corrosion metric in percentage points and rho/10 is the same scaling as
# arrays() uses everywhere in this script. k is the fractional change of the residual scatter
# per +10 percentage points of corrosion. k = 0 is the constant-sigma model used in all other
# blocks; the two models are nested, so the likelihood-ratio statistic has 1 degree of freedom.
# Both variance forms are reported so no conclusion rests on the chosen functional form.
def _hetero_nll(X, y, w, c, msc, th, form=None):
    """Negative log-likelihood of the (Tobit-capable) heteroscedastic model.
    sd_i = s0 * g(m_i) / sqrt(w_i); g = 1 (form=None), 1 + k*m (form='lin') or exp(k*m) (form='log')."""
    n, p = X.shape
    # numerically safe guard: BFGS line searches (especially on degenerate bootstrap
    # resamples) can step log(s0) far outside any sane range; exp() of it would raise
    # OverflowError. Anything outside [-100, 100] means s0 outside [e-100, e+100],
    # i.e. a degenerate fit -- rejected with a flat wall penalty (finite, so the line
    # search can backtrack instead of crashing). NaN also fails the range test.
    lp = float(th[p])
    if not (-100.0 <= lp <= 100.0):
        return 1e12
    b, s0 = th[:p], math.exp(lp)
    k = float(th[p + 1]) if len(th) > p + 1 else 0.0
    # stated numerical constraint: k in [-2, 10] -- beyond this the one-parameter variance law is
    # degenerate on these data (the scatter would have to shrink to nothing or grow >11x per unit
    # of the scaled metric); the bound is part of the stated model, identical in fit and bootstrap.
    if form is not None and not (-2.0 <= k <= 10.0):
        return 1e12
    if form is None:
        g = np.ones_like(msc)
    elif form == 'lin':
        g = 1.0 + k * msc
    else:
        g = np.exp(np.clip(k * np.asarray(msc, float), -700.0, 700.0))
    if (not np.all(np.isfinite(g))) or (g <= 1e-9).any():
        return 1e12
    sd = (s0 * g) / np.sqrt(w)
    z = (y - X @ b) / sd
    if c.any():
        ll = np.where(c, log_ndtr(-z), -0.5 * z * z - np.log(sd) - 0.9189385332046727)
    else:
        ll = -0.5 * z * z - np.log(sd) - 0.9189385332046727
    val = -float(ll.sum())
    return val if np.isfinite(val) else 1e12


def _hetero_fit(X, y, w, c, msc, form=None):
    """Fit the constant-sigma (form=None) or the one-parameter heteroscedastic model by BFGS from
    several starts; returns None when the fit fails. Both arms are fitted by the same MLE so the
    likelihood-ratio comparison is like-for-like."""
    n, p = X.shape
    r0 = minimize(lambda th: _hetero_nll(X, y, w, c, msc, th, None), np.r_[np.zeros(p), 0.0], method='BFGS')
    if not (np.isfinite(r0.fun) and r0.fun < 1e11):
        return None
    if form is None:
        return dict(nll=float(r0.fun), coef=np.asarray(r0.x[:p], float), s0=math.exp(r0.x[p]), k=0.0, npar=p + 1)
    best = None
    for k0 in (0.0, 0.5, -0.25):
        r1 = minimize(lambda th: _hetero_nll(X, y, w, c, msc, th, form), np.r_[r0.x, k0], method='BFGS')
        if np.isfinite(r1.fun) and r1.fun < 1e11 and (best is None or r1.fun < best.fun):
            best = r1
    if best is None:
        return None
    return dict(nll=float(best.fun), coef=np.asarray(best.x[:p], float), s0=math.exp(best.x[p]),
                k=float(best.x[p + 1]), npar=p + 2)


def scatter_vs_corrosion(path, chosen, mcols, store, make_figs=True):
    rows, _, _ = load_rows(path)
    subs = subsets(rows)
    print("\n" + "=" * 100)
    print("10) SCATTER VS CORROSION  (does the residual scatter grow with the corrosion level?)")
    print("    variance model: sd_i = s0*(1 + k*rho_i/10)/sqrt(w_i); k = 0 is the constant-sigma model;")
    print("    nested LRT, 1 df (Wilks 1938); AIC (Akaike 1974); log-linear variant fitted as sensitivity.")
    forest, curves = [], []
    for (ds, st, metric), model in chosen.items():
        rs = subs.get((ds, st))
        if not rs:
            continue
        rsm, y, x, m, w, g, c = arrays(use_rows(rs, mcols), metric)
        if len(y) < SCAT_MIN_N or len(set(g)) < SCAT_MIN_GROUPS or np.ptp(m) == 0:
            continue
        X = design(model, m, x)
        f0 = _hetero_fit(X, y, w, c, m, None)
        f1 = _hetero_fit(X, y, w, c, m, 'lin')
        f2 = _hetero_fit(X, y, w, c, m, 'log')
        if f0 is None or f1 is None:
            continue
        stat = max(2.0 * (f0['nll'] - f1['nll']), 0.0)
        pval = float(_st.chi2.sf(stat, 1)) if _st is not None else float('nan')
        aic0 = 2 * f0['npar'] + 2 * f0['nll']
        aic1 = 2 * f1['npar'] + 2 * f1['nll']
        aic2 = (2 * f2['npar'] + 2 * f2['nll']) if f2 is not None else float('nan')
        rng = np.random.default_rng(SCAT_BOOT_SEED)
        ks = []
        for _ in range(SCAT_BOOT_N):
            idx = rng.integers(0, len(y), len(y))
            fb = _hetero_fit(X[idx], y[idx], w[idx], c[idx], m[idx], 'lin')
            if fb is not None:
                ks.append(fb['k'])
        k_lo = k_hi = float('nan')
        if len(ks) >= 100:
            k_lo, k_hi = (float(v) for v in np.percentile(ks, [2.5, 97.5]))
        tag = '%s %s (%s)' % (ds, st, metric)
        print("  %-34s model=%-12s n=%3d: sigma0=%.3f | k_lin=%+.3f [%.3f, %.3f] | LRT=%5.1f p=%s | AIC %.1f/%.1f/%s"
              % (tag, model, len(y), f0['s0'], f1['k'], k_lo, k_hi, stat,
                 ('%.3g' % pval) if pval == pval else 'n/a', aic0, aic1,
                 ('%.1f' % aic2) if aic2 == aic2 else 'n/a'))
        if pval == pval and pval < 0.05:
            verdict = 'scatter GROWS with corrosion' if f1['k'] > 0 else 'scatter SHRINKS with corrosion'
        else:
            verdict = 'constant scatter (n.s. at 5%)'
        print("      -> %s" % verdict)
        store.append(dict(kind='hetero_test', dataset=ds, steel=st, metric=metric, model=model, n=len(y),
                          n_groups=len(set(g)), sigma0=round(f0['s0'], 4), k_linear=round(f1['k'], 4),
                          k_boot_lo=round(k_lo, 4), k_boot_hi=round(k_hi, 4), lrt_stat=round(stat, 2),
                          lrt_p=('%g' % pval) if pval == pval else '',
                          aic_const=round(aic0, 2), aic_lin=round(aic1, 2),
                          aic_log=round(aic2, 2) if aic2 == aic2 else '', verdict=verdict))
        forest.append((tag, f1['k'], k_lo, k_hi))
        res = y - X @ f0['coef']
        gs = []
        for grp in sorted(set(g)):
            sel = g == grp
            if int(sel.sum()) < 2:
                continue
            sg = math.sqrt(float((w[sel] * res[sel] ** 2).sum() / w[sel].sum()))
            gs.append((float(m[sel].mean()) * 10.0, sg, int(sel.sum())))
            store.append(dict(kind='group_sigma', dataset=ds, steel=st, metric=metric, group=grp,
                              rho_pct=round(gs[-1][0], 2), n=int(sel.sum()), sigma=round(sg, 4)))
        if len(gs) >= SCAT_MIN_GROUPS and _st is not None:
            sr, sp = _st.spearmanr([t[0] for t in gs], [t[1] for t in gs])
            store.append(dict(kind='group_sigma_spearman', dataset=ds, steel=st, metric=metric,
                              spearman_rho=round(float(sr), 3), p=('%g' % float(sp)) if sp == sp else '',
                              n_groups=len(gs)))
            curves.append(('%s %s' % (ds, st), gs))
    if _st is None:
        print("  (scipy missing -- LRT/Spearman p-values unavailable; fits still reported.)")
    print("  interpretation: k > 0 with a small LRT p-value means corrosion widens the scatter -- the")
    print("  assumption of a constant sigma (used by every S-N fit and safety factor) would then fail.")
    if make_figs and forest:
        try:
            plt = _fig_style(summary=True)
        except ImportError:
            return
        fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.3), squeeze=False)
        ax = axs[0][0]
        ys = np.arange(len(forest))[::-1]
        for yy, (tag, k, lo, hi) in zip(ys, forest):
            if lo == lo:
                ax.plot([lo, hi], [yy, yy], color='#3b6db4', lw=1.4)
            ax.plot([k], [yy], 'o', color='#1f3a93', ms=5)
        ax.axvline(0.0, ls='--', color='0.5', lw=0.9)
        ax.set_yticks(list(ys))
        ax.set_yticklabels([t[0] for t in forest], fontsize=8)
        ax.set_xlabel('k  (fractional sigma change per +10 pp corrosion)')
        ax.set_title('(a) variance parameter k, bootstrap 95% CI', fontweight='bold', fontsize=10)
        ax = axs[0][1]
        for lab, gs in curves:
            gs = sorted(gs)
            s0g = gs[0][1] if gs[0][1] > 0 else 1.0
            ax.plot([t[0] for t in gs], [t[1] / s0g for t in gs], marker='o', ms=3.5, lw=1.1, label=lab)
        ax.set_xlabel('corrosion level (%)')
        ax.set_ylabel('group sigma / sigma at lowest level')
        ax.set_title('(b) per-group scatter (relative)', fontweight='bold', fontsize=10)
        ax.legend(fontsize=6.5, ncol=2, loc='best')
        _fig_save(fig, 'fig_scatter_vs_corrosion')
        print("  figure saved: Figures/fig_scatter_vs_corrosion.png/.pdf")


# =====================================================================
# 11) STRENGTH/GEOMETRY/MEASURE DECOMPOSITION  (what orders the corrosion benefit?)
# =====================================================================
# Question: the corrosion benefit (LOGO improvement from adding the corrosion metric) differs
# wildly between steels. What orders it -- tensile strength f_u, specimen geometry, or the
# corrosion measure? The effect size per system comes from the replication-matrix rule
# (imp = none-LOGO / best-corrosion-LOGO); the geometry class comes from GEOMETRY_CLASS above
# (name-provenance only). Statistics: Spearman rank correlation (Spearman 1904; see block 10)
# with leave-one-steel-out stability -- with n ~ 10 steels no correlation claim is made from a
# single number; the reported range shows how fragile it is.
# Lineage discipline: the duplication-flagged steels (Razmkhah S460/S690) are excluded from the
# default fits by exclude_reason and therefore never enter this table (the audit's own output).
def _system_table(models_out):
    """Per (dataset, steel, metric): the 'none' row, the parsimonious row, and the replication-
    matrix effect size imp = none-LOGO / best-corrosion-LOGO (the same rule as block 8)."""
    by = OrderedDict()
    for r in models_out:
        by.setdefault((r['dataset'], r['steel'], r['metric']), {})[r['model']] = r
    out = OrderedDict()
    for key, d in by.items():
        none_row = d.get('none')
        par = next((v for v in d.values() if v.get('parsimonious')), None)
        if none_row is None:
            continue
        ln = none_row['logo_rmse']
        corr = [v['logo_rmse'] for mk, v in d.items() if mk != 'none' and v['logo_rmse'] == v['logo_rmse']]
        if corr and (ln == ln and ln > 0):
            out[key] = dict(imp=1.0 / (min(corr) / ln), none=ln, best=min(corr), par=par, none_row=none_row)
        else:
            out[key] = dict(imp=float('nan'), none=ln, best=float('nan'), par=par, none_row=none_row)
    return out


def strength_geometry_decomp(subs, mcols, models_out, store, make_figs=True):
    print("\n" + "=" * 100)
    print("11) STRENGTH / GEOMETRY / MEASURE DECOMPOSITION  (what orders the corrosion benefit?)")
    print("    effect size imp = none-LOGO / best-corrosion-LOGO per steel (best metric of that steel);")
    print("    Spearman(f_u, imp) with leave-one-steel-out stability; geometry from GEOMETRY_CLASS.")
    eff = _system_table(models_out)
    best_per_steel = OrderedDict()
    for key, v in eff.items():
        if v['imp'] != v['imp']:
            continue
        st = key[1]
        if st not in best_per_steel or v['imp'] > best_per_steel[st][1]['imp']:
            best_per_steel[st] = (key, v)
    table = []
    for st, (key, v) in sorted(best_per_steel.items()):
        ds, _, mt = key
        rs = subs.get((ds, st), [])
        f_u = next((r['f_u'] for r in rs if r['f_u'] == r['f_u']), float('nan'))
        geo = GEOMETRY_CLASS.get((ds, st), 'unknown')
        par, none_row = v['par'], v['none_row']
        m0 = kd_sigma = F = rho_ref = float('nan')
        if none_row.get('coef'):
            m0 = float(none_row['coef'].split(';')[1])          # y = a - m*x (design 'none'): coef[1] = m
        if par is not None and par.get('coef') and len(rs):
            coef = [float(t) for t in par['coef'].split(';')]
            use = use_rows(rs, mcols)
            vals = [r['m'][mt] for r in use if not math.isnan(r['m'][mt])]
            rsm, y, x, m, w, g, c = arrays(use, mt)
            if vals and len(y):
                rho_ref = float(np.median(vals))                 # median corrosion level of this steel (%)
                x_med = float(np.median(x))
                d_vec = (design(par['model'], np.array([rho_ref / 10.0]), np.array([x_med]))
                         - design(par['model'], np.array([0.0]), np.array([x_med]))) @ np.array(coef)
                F = float(10.0 ** d_vec[0])                      # life factor at the median corrosion level
                if m0 == m0 and m0 > 0 and F > 0:
                    kd_sigma = F ** (1.0 / m0)                   # Basquin: stress ratio at fixed life = F^(1/m)
        store.append(dict(kind='steel_effect', dataset=ds, steel=st, metric=mt, geometry=geo,
                          metric_kind=METRIC_KIND.get(mt, ''),
                          f_u=(round(f_u, 1) if f_u == f_u else ''),
                          imp=round(v['imp'], 2) if v['imp'] == v['imp'] else '',
                          best_over_none=round(v['best'] / v['none'], 3) if v['imp'] == v['imp'] else '',
                          rho_ref_pct=round(rho_ref, 2) if rho_ref == rho_ref else '',
                          life_factor_at_rho=round(F, 2) if F == F else '',
                          baseline_slope_m=round(m0, 3) if m0 == m0 else '',
                          kd_sigma=round(kd_sigma, 3) if kd_sigma == kd_sigma else '',
                          parsimonious_model=par['model'] if par is not None else ''))
        table.append((st, f_u, geo, v['imp']))
    print("  %-12s %-9s %-6s %-8s %6s" % ("steel", "geometry", "metric", "f_u", "imp"))
    for st, f_u, geo, imp in sorted(table):
        print("  %-12s %-9s %-6s %-8s %6.2f" % (st, geo, '', ('%.0f' % f_u) if f_u == f_u else 'n/a', imp))
    pairs = [(f_u, imp, st, geo) for (st, f_u, geo, imp) in table if f_u == f_u and imp == imp]

    def _sp(xs_, ys_):
        if len(xs_) < 4 or _st is None:
            return float('nan'), float('nan')
        sr, sp = _st.spearmanr(xs_, ys_)
        return float(sr), float(sp)

    def _sp_report(label, pairs_):
        sr, sp = _sp([t[0] for t in pairs_], [t[1] for t in pairs_])
        print("  Spearman(f_u, imp) %-6s n=%2d: rho=%s p=%s" % (
            label, len(pairs_), ('%+.2f' % sr) if sr == sr else 'n/a', ('%.3g' % sp) if sp == sp else 'n/a'))
        store.append(dict(kind='spearman_fu_imp', subset=label, n=len(pairs_),
                          spearman_rho=round(sr, 3) if sr == sr else '',
                          p=('%g' % sp) if sp == sp else ''))
        return sr, sp

    sr_all, _ = _sp_report('all', pairs)
    _sp_report('wire', [t for t in pairs if t[3] == 'wire'])
    _sp_report('plate', [t for t in pairs if t[3] == 'plate'])
    _sp_report('weld', [t for t in pairs if t[3] == 'weld'])
    if len(pairs) >= 5:
        loos = []
        for i in range(len(pairs)):
            sub = [t for j, t in enumerate(pairs) if j != i]
            sr_i, _ = _sp([t[0] for t in sub], [t[1] for t in sub])
            if sr_i == sr_i:
                loos.append(sr_i)
        if loos:
            print("  leave-one-steel-out stability of Spearman(all): %.2f .. %.2f  (a wide range = the sign itself is fragile)"
                  % (min(loos), max(loos)))
            store.append(dict(kind='loos_stability', subset='all', lo=round(min(loos), 3), hi=round(max(loos), 3),
                              n_steels=len(pairs)))
    meds = []
    for geo in ('wire', 'plate', 'weld'):
        imps = [imp for (_, _, gg, imp) in table if gg == geo and imp == imp]
        if imps:
            med = float(np.median(imps))
            meds.append((geo, med, len(imps)))
            print("  median imp | %-6s = %.2f  (n=%d steels)" % (geo, med, len(imps)))
            store.append(dict(kind='geometry_median', geometry=geo, median_imp=round(med, 3), n_steels=len(imps)))
    print("  (a large geometry-median gap with a weak f_u correlation would mean geometry, not strength,")
    print("   orders the corrosion benefit -- the folklore 'stronger steel = more pit-sensitive' is then")
    print("   confounded with geometry in the literature, because the strongest steels happen to be wires.)")
    if make_figs and table:
        try:
            plt = _fig_style(summary=True)
        except ImportError:
            return
        fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.3), squeeze=False)
        ax = axs[0][0]
        marks = {'wire': 'o', 'plate': 's', 'weld': '^', 'unknown': 'x'}
        cols = {'wire': '#1f3a93', 'plate': '#e68a2e', 'weld': '#2ca02c', 'unknown': '0.5'}
        for (st, f_u, geo, imp) in sorted(table):
            if f_u == f_u and imp == imp:
                ax.plot([f_u], [imp], marks.get(geo, 'o'), color=cols.get(geo, 'k'), ms=7)
                ax.annotate(st, (f_u, imp), textcoords='offset points', xytext=(5, 3), fontsize=7)
        ax.set_xlabel('f_u (MPa)')
        ax.set_ylabel('corrosion benefit imp (x)')
        ax.set_title('(a) corrosion benefit vs tensile strength', fontweight='bold', fontsize=10)
        ax = axs[0][1]
        if meds:
            ax.bar([m[0] for m in meds], [m[1] for m in meds],
                   color=[cols.get(m[0], '0.5') for m in meds], width=0.55)
            for geo, med, n in meds:
                ax.text(geo, med, ' %.2f (n=%d)' % (med, n), va='bottom', fontsize=8)
        ax.set_ylabel('median imp (x)')
        ax.set_title('(b) by geometry class', fontweight='bold', fontsize=10)
        _fig_save(fig, 'fig_strength_geometry')
        print("  figure saved: Figures/fig_strength_geometry.png/.pdf")


# =====================================================================
# 12) PIT-DEFECT PILOT  (what defect size does each measured knock-down imply?)
# =====================================================================
# Purpose: convert the heterogeneous corrosion measures (mass loss, section loss, pit depth %)
# into ONE physically interpretable currency -- the equivalent defect size each steel's measured
# knock-down implies -- and ask whether that implied defect tracks strength, geometry or the
# measure. This is the first, data-only step of the pit-vs-average-loss question; no FEM needed.
#
# References (every constant below is swept over its published range; nothing is guessed):
#   [1] Basquin, O.H. (1910), "The exponential law of endurance tests", Proc. ASTM 10:625-630.
#       S-N power law N = A*S^(-m). Consequence used here: if life falls by a factor F at fixed
#       stress, the equivalent stress knock-down at fixed life is KD_sigma = F^(1/m), with m this
#       steel's OWN fitted baseline exponent (model 'none' -- no external slope assumed).
#   [2] Kitagawa, H., Takahashi, S. (1977), "Applicability of fracture mechanics to very small
#       cracks or the cracks in the early stage", Proc. 2nd Int. Conf. Mechanical Behaviour of
#       Materials, Boston, pp. 627-631. [threshold line for small cracks]
#   [3] El Haddad, M.H., Smith, K.N., Topper, T.H. (1979), "Fatigue crack propagation of short
#       cracks", ASME J. Eng. Materials and Technology 101(1):42-46.
#       a0 = (1/pi)*(dK_th / dsigma_0)^2;  dsigma_th(a) = dsigma_0*sqrt(a0/(a0+a))
#       -> implied crack a = a0*(1/KD_sigma^2 - 1). The geometry factor Y is folded into a0
#       exactly as in the Kitagawa-Takahashi construction (no separate Y assumption).
#   [4] Murakami, Y. (2002), "Metal Fatigue: Effects of Small Defects and Nonmetallic
#       Inclusions", Elsevier.  sigma_w = 1.43*(HV+120)/(sqrt(area))^1/6  [MPa; sqrt(area) in
#       micrometres; surface defects; the internal coefficient 1.56 is not used here].
#       -> implied defect: sqrt(area_um) = [1.43*(HV+120)/(KD_sigma*gamma*f_u)]^6.
#   [5] Defect-free fatigue limit sigma_w0 = gamma*f_u with gamma ~ 0.4-0.5 for wrought steels
#       (Schijve, J. (2009), "Fatigue of Structures and Materials", 2nd ed., Springer; the
#       classical fatigue-limit/UTS ratio); swept over (0.45, 0.50).
#   [6] HV conversion: f_u[MPa] = conv*HV[kgf/mm2] with conv ~ 3.0-3.4 for steels (empirical
#       hardness-tensile correlations; Pavlina, E.J., Van Tyne, C.J. (2008), "Correlation of
#       Yield Strength and Tensile Strength with Hardness for Steels", J. Mater. Eng. Perform.
#       17(6):888-893); swept over (3.0, 3.2, 3.4).
#   [7] Fatigue crack growth threshold of ferritic steels ~ 2.2-6.0 MPa*sqrt(m) depending on R
#       (review in ASME J. Pressure Vessel Technology 144:011201, 2022); swept over (2.5, 4.0,
#       6.0). The R-dependence of dK_th is neglected (stated limitation; the database spans
#       R = 0.1-0.74).
#   [8] Pit-as-crack equivalence: Kondo, Y. (1989), "Prediction of fatigue crack initiation life
#       based on pit growth", Corrosion 45(1):7-11.
# Stated limitations (honest framing): (a) the database records finite lives while both routes
# anchor on the fatigue LIMIT -- the comparison is the long-life asymptote, exact only where
# runouts/plateau data exist; (b) Route A is an inversion (measured knock-down -> implied
# defect), not an independent validation; (c) Route B (forward prediction from measured pit
# depths) uses the specimen geometry read from the source papers -- PIT_GEOMETRY above is
# filled from the papers (wire diameters; the Wang2020 notch-geometry series), never guessed;
# Li2021 remains skipped until an f_u value appears in the data file (its paper reports none).
def pit_pilot(subs, mcols, models_out, store, make_figs=True):
    print("\n" + "=" * 100)
    print("12) PIT-DEFECT PILOT  (implied equivalent defect size of each measured knock-down)")
    print("    Route A (automatic): measured life knock-down -> KD_sigma = F^(1/m) [Basquin 1910]")
    print("      -> implied defect via Murakami sqrt-area [4] and El Haddad/Kitagawa-Takahashi [2][3].")
    print("    Route B (forward): measured pit depths -> Murakami KD/F via PIT_GEOMETRY (filled from "
          "the source papers -- see the config).")
    eff = _system_table(models_out)
    best_per_steel = OrderedDict()
    for key, v in eff.items():
        if v['imp'] != v['imp']:
            continue
        st = key[1]
        if st not in best_per_steel or v['imp'] > best_per_steel[st][1]['imp']:
            best_per_steel[st] = (key, v)
    pts = []
    for st, (key, v) in sorted(best_per_steel.items()):
        ds, _, mt = key
        rs = subs.get((ds, st), [])
        f_u = next((r['f_u'] for r in rs if r['f_u'] == r['f_u']), float('nan'))
        geo = GEOMETRY_CLASS.get((ds, st), 'unknown')
        par, none_row = v['par'], v['none_row']
        m0 = float(none_row['coef'].split(';')[1]) if none_row.get('coef') else float('nan')
        F = rho_ref = kd_sigma = float('nan')
        if par is not None and par.get('coef') and len(rs):
            coef = [float(t) for t in par['coef'].split(';')]
            use = use_rows(rs, mcols)
            vals = [r['m'][mt] for r in use if not math.isnan(r['m'][mt])]
            rsm, y, x, m, w, g, c = arrays(use, mt)
            if vals and len(y):
                rho_ref = float(np.median(vals))
                x_med = float(np.median(x))
                d_vec = (design(par['model'], np.array([rho_ref / 10.0]), np.array([x_med]))
                         - design(par['model'], np.array([0.0]), np.array([x_med]))) @ np.array(coef)
                F = float(10.0 ** d_vec[0])
                if m0 == m0 and m0 > 0 and F > 0:
                    kd_sigma = F ** (1.0 / m0)
        if not (f_u == f_u):
            print("  %-12s SKIPPED: f_u missing in the data file (fill it from %s to include this steel)"
                  % (st, ds))
            continue
        if not (kd_sigma == kd_sigma and 0 < kd_sigma):
            print("  %-12s SKIPPED: no usable knock-down factor (F=%s)" % (st, ('%.2f' % F) if F == F else 'n/a'))
            continue
        kd_c = min(kd_sigma, 1.0)                    # KD > 1 means corrosion did not lower the limit
        kd_clamped = (kd_sigma > 1.0)
        # Route A: implied defect sizes across the literature sweeps
        sq_um, sq_mm = [], []
        for gamma in FL_UTS_RATIO_SWEEP:
            for conv in HV_CONV_SWEEP:
                hv = f_u / conv
                sq_um.append((MURAKAMI_C_SURFACE * (hv + 120.0) / (kd_c * gamma * f_u)) ** 6.0)
        sq_mm = [u / 1000.0 for u in sq_um]          # sqrt(area) micrometre -> millimetre
        a_eh = []
        for gamma in FL_UTS_RATIO_SWEEP:
            for kth in KTH_SWEEP_MPA:
                s0 = gamma * f_u
                a0_mm = 1000.0 * (1.0 / math.pi) * (kth / s0) ** 2
                a_eh.append(max(a0_mm * (1.0 / (kd_c ** 2) - 1.0), 0.0))
        sq_mid = float(np.median(sq_mm))
        a_mid = float(np.median(a_eh))
        print("  %-12s %-6s f_u=%5.0f  F=%.2f (rho=%.1f%%)  KD_sigma=%.3f  ->"
              " sqrt(area)=%.3f mm [%.3f..%.3f] | a_EH=%.3f mm [%.3f..%.3f]%s"
              % (st, geo, f_u, F, rho_ref, kd_sigma, sq_mid, min(sq_mm), max(sq_mm),
                 a_mid, min(a_eh), max(a_eh), '  (KD clamped: corrosion did not lower the limit)' if kd_clamped else ''))
        store.append(dict(kind='implied_defect', dataset=ds, steel=st, metric=mt, geometry=geo,
                          metric_kind=METRIC_KIND.get(mt, ''), f_u=round(f_u, 1),
                          rho_ref_pct=round(rho_ref, 2) if rho_ref == rho_ref else '',
                          life_factor_F=round(F, 2) if F == F else '', baseline_slope_m=round(m0, 3) if m0 == m0 else '',
                          kd_sigma=round(kd_sigma, 3), kd_clamped=int(kd_clamped),
                          sqrt_area_mm_mid=round(sq_mid, 4), sqrt_area_mm_lo=round(min(sq_mm), 4),
                          sqrt_area_mm_hi=round(max(sq_mm), 4),
                          a_elhaddad_mm_mid=round(a_mid, 4), a_elhaddad_mm_lo=round(min(a_eh), 4),
                          a_elhaddad_mm_hi=round(max(a_eh), 4)))
        pts.append((st, f_u, geo, sq_mid, kd_sigma))
    ok = [(st, f_u, geo, sq, kd) for (st, f_u, geo, sq, kd) in pts if f_u == f_u]
    if len(ok) >= 4 and _st is not None:
        sr1, p1 = _st.spearmanr([t[1] for t in ok], [t[3] for t in ok])
        sr2, p2 = _st.spearmanr([t[1] for t in ok], [t[4] for t in ok])
        print("  Spearman(f_u, implied sqrt area) = %+.2f (p=%.3g) | Spearman(f_u, KD_sigma) = %+.2f (p=%.3g)"
              % (sr1, p1, sr2, p2))
        print("  (if the implied defect size is strength-INDEPENDENT while KD_sigma falls with strength,")
        print("   the pit story alone cannot explain the cross-steel pattern -- the next suspect is geometry.)")
        store.append(dict(kind='summary_correlation', n=len(ok),
                          spearman_fu_sqrarea=round(float(sr1), 3), p1=('%g' % float(p1)),
                          spearman_fu_kd=round(float(sr2), 3), p2=('%g' % float(p2))))
    # ---- Route B: forward prediction from measured pit depths (only when the geometry is filled) ----
    if PIT_GEOMETRY:
        print("  Route B (forward, Murakami): predicted vs measured knock-down for the pit-metric steels:")
        for (ds, st), geo_cfg in PIT_GEOMETRY.items():
            dmm = geo_cfg.get('diameter_mm')
            if not dmm:
                print("    %s %s: diameter_mm not filled -- skipped" % (ds, st))
                continue
            rs = subs.get((ds, st), [])
            vals = [r['m']['m_pit_depth_pct'] for r in rs if not math.isnan(r['m'].get('m_pit_depth_pct', float('nan')))]
            f_u = next((r['f_u'] for r in rs if r['f_u'] == r['f_u']), float('nan'))
            if not vals or not (f_u == f_u):
                print("    %s %s: no pit records or f_u missing -- skipped" % (ds, st))
                continue
            m0 = None
            for (d2, s2, m2), v in eff.items():
                if d2 == ds and s2 == st and v['none_row'].get('coef'):
                    m0 = float(v['none_row']['coef'].split(';')[1])
                    break
            # measured life factor comes from the Route A table (store) of the SAME steel name;
            # NaN (not None) when the steel never entered Route A or its F was not usable --
            # the NaN-checks below then print/store 'measured F n/a' instead of crashing.
            F_meas = float('nan')
            for t in store:
                if (t.get('kind') == 'implied_defect' and t.get('steel') == st
                        and isinstance(t.get('life_factor_F'), (int, float))):
                    F_meas = float(t['life_factor_F'])
                    break
            w2c = geo_cfg.get('width_2c_mm')         # optional mouth width of the depth-defining series, mm
            out_b = []
            for label, pct in (('median', float(np.median(vals))), ('p90', float(np.percentile(vals, 90)))):
                a_mm = pct / 100.0 * float(dmm)          # pit depth as % of the reference dimension (per the source paper's basis)
                a_um = a_mm * 1000.0
                if w2c:
                    # known mouth width -> projected defect area = half-ellipse (pi/2)*a*c with
                    # c = width_2c_mm/2 (Murakami's area definition, projection onto the plane
                    # normal to the stress); a hemispherical pit (c = a) reproduces the default
                    sq_um_b = math.sqrt(math.pi / 2.0 * a_um * (float(w2c) * 500.0))
                else:
                    sq_um_b = math.sqrt(math.pi / 2.0) * a_um   # hemispherical pit / half-penny crack: area = pi*a^2/2 (Murakami 2002, crack-type defects)
                kds = []
                for gamma in FL_UTS_RATIO_SWEEP:
                    for conv in HV_CONV_SWEEP:
                        hv = f_u / conv
                        kds.append(MURAKAMI_C_SURFACE * (hv + 120.0) / ((sq_um_b ** (1.0 / 6.0)) * gamma * f_u))
                kd_mid = float(np.median(kds))
                F_pred = (kd_mid ** m0) if (m0 and m0 > 0) else float('nan')
                out_b.append((label, pct, a_mm, kd_mid, F_pred))
                print("    %-12s pit %s=%.1f%% -> a=%.2f mm%s: KD_pred=%.3f  F_pred=%.2f  (%s, basis: %s)"
                      % (st, label, pct, a_mm, (', 2c=%.0f mm' % w2c) if w2c else '', kd_mid, F_pred,
                         ('measured F=%.2f' % F_meas) if F_meas == F_meas else 'measured F n/a',
                         geo_cfg.get('basis', '')))
                store.append(dict(kind='forward_predict', dataset=ds, steel=st, pit_label=label,
                                  pit_pct=round(pct, 2), depth_mm=round(a_mm, 3), kd_pred=round(kd_mid, 3),
                                  F_pred=round(F_pred, 2) if F_pred == F_pred else '',
                                  F_measured=round(F_meas, 2) if (F_meas == F_meas) else '',
                                  diameter_mm=dmm, width_2c_mm=w2c if w2c else '', basis=geo_cfg.get('basis', '')))
    else:
        print("  Route B inactive: PIT_GEOMETRY is empty. To enable the forward prediction, fill")
        print("  PIT_GEOMETRY from the source papers (wire diameter per system) -- the code will")
        print("  not guess these values.")
    if make_figs and pts:
        try:
            plt = _fig_style(summary=True)
        except ImportError:
            return
        fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.3), squeeze=False)
        ax = axs[0][0]
        marks = {'wire': 'o', 'plate': 's', 'weld': '^', 'unknown': 'x'}
        cols = {'wire': '#1f3a93', 'plate': '#e68a2e', 'weld': '#2ca02c', 'unknown': '0.5'}
        for (st, f_u, geo, sq, _) in pts:
            if f_u == f_u and sq > 0:
                ax.semilogy([f_u], [sq], marks.get(geo, 'o'), color=cols.get(geo, 'k'), ms=7)
                ax.annotate(st, (f_u, sq), textcoords='offset points', xytext=(5, 3), fontsize=7)
        ax.set_xlabel('f_u (MPa)')
        ax.set_ylabel('implied sqrt(area) (mm)')
        ax.set_title('(a) implied defect size vs strength', fontweight='bold', fontsize=10)
        ax = axs[0][1]
        fwd = [t for t in store if t.get('kind') == 'forward_predict' and t.get('F_measured') != '']
        if fwd:
            for t in fwd:
                ax.plot([t['F_measured']], [t['F_pred']], 'o', ms=7, color='#1f3a93')
                ax.annotate('%s %s' % (t['steel'], t['pit_label']), (t['F_measured'], t['F_pred']),
                            textcoords='offset points', xytext=(5, 3), fontsize=7)
            lim = [0.0, max(max(t['F_measured'] for t in fwd), max(t['F_pred'] for t in fwd)) * 1.15]
            ax.plot(lim, lim, 'k--', lw=0.9)
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_aspect('equal')
            ax.set_xlabel('measured life factor F')
            ax.set_ylabel('Murakami-predicted F')
            ax.set_title('(b) forward prediction (route B)', fontweight='bold', fontsize=10)
        else:
            ax.axis('off')
            ax.text(0.1, 0.5, 'Route B inactive:\nfill PIT_GEOMETRY from the source papers',
                    transform=ax.transAxes, fontsize=9, color='0.35')
        _fig_save(fig, 'fig_pit_pilot')
        print("  figure saved: Figures/fig_pit_pilot.png/.pdf")


# =====================================================================
# 13) BORROWING VERSUS LOCAL CALIBRATION  (v2.6)
# =====================================================================
def _centre(D, cc, cx):
    """Centre a parallel_lin design [1, m, -x] on the pooled means (cc for m, cx for x): the columns
    become [1, m - cc, -(x - cx)], so the intercept is the level at the pooled mean and the three
    coefficients are far less correlated. Predictions are unchanged by the centring."""
    Z = D.copy()
    Z[:, 1] -= cc
    Z[:, 2] += cx
    return Z


def _shrink_solve(Z, y, w, s2, P, mu):
    """Gaussian-prior (empirical-Bayes) update of the coefficient vector:
         beta = (Z'WZ / s2 + P)^-1 (Z'Wy / s2 + P mu)
    P = prior precision matrix, mu = prior mean. A vague prior (P -> 0) gives weighted least squares
    on the local data; a very tight prior (P -> infinity) returns mu."""
    ZW = Z * w[:, None]
    A = ZW.T @ Z / s2 + P
    b = ZW.T @ y / s2 + P @ mu
    return np.linalg.solve(A, b)


def _borrow_keys(subs, metric):
    """Systems eligible for block 13 -- exactly the eligibility rule of block 3b (study_transfer)."""
    keys = []
    for k, rs in subs.items():
        vals = [r['m'][metric] for r in rs if not math.isnan(r['m'].get(metric, float('nan')))]
        if len(vals) < MIN_ROWS or (max(vals) - min(vals)) == 0:
            continue
        if any(math.isnan(r['S_h']) for r in rs if not math.isnan(r['m'].get(metric, float('nan')))):
            continue
        keys.append(k)
    return keys


def borrow_vs_local(subs, mcols, store, make_figs=True):
    print("\n" + "=" * 100)
    print("13) BORROWING VERSUS LOCAL CALIBRATION  (leave-one-system-out; k random specimens of the held-out system)")
    print("    borrowed   = the block-3b model (fitted on the other systems, Tobit for runouts); k = 0")
    print("    level shift= borrowed coefficients, intercept moved by the mean residual of the k specimens")
    print("    shrinkage  = all three coefficients re-estimated from the k specimens under a Gaussian prior")
    print("                 (median and between-system variance of the other systems' own fits)")
    print("    local only = three-parameter fit on the k specimens alone (k >= 3; exactly determined at k = 3)")
    print("    local and shrinkage use FAILURES only; error = RMSE of log10 N on the remaining failures of the held-out system.")
    metric = BORROW_METRIC
    if metric not in mcols:
        print("  (skipped: %s is not a column of the data file)" % metric)
        return
    keys = _borrow_keys(subs, metric)
    if len(keys) < 4:
        print("  (skipped: fewer than 4 eligible systems for %s)" % metric)
        return
    print("\n  [metric %s | stress basis: harmonised range at R=%.1f, normaliser %s | %d eligible systems: %s]"
          % (metric, R_REF, BORROW_NORM, len(keys), ", ".join('%s %s' % k for k in keys)))

    def run_variant(variant, exclude_dataset, vscale, methods):
        rows = []
        for ik, key in enumerate(keys):
            others = [q for q in keys if q != key and (not exclude_dataset or q[0] != key[0])]
            if len(others) < 3:
                continue
            pl = _pool_arrays(subs, others, metric, BORROW_NORM, 'harmonised', level='study')
            if pl is None:
                continue
            y, x, m, w, g, c = pl
            fb = fit_any(design('parallel_lin', m, x), y, w / w.mean(), c)     # identical call to block 3b
            if fb is None:
                continue
            cc, cx = float(m.mean()), float(x.mean())
            betas, s2s = [], []
            for q in others:                                                   # each other system's own centred fit
                _, yq, xq, mq, wq, _, cq = arrays(subs[q], metric, BORROW_NORM, 'harmonised')
                if len(yq) < 6:
                    continue
                fq = fit_any(_centre(design('parallel_lin', mq, xq), cc, cx), yq, wq / wq.mean(), cq)
                if fq is None or not np.all(np.isfinite(fq['coef'])):
                    continue
                betas.append(fq['coef']); s2s.append(float(fq['s2']))
            if len(betas) < 3:
                continue
            B = np.array(betas)
            mu = np.median(B, axis=0)
            P = np.diag(1.0 / np.maximum(B.var(axis=0, ddof=1) * vscale, 1e-6))
            s2 = float(np.mean(s2s))
            _, ty, tx, tm, tw, _, tc = arrays(subs[key], metric, BORROW_NORM, 'harmonised')
            U = np.where(~tc)[0]
            if len(U) < 5:
                continue
            Dt = design('parallel_lin', tm, tx)
            Zt = _centre(Dt, cc, cx)
            e_full = np.full(len(ty), np.nan)
            e_full[U] = (Dt[U] @ fb['coef']) - ty[U]
            rm0 = math.sqrt(float(np.mean(e_full[U] ** 2)))
            rows.append(dict(kind='per_system', variant=variant, vscale=vscale, held_out='%s %s' % key, k=0,
                             method='borrowed', median_rmse=round(rm0, 4), p90_rmse=round(rm0, 4),
                             n_eval=int(len(U)), n_valid_draws=1))
            for kk in BORROW_KS:
                if kk > len(U) - 3:
                    continue
                rng = np.random.default_rng(BORROW_SEED + 1000 * ik + 17 * kk + int(round(100 * vscale)))
                res = {mm: [] for mm in methods}
                for _ in range(BORROW_DRAWS):
                    perm = rng.permutation(len(U))
                    a, z = U[perm[:kk]], U[perm[kk:]]
                    if 'level shift' in res:
                        res['level shift'].append(math.sqrt(float(np.mean((e_full[z] - e_full[a].mean()) ** 2))))
                    if 'shrinkage' in res:
                        try:
                            bb = _shrink_solve(Zt[a], ty[a], tw[a], s2, P, mu)
                            res['shrinkage'].append(math.sqrt(float(np.mean((Zt[z] @ bb - ty[z]) ** 2))))
                        except np.linalg.LinAlgError:
                            pass
                    if 'local only' in res and kk >= 3:
                        sw = np.sqrt(tw[a])
                        bl, _, rank, _ = np.linalg.lstsq(Zt[a] * sw[:, None], ty[a] * sw, rcond=None)
                        if rank == 3:
                            res['local only'].append(math.sqrt(float(np.mean((Zt[z] @ bl - ty[z]) ** 2))))
                for mm, v in res.items():
                    if v:
                        rows.append(dict(kind='per_system', variant=variant, vscale=vscale, held_out='%s %s' % key, k=kk,
                                         method=mm, median_rmse=round(float(np.median(v)), 4),
                                         p90_rmse=round(float(np.quantile(v, 0.9)), 4), n_eval=int(len(U) - kk),
                                         n_valid_draws=len(v)))
        return rows

    all_methods = ('level shift', 'shrinkage', 'local only')
    main_rows = run_variant('leave system out', False, 1.0, all_methods)
    ds_rows = run_variant('leave whole dataset out', True, 1.0, all_methods)
    sens_rows = []
    for vs in BORROW_VSCALES:
        sens_rows += run_variant('leave system out, prior variance x%g' % vs, False, vs, ('shrinkage',))
    store.extend(main_rows + ds_rows + sens_rows)
    if not main_rows:
        print("  (no usable system)")
        return

    def summarise(rows):
        out = OrderedDict()
        for r in rows:
            out.setdefault((r['variant'], r['method'], r['k']), []).append((r['median_rmse'], r['p90_rmse']))
        return OrderedDict((k, (float(np.median([a for a, _ in v])), float(np.median([b for _, b in v])), len(v)))
                           for k, v in out.items())
    S = summarise(main_rows + ds_rows + sens_rows)
    for (variant, method, k), (med, p90, ns) in S.items():
        store.append(dict(kind='summary_over_systems', variant=variant, method=method, k=k,
                          median_rmse=round(med, 4), p90_rmse=round(p90, 4), n_systems=ns))

    def cell(variant, method, k):
        v = S.get((variant, method, k))
        return "%5.3f %5.3f" % (v[0], v[1]) if v else "    -     - "
    for variant in ('leave system out', 'leave whole dataset out'):
        print("\n  %s -- median over systems of (median, 90th percentile) RMSE, log10 N" % variant)
        b0 = S.get((variant, 'borrowed', 0))
        if b0:
            print("    k = 0 borrowed: median RMSE %.3f over %d systems" % (b0[0], b0[2]))
        print("    %3s | %-11s | %-11s | %-11s" % ('k', 'level shift', 'shrinkage', 'local only'))
        print("    %3s | %-11s | %-11s | %-11s" % ('', 'med   p90', 'med   p90', 'med   p90'))
        for kk in BORROW_KS:
            print("    %3d | %s | %s | %s" % (kk, cell(variant, 'level shift', kk), cell(variant, 'shrinkage', kk),
                                           cell(variant, 'local only', kk)))
    for vs in BORROW_VSCALES:
        variant = 'leave system out, prior variance x%g' % vs
        print("\n  shrinkage sensitivity, prior variances x%g (median RMSE): %s"
              % (vs, "  ".join("k=%d: %s" % (kk, cell(variant, 'shrinkage', kk).split()[0]) for kk in BORROW_KS)))
    print("\n  Per system at k = 5 (median RMSE over draws; borrowed = block-3b transfer RMSE):")
    print("    %-26s %9s %9s %9s %9s" % ('held-out system', 'borrowed', 'level', 'shrinkage', 'local'))
    per5 = OrderedDict()
    for r in main_rows:
        if r['k'] in (0, 5):
            per5.setdefault(r['held_out'], {})[(r['method'], r['k'])] = r['median_rmse']
    better = {3: [0, 0], 5: [0, 0], 8: [0, 0]}
    for ho, dd in per5.items():
        g = lambda mm, kk: ("%9.3f" % dd[(mm, kk)]) if (mm, kk) in dd else "        -"
        print("    %-26s %s %s %s %s" % (ho, g('borrowed', 0), g('level shift', 5), g('shrinkage', 5), g('local only', 5)))
    for kk in better:
        pr = {}
        for r in main_rows:
            if r['k'] == kk and r['method'] in ('shrinkage', 'local only'):
                pr.setdefault(r['held_out'], {})[r['method']] = r['median_rmse']
        both = [d for d in pr.values() if len(d) == 2]
        better[kk] = [sum(1 for d in both if d['shrinkage'] < d['local only']), len(both)]
    print("\n  Systems in which shrinkage beats the local-only fit (median RMSE): %s"
          % "; ".join("k=%d: %d of %d" % (kk, v[0], v[1]) for kk, v in better.items()))
    print("  (interpretation: borrowed information is worth most when only a few local specimens exist. The result")
    print("   describes these systems only; steel, geometry and laboratory vary together. Random draws are not a")
    print("   designed test plan, and the shrinkage prior is a deliberately simple empirical-Bayes choice.)")
    if not make_figs:
        return
    try:
        plt = _fig_style(summary=True)
    except ImportError:
        print("\n(matplotlib missing -- figure skipped)")
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    colours = {'level shift': '#d95f02', 'shrinkage': '#1b9e77', 'local only': '#4c4c9d'}
    labels = {'level shift': 'Borrowed, level shifted', 'shrinkage': 'Borrowed + local (shrinkage)',
              'local only': 'Local only'}
    b0 = S.get(('leave system out', 'borrowed', 0))
    for ax, idx, title in ((axes[0], 0, '(a) Typical error'), (axes[1], 1, '(b) Bad-case error (90th percentile)')):
        if b0:
            ax.axhline(b0[idx], color='0.5', ls=':', lw=1.0, label='Borrowed, no local test')
        for mm in all_methods:
            ks = [kk for kk in BORROW_KS if ('leave system out', mm, kk) in S]
            if ks:
                ax.plot(ks, [S[('leave system out', mm, kk)][idx] for kk in ks], 'o-', color=colours[mm], ms=3.5,
                        lw=1.4, label=labels[mm])
        ax.set_xlabel('Local specimens used, $k$')
        ax.set_ylabel('RMSE ($\\log_{10}N$)')
        ax.set_title(title, fontsize=8)
        ax.set_xticks(list(BORROW_KS))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25, lw=0.4)
    hs, ls = axes[0].get_legend_handles_labels()
    try:
        fig.legend(hs, ls, loc='outside lower center', ncol=4, frameon=False, fontsize=7)
    except ValueError:                      # older matplotlib without 'outside' placement
        axes[0].legend(hs, ls, fontsize=6.5, frameon=False, loc='upper right')
    _fig_save(fig, 'fig_borrow_vs_local')
    print("\n  figure saved: Figures/fig_borrow_vs_local.png/.pdf")


# =====================================================================
# SELF-TEST
# =====================================================================
def selftest():
    print("SELF-TEST")
    ok_all = True

    def chk(name, cond, detail=''):
        nonlocal ok_all
        ok_all &= bool(cond)
        print("  [%s] %s %s" % ("PASS" if cond else "FAIL", name, detail))
    # 1) Goodman: printed value of Bai et al. (2021) (520 MPa range, R=0.4 -> R=0.5, sigma_u=1770 => 473.62)
    v = to_range_at_R(520.0, 'range', 0.4, 1770.0, 0.5)
    chk("Goodman conversion matches Bai's printed value", abs(v - 473.62) < 0.1, "(%.2f vs 473.62)" % v)
    # 2) Tobit: recovers the true coefficients on 30% censored synthetic data and beats naive dropping
    if HAVE_TOBIT:
        rng = np.random.default_rng(3)
        n = 400
        r = rng.uniform(0, 2, n); S = rng.uniform(250, 550, n); x = np.log10(S)
        true = np.array([17.0, -0.4, 5.0])
        ylat = true[0] + true[1] * r - true[2] * x + rng.normal(0, 0.15, n)
        cut = np.quantile(ylat, 0.70)
        cens = ylat > cut
        y = np.where(cens, cut, ylat)
        X = design('parallel_lin', r, x)
        ft = fit_any(X, y, np.ones(n), cens)
        fn = wls(X[~cens], y[~cens], np.ones((~cens).sum()))
        et, en = abs(ft['coef'][2] - true[2]), abs(fn['coef'][2] - true[2])
        chk("Tobit recovers the slope (censored %.0f%%)" % (100 * cens.mean()), et < 0.25 and et < en,
            "(Tobit err %.3f, naive-drop err %.3f; true slope 5.0)" % (et, en))
        chk("Tobit sigma approximately correct (true 0.15)", abs(math.sqrt(ft['s2']) - 0.15) < 0.04, "(%.3f)" % math.sqrt(ft['s2']))
    else:
        print("  (scipy missing -- Tobit test skipped)")
    # 3) LOO: hat-matrix vs brute force
    rng = np.random.default_rng(5)
    n = 40
    xx = rng.uniform(2.1, 2.6, n); rr = rng.uniform(0, 2, n); yy = 15 - 0.3 * rr - 4.5 * xx + rng.normal(0, 0.1, n)
    X = design('parallel_lin', rr, xx); w = np.ones(n)
    fast = loo_generic(X, yy, w, np.zeros(n, bool))
    es = []
    for i in range(n):
        keep = np.arange(n) != i
        f = wls(X[keep], yy[keep], w[keep]); es.append(float(X[i] @ f['coef'] - yy[i]))
    brute = math.sqrt(float(np.mean(np.square(es))))
    chk("LOO (hat-matrix) = brute-force LOO", abs(fast - brute) < 1e-6, "(%.5f vs %.5f)" % (fast, brute))
    # 4) block 13: shrinkage update limits (vague prior = local weighted least squares; tight prior = prior mean)
    rg = np.random.default_rng(11)
    Zs = np.column_stack([np.ones(12), rg.normal(size=12), rg.normal(size=12)])
    ys = Zs @ np.array([5.0, -0.5, 2.0]) + rg.normal(0, 0.05, 12)
    ws, mu0 = np.ones(12), np.array([1.0, 1.0, 1.0])
    b_loose = _shrink_solve(Zs, ys, ws, 0.01, np.eye(3) * 1e-10, mu0)
    b_ols = np.linalg.lstsq(Zs, ys, rcond=None)[0]
    chk("shrinkage with a vague prior equals local least squares", np.allclose(b_loose, b_ols, atol=1e-4),
        "(max diff %.2e)" % float(np.abs(b_loose - b_ols).max()))
    b_tight = _shrink_solve(Zs, ys, ws, 0.01, np.eye(3) * 1e10, mu0)
    chk("shrinkage with a very tight prior returns the prior mean", np.allclose(b_tight, mu0, atol=1e-3),
        "(max diff %.2e)" % float(np.abs(b_tight - mu0).max()))
    # 5) block 13: centring changes the coefficients but not the predictions
    mm_, xx_ = rg.uniform(0, 3, 30), rg.uniform(2.0, 2.6, 30)
    yy_ = 15 - 0.4 * mm_ - 4.0 * xx_ + rg.normal(0, 0.05, 30)
    D_ = design('parallel_lin', mm_, xx_)
    Zc_ = _centre(D_, float(mm_.mean()), float(xx_.mean()))
    p1 = D_ @ np.linalg.lstsq(D_, yy_, rcond=None)[0]
    p2 = Zc_ @ np.linalg.lstsq(Zc_, yy_, rcond=None)[0]
    chk("centring leaves the fitted values unchanged", np.allclose(p1, p2, atol=1e-8), "(max diff %.2e)" % float(np.abs(p1 - p2).max()))
    print("SELF-TEST %s" % ("PASSED" if ok_all else "FAILED"))
    return ok_all


def main():
    global STRESS_RULE_ON
    argv = sys.argv[1:]
    if '--no-stress-rule' in argv:
        STRESS_RULE_ON = False
        print("NOTE: --no-stress-rule: the stress-design rule is OFF (sensitivity run).")
    if '--selftest' in argv:
        sys.exit(0 if selftest() else 1)
    if '--data' in argv:
        path = argv[argv.index('--data') + 1]
    else:
        cands = [p for p in DATA_FILES if os.path.exists(p)]
        if not cands:
            raise SystemExit("corrosion fatigue data.xlsx/.csv (or corrosion_fatigue_data.xlsx/.csv) not found -- put the file in this folder (or use --data <file>).")
        path = cands[0]   # the order of DATA_FILES is the priority (deterministic)
    print("Data file: %s" % path)
    include_all = '--include-all' in argv
    drop_ro = '--drop-runouts' in argv
    inc_low = '--include-low-branch' in argv
    exclude_fn = tuple(argv[argv.index('--exclude-fn') + 1].split(',')) if '--exclude-fn' in argv else ()
    rows, mcols, skipped = load_rows(path, include_all, exclude_fn, drop_ro, inc_low)
    subs = subsets(rows)
    data_summary(rows, mcols, skipped, path)
    if '--borrow-only' in argv:
        borrow_only_out = []
        borrow_vs_local(subs, mcols, borrow_only_out, make_figs=('--no-figs' not in argv))
        write_csv('%s_borrow_vs_local.csv' % OUT_PREFIX, borrow_only_out)
        return
    provenance_check(path)
    models_out, eq_out, cg_out, base_out, transfer_out, dup_out, scarce_out = [], [], [], [], [], [], []
    chosen = model_selection(subs, mcols, models_out)
    eq_check(subs, mcols, eq_out)
    cross_grade(subs, mcols, cg_out, '--harmonise' in argv)
    print("\n" + "=" * 100)
    print("3b) STUDY-TO-STUDY TRANSFER  (leave-one-study-out on the harmonised stress basis)")
    print("    fit on all studies but one -> predict the held-out study (e.g. Lan -> Deng); compared")
    print("    with the within-study LOGO reference to separate study-to-study variability from the")
    print("    corrosion-level effect.")
    study_transfer(subs, mcols, transfer_out)
    borrow_out = []
    if '--skip-borrow' not in argv:
        borrow_vs_local(subs, mcols, borrow_out, make_figs=('--no-figs' not in argv))
    base_metal_block(subs, mcols, base_out)
    print("\n" + "=" * 100)
    print("5) DUPLICATION AUDIT  (cleaned vs uncleaned pooled fits for the duplication-flagged rows)")
    print("    quantifies how much apparent precision duplicated rows would add if treated as independent data.")
    duplication_inflation(path, dup_out)
    print("\n" + "=" * 100)
    print("6) SCARCE-DATA LEARNING CURVE  (real-record subsampling; refit on the draw, evaluate on the complement)")
    scarce_data(path, chosen, mcols, scarce_out)
    scatter_out, decomp_out, pit_out = [], [], []
    if '--skip-extras2' not in argv:
        scatter_vs_corrosion(path, chosen, mcols, scatter_out, make_figs=('--no-figs' not in argv))
        strength_geometry_decomp(subs, mcols, models_out, decomp_out, make_figs=('--no-figs' not in argv))
        pit_pilot(subs, mcols, models_out, pit_out, make_figs=('--no-figs' not in argv))
    sens_out = sensitivity(path, chosen, mcols) if not (include_all or exclude_fn or drop_ro or inc_low) else []
    replication_matrix(models_out, base_out)
    print()
    write_csv('%s_models.csv' % OUT_PREFIX, models_out)
    write_csv('%s_eq_check.csv' % OUT_PREFIX, eq_out)
    write_csv('%s_cross_grade.csv' % OUT_PREFIX, cg_out + base_out)
    write_csv('%s_transfer.csv' % OUT_PREFIX, transfer_out)
    write_csv('%s_borrow_vs_local.csv' % OUT_PREFIX, borrow_out)
    if STRESS_RULE_ON and _STRESS_DESIGN_DROPS:
        write_csv('%s_stress_rule.csv' % OUT_PREFIX,
                  [dict(dataset=d[0], steel=d[1], entries=d[2], reason=d[3], min_levels=MIN_STRESS_LEVELS,
                        min_span=MIN_STRESS_SPAN, level_tolerance=STRESS_LEVEL_TOL) for d in _STRESS_DESIGN_DROPS])
    write_csv('%s_duplication_inflation.csv' % OUT_PREFIX, dup_out)
    write_csv('%s_scarce_data.csv' % OUT_PREFIX, scarce_out)
    write_csv('%s_scatter.csv' % OUT_PREFIX, scatter_out)
    write_csv('%s_strength_geometry.csv' % OUT_PREFIX, decomp_out)
    write_csv('%s_pit_pilot.csv' % OUT_PREFIX, pit_out)
    write_csv('%s_sensitivity.csv' % OUT_PREFIX, sens_out)
    if not (include_all or exclude_fn or drop_ro or inc_low):
        revision_extras(subs, mcols, path)
    if '--no-figs' not in argv:
        figures(subs, mcols, chosen)
        summary_figures(subs, mcols)


if __name__ == '__main__':
    main()
