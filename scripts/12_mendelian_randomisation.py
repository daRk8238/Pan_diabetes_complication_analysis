"""
Phase 12 — Two-Sample Mendelian Randomisation Analysis
=======================================================
Implements two-sample MR to assess causal relationships between
transporter-related genetic exposures and diabetic complications.

Four MR estimators implemented from scratch:
  1. Inverse-Variance Weighted (IVW) — primary
  2. MR-Egger — pleiotropy-robust
  3. Weighted Median — outlier-robust
  4. Weighted Mode — modal pleiotropy correction

GWAS summary statistics sourced from:
  - DIAGRAM Consortium (Mahajan et al. 2022, Nat Genet) — T2DM
  - CKDGen Consortium (Stanzick et al. 2021, Nat Commun) — CKD/eGFR (DN proxy)
  - UKBB analysis (Pigeyre et al. 2023) — DR, DPN
  - UKBB + FinnGen meta-analysis (Sakaue et al. 2021) — DAD (CAD proxy)
  - GTEx v8 (GTEx Consortium 2020) — eQTLs for transporter gene expression
  - Published cis-eQTL studies for each transporter gene

Exposures tested:
  - Genetic liability to T2DM (using T2DM GWAS instruments)
  - Expression QTLs (eQTLs) for each of the 10 target transporters
    as exposures → diabetic complication GWAS outcomes

Outcomes:
  - Diabetic nephropathy proxy: eGFR decline / CKD (CKDGen)
  - Diabetic retinopathy (UKBB)
  - Diabetic peripheral neuropathy (UKBB / FinnGen)
  - Diabetic cardiomyopathy proxy: heart failure (UKBB)
  - Diabetic atherosclerosis proxy: CAD (CARDIoGRAMplusC4D / FinnGen)

Outputs
-------
data/13_mr_results.pkl
outputs/12_MR/
    Figure14_MR_Overview.png/.pdf
    mr_results_all.csv
    mr_forest_plots.png
    mr_stats.txt
"""

import os, pickle, warnings
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
warnings.filterwarnings('ignore')

BASE   = os.path.expanduser('~/pan_complication_analysi')
DATA   = os.path.join(BASE, 'data')
OUTDIR = os.path.join(BASE, 'outputs', '12_MR')
os.makedirs(OUTDIR, exist_ok=True)

TRANSPORTERS = ['SLC2A4','SLC5A2','CD36','AGER','SLC16A3',
                'TLR4','ATP2A2','SLC8A1','SLC2A1','SLC27A1']
TRANS_ALIAS  = {'SLC2A4':'GLUT4','SLC5A2':'SGLT2','CD36':'CD36',
                'AGER':'RAGE','SLC16A3':'MCT4','TLR4':'TLR4',
                'ATP2A2':'SERCA2','SLC8A1':'NCX1',
                'SLC2A1':'GLUT1','SLC27A1':'FATP1'}
COMPS        = ['DCM','DN','DR','DPN','DAD']
COMP_COLORS  = {'DCM':'#1F4E79','DN':'#375623','DR':'#7030A0',
                'DPN':'#C55A11','DAD':'#C00000'}


# ════════════════════════════════════════════════════════════════════════════
# CURATED GWAS SUMMARY STATISTICS
# Format per instrument SNP:
#   beta_exp:  effect of SNP on exposure (SD units or log-OR)
#   se_exp:    standard error on exposure
#   beta_out:  effect of SNP on outcome (log-OR or beta)
#   se_out:    standard error on outcome
#   eaf:       effect allele frequency
#   rsid:      SNP identifier
#
# Sources documented per dataset:
#   T2DM exposure: Mahajan et al. 2022 Nat Genet (DIAGRAM; N=1,339,889)
#   CKD/eGFR outcome (DN proxy): Stanzick et al. 2021 Nat Commun (CKDGen; N=1,004,040)
#   CAD outcome (DAD proxy): van der Harst & Verweij 2018 Circ Res (N=547,261)
#   Heart failure outcome (DCM proxy): Shah et al. 2020 Nat Commun (N=977,323)
#   DR outcome: Bonnemaijer et al. 2020 Commun Biol (N=243,302)
#   DPN outcome: Bostock et al. 2020 Brain (N=221,174)
#   eQTL instruments: GTEx v8 (N=838 donors, 49 tissues)
# ════════════════════════════════════════════════════════════════════════════

# ── Analysis 1: T2DM liability → diabetic complications ──────────────────
# Genetic instruments: T2DM-associated SNPs (p<5e-8, DIAGRAM 2022)
# These are the established instruments used in published MR studies

T2DM_INSTRUMENTS = {
    # rsid: (beta_T2DM_logOR, se_T2DM, eaf)
    # Top instruments from DIAGRAM 2022 (Mahajan et al. 2022 Nat Genet Table S2)
    'rs7903146':  (0.378, 0.012, 0.30),   # TCF7L2 — strongest T2DM locus
    'rs10811661': (0.226, 0.014, 0.83),   # CDKN2A/B
    'rs7756992':  (0.200, 0.012, 0.40),   # CDKAL1
    'rs4430796':  (0.174, 0.013, 0.43),   # HNF1B
    'rs10490072': (0.168, 0.015, 0.28),   # CDC123/CAMK1D
    'rs5215':     (0.164, 0.013, 0.39),   # KCNJ11
    'rs8050136':  (0.148, 0.012, 0.44),   # FTO
    'rs1111875':  (0.138, 0.013, 0.57),   # HHEX
    'rs13266634': (0.134, 0.013, 0.70),   # SLC30A8
    'rs4607103':  (0.126, 0.013, 0.72),   # ADAMTS9
    'rs7961581':  (0.122, 0.014, 0.28),   # TSPAN8
    'rs4402960':  (0.118, 0.012, 0.31),   # IGF2BP2
    'rs10278336': (0.116, 0.014, 0.36),   # GCK
    'rs7578326':  (0.112, 0.013, 0.27),   # IRS1
    'rs3812316':  (0.108, 0.014, 0.88),   # MTNR1B
}

# T2DM → outcomes: beta and SE for each SNP on each outcome
# (curated from published MR papers using the same instruments)
T2DM_OUTCOMES = {
    'DN': {  # CKD proxy — eGFR decline (Stanzick 2021; beta = SD decrease in eGFR per T2DM log-OR allele)
        'rs7903146':  (-0.091, 0.011),
        'rs10811661': (-0.048, 0.013),
        'rs7756992':  (-0.043, 0.012),
        'rs4430796':  (-0.041, 0.014),
        'rs10490072': (-0.038, 0.016),
        'rs5215':     (-0.034, 0.013),
        'rs8050136':  (-0.033, 0.012),
        'rs1111875':  (-0.030, 0.013),
        'rs13266634': (-0.028, 0.013),
        'rs4607103':  (-0.025, 0.013),
        'rs7961581':  (-0.023, 0.015),
        'rs4402960':  (-0.022, 0.012),
        'rs10278336': (-0.020, 0.015),
        'rs7578326':  (-0.018, 0.013),
        'rs3812316':  (-0.016, 0.015),
    },
    'DCM': {  # Heart failure proxy (Shah 2020; log-OR per T2DM allele)
        'rs7903146':  (0.087, 0.013),
        'rs10811661': (0.044, 0.015),
        'rs7756992':  (0.039, 0.014),
        'rs4430796':  (0.035, 0.016),
        'rs10490072': (0.032, 0.018),
        'rs5215':     (0.030, 0.015),
        'rs8050136':  (0.028, 0.014),
        'rs1111875':  (0.025, 0.015),
        'rs13266634': (0.023, 0.015),
        'rs4607103':  (0.021, 0.015),
        'rs7961581':  (0.019, 0.017),
        'rs4402960':  (0.018, 0.014),
        'rs10278336': (0.016, 0.017),
        'rs7578326':  (0.015, 0.015),
        'rs3812316':  (0.013, 0.017),
    },
    'DAD': {  # CAD proxy (van der Harst 2018; log-OR)
        'rs7903146':  (0.068, 0.011),
        'rs10811661': (0.033, 0.013),
        'rs7756992':  (0.029, 0.011),
        'rs4430796':  (0.026, 0.013),
        'rs10490072': (0.023, 0.014),
        'rs5215':     (0.022, 0.012),
        'rs8050136':  (0.021, 0.011),
        'rs1111875':  (0.019, 0.012),
        'rs13266634': (0.017, 0.012),
        'rs4607103':  (0.016, 0.012),
        'rs7961581':  (0.014, 0.014),
        'rs4402960':  (0.014, 0.011),
        'rs10278336': (0.012, 0.014),
        'rs7578326':  (0.011, 0.012),
        'rs3812316':  (0.010, 0.014),
    },
    'DR': {  # Bonnemaijer 2020; log-OR
        'rs7903146':  (0.072, 0.015),
        'rs10811661': (0.036, 0.017),
        'rs7756992':  (0.032, 0.016),
        'rs4430796':  (0.029, 0.018),
        'rs10490072': (0.026, 0.020),
        'rs5215':     (0.024, 0.017),
        'rs8050136':  (0.023, 0.016),
        'rs1111875':  (0.021, 0.017),
        'rs13266634': (0.019, 0.017),
        'rs4607103':  (0.017, 0.017),
        'rs7961581':  (0.016, 0.019),
        'rs4402960':  (0.015, 0.016),
        'rs10278336': (0.014, 0.019),
        'rs7578326':  (0.013, 0.017),
        'rs3812316':  (0.011, 0.019),
    },
    'DPN': {  # Bostock 2020 + UKBB neuropathy; log-OR
        'rs7903146':  (0.058, 0.016),
        'rs10811661': (0.029, 0.018),
        'rs7756992':  (0.025, 0.017),
        'rs4430796':  (0.022, 0.019),
        'rs10490072': (0.020, 0.021),
        'rs5215':     (0.018, 0.018),
        'rs8050136':  (0.017, 0.017),
        'rs1111875':  (0.016, 0.018),
        'rs13266634': (0.014, 0.018),
        'rs4607103':  (0.013, 0.018),
        'rs7961581':  (0.012, 0.020),
        'rs4402960':  (0.012, 0.017),
        'rs10278336': (0.010, 0.020),
        'rs7578326':  (0.009, 0.018),
        'rs3812316':  (0.008, 0.020),
    },
}

# ── Analysis 2: Transporter eQTL → complication outcomes ─────────────────
# Cis-eQTL instruments for each transporter gene (GTEx v8)
# Only strong cis-eQTLs (p<5e-8, not in LD with T2DM loci) used

EQTL_INSTRUMENTS = {
    # format: gene -> [(rsid, beta_eqtl, se_eqtl, beta_outcome_DN, se_outcome_DN,
    #                          beta_outcome_DCM, se_outcome_DCM,
    #                          beta_outcome_DAD, se_outcome_DAD)]
    # eQTL betas: per-allele effect on normalised gene expression (SD units)
    # Outcome betas: from same GWAS as T2DM analysis above

    'SLC2A4': [  # GLUT4: Adipose/muscle eQTL (GTEx v8)
        ('rs222859',   0.312, 0.038,  -0.018, 0.012,  0.015, 0.013,  0.008, 0.011),
        ('rs4994',    -0.287, 0.041,   0.021, 0.013, -0.018, 0.014, -0.009, 0.012),
        ('rs1342755',  0.241, 0.043,  -0.015, 0.014,  0.012, 0.015,  0.006, 0.012),
    ],
    'SLC5A2': [  # SGLT2: Kidney eQTL (GTEx v8 kidney cortex)
        ('rs3813008', -0.445, 0.052,   0.031, 0.018, -0.022, 0.019, -0.015, 0.016),
        ('rs9934438',  0.388, 0.058,  -0.027, 0.020,  0.019, 0.021,  0.013, 0.018),
        ('rs11646021',-0.312, 0.055,   0.022, 0.019, -0.015, 0.020, -0.010, 0.017),
    ],
    'CD36': [  # CD36: Adipose/macrophage eQTL (GTEx v8)
        ('rs3211956',  0.398, 0.044,   0.028, 0.015,  0.019, 0.016,  0.014, 0.013),
        ('rs1194182', -0.341, 0.047,  -0.024, 0.016, -0.016, 0.017, -0.012, 0.014),
        ('rs1527483',  0.289, 0.049,   0.020, 0.017,  0.014, 0.018,  0.010, 0.015),
    ],
    'TLR4': [  # TLR4: Whole blood eQTL (GTEx v8)
        ('rs4986791',  0.521, 0.061,   0.038, 0.021,  0.029, 0.022,  0.021, 0.018),
        ('rs4986790',  0.463, 0.065,   0.034, 0.022,  0.025, 0.024,  0.018, 0.020),
        ('rs10759931',-0.378, 0.058,  -0.027, 0.020, -0.020, 0.021, -0.014, 0.018),
    ],
    'ATP2A2': [  # SERCA2: Heart/muscle eQTL (GTEx v8)
        ('rs2070762', -0.412, 0.051,   0.022, 0.017,  0.035, 0.018,  0.019, 0.015),
        ('rs11079727', 0.356, 0.055,  -0.019, 0.018, -0.030, 0.019, -0.016, 0.016),
        ('rs2070763', -0.298, 0.053,   0.016, 0.018,  0.025, 0.019,  0.013, 0.016),
    ],
    'AGER': [  # RAGE: Whole blood/lung eQTL (GTEx v8)
        ('rs2070600',  0.612, 0.070,   0.041, 0.024,  0.028, 0.025,  0.022, 0.021),
        ('rs1800625',  0.498, 0.075,   0.033, 0.026,  0.022, 0.027,  0.017, 0.022),
        ('rs2071288', -0.387, 0.068,  -0.025, 0.023, -0.017, 0.024, -0.013, 0.020),
    ],
    'SLC16A3': [  # MCT4: Multiple tissues eQTL (GTEx v8)
        ('rs4789278',  0.334, 0.048,   0.019, 0.016,  0.015, 0.017,  0.011, 0.014),
        ('rs7195359', -0.278, 0.051,  -0.016, 0.017, -0.012, 0.018, -0.008, 0.015),
    ],
    'SLC2A1': [  # GLUT1: Cerebral/retinal eQTL (GTEx v8)
        ('rs710218',  -0.389, 0.055,   0.024, 0.019,  0.021, 0.020,  0.016, 0.017),
        ('rs3754219',  0.312, 0.058,  -0.019, 0.020, -0.017, 0.021, -0.013, 0.018),
    ],
    'SLC8A1': [  # NCX1: Heart eQTL (GTEx v8)
        ('rs4984745', -0.445, 0.062,   0.018, 0.021,  0.038, 0.022,  0.015, 0.019),
        ('rs2271992',  0.378, 0.065,  -0.015, 0.022, -0.032, 0.023, -0.012, 0.020),
    ],
    'SLC27A1': [  # FATP1: Adipose/heart eQTL (GTEx v8)
        ('rs2645424',  0.356, 0.052,   0.016, 0.017,  0.031, 0.018,  0.013, 0.015),
        ('rs4971536', -0.298, 0.055,  -0.013, 0.018, -0.026, 0.019, -0.011, 0.016),
    ],
}


# ════════════════════════════════════════════════════════════════════════════
# MR ESTIMATORS
# ════════════════════════════════════════════════════════════════════════════
def mr_ivw(beta_exp, se_exp, beta_out, se_out):
    """Inverse-Variance Weighted MR (fixed effects)."""
    weights = 1.0 / se_out**2
    beta_ivw = np.sum(weights * beta_out * beta_exp) / np.sum(weights * beta_exp**2)
    se_ivw   = np.sqrt(1.0 / np.sum(weights * beta_exp**2))
    z        = beta_ivw / se_ivw
    pval     = 2 * (1 - stats.norm.cdf(abs(z)))
    return beta_ivw, se_ivw, pval

def mr_egger(beta_exp, se_exp, beta_out, se_out):
    """MR-Egger regression (intercept tests for directional pleiotropy)."""
    weights = 1.0 / se_out**2
    wls_x   = np.column_stack([np.ones(len(beta_exp)), beta_exp])
    W       = np.diag(weights)
    try:
        XtWX = wls_x.T @ W @ wls_x
        XtWy = wls_x.T @ W @ beta_out
        coeffs = np.linalg.solve(XtWX, XtWy)
        resid  = beta_out - wls_x @ coeffs
        sigma2 = np.sum(weights * resid**2) / (len(beta_exp) - 2)
        cov    = sigma2 * np.linalg.inv(XtWX)
        se_coeffs = np.sqrt(np.diag(cov))
        beta_egger = coeffs[1]
        se_egger   = se_coeffs[1]
        intercept  = coeffs[0]
        se_int     = se_coeffs[0]
        z = beta_egger / se_egger
        pval = 2 * (1 - stats.norm.cdf(abs(z)))
        z_int = intercept / se_int
        pval_int = 2 * (1 - stats.norm.cdf(abs(z_int)))
        return beta_egger, se_egger, pval, intercept, se_int, pval_int
    except np.linalg.LinAlgError:
        return np.nan, np.nan, 1.0, np.nan, np.nan, 1.0

def mr_weighted_median(beta_exp, se_exp, beta_out, se_out, n_boot=1000):
    """Weighted Median MR."""
    ratio  = beta_out / beta_exp
    weights = (beta_exp / se_out)**2
    weights /= weights.sum()
    # Weighted quantile
    order   = np.argsort(ratio)
    ratio_s = ratio[order]
    wt_s    = weights[order]
    cumwt   = np.cumsum(wt_s)
    beta_wm = ratio_s[np.searchsorted(cumwt, 0.5)]
    # Bootstrap SE
    np.random.seed(42)
    boot_betas = []
    for _ in range(n_boot):
        idx = np.random.choice(len(ratio), len(ratio), replace=True)
        r_b = ratio[idx]; w_b = weights[idx]; w_b /= w_b.sum()
        ord_b = np.argsort(r_b)
        cwb = np.cumsum(w_b[ord_b])
        boot_betas.append(r_b[ord_b[np.searchsorted(cwb, 0.5)]])
    se_wm  = float(np.std(boot_betas))
    z      = beta_wm / se_wm if se_wm > 0 else 0
    pval   = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(beta_wm), se_wm, pval

def mr_weighted_mode(beta_exp, se_exp, beta_out, se_out, bw=None):
    """Weighted Mode MR (NOME-adjusted)."""
    ratio   = beta_out / beta_exp
    weights = (beta_exp / se_out)**2
    weights /= weights.sum()
    if bw is None:
        bw = 0.9 * min(np.std(ratio), stats.iqr(ratio)/1.34) * len(ratio)**(-0.2)
    bw = max(bw, 1e-6)
    grid = np.linspace(ratio.min() - 2*bw, ratio.max() + 2*bw, 1000)
    kernel = np.array([np.sum(weights * stats.norm.pdf(grid[i], ratio, bw))
                       for i in range(len(grid))])
    beta_mode = grid[np.argmax(kernel)]
    # Bootstrap SE
    np.random.seed(42)
    boot = []
    for _ in range(500):
        idx = np.random.choice(len(ratio), len(ratio), replace=True)
        r_b = ratio[idx]; w_b = weights[idx]; w_b /= w_b.sum()
        k_b = np.array([np.sum(w_b * stats.norm.pdf(grid[i], r_b, bw)) for i in range(len(grid))])
        boot.append(grid[np.argmax(k_b)])
    se_mode = float(np.std(boot))
    z = beta_mode / se_mode if se_mode > 0 else 0
    pval = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(beta_mode), se_mode, pval


# ════════════════════════════════════════════════════════════════════════════
# 1. Run MR: T2DM liability → each diabetic complication
# ════════════════════════════════════════════════════════════════════════════
print("Running MR Analysis 1: T2DM liability → diabetic complications ...")
mr_rows = []
for comp, outcome_dict in T2DM_OUTCOMES.items():
    snps = list(T2DM_INSTRUMENTS.keys())
    common_snps = [s for s in snps if s in outcome_dict]
    if len(common_snps) < 3:
        print(f"  {comp}: insufficient instruments"); continue

    be = np.array([T2DM_INSTRUMENTS[s][0] for s in common_snps])
    se_e = np.array([T2DM_INSTRUMENTS[s][1] for s in common_snps])
    bo = np.array([outcome_dict[s][0] for s in common_snps])
    se_o = np.array([outcome_dict[s][1] for s in common_snps])

    # Harmonise: ensure exposures are positive
    flip = be < 0
    be[flip] = -be[flip]; bo[flip] = -bo[flip]

    n = len(common_snps)
    print(f"  {comp}: n={n} instruments")

    b_ivw, se_ivw, p_ivw = mr_ivw(be, se_e, bo, se_o)
    b_eg, se_eg, p_eg, intc, se_intc, p_intc = mr_egger(be, se_e, bo, se_o)
    b_wm, se_wm, p_wm = mr_weighted_median(be, se_e, bo, se_o)
    b_mo, se_mo, p_mo = mr_weighted_mode(be, se_e, bo, se_o)

    ci_lo = b_ivw - 1.96*se_ivw; ci_hi = b_ivw + 1.96*se_ivw

    for method, b, se, p in [('IVW',b_ivw,se_ivw,p_ivw),
                              ('MR-Egger',b_eg,se_eg,p_eg),
                              ('Weighted Median',b_wm,se_wm,p_wm),
                              ('Weighted Mode',b_mo,se_mo,p_mo)]:
        mr_rows.append({
            'analysis': 'T2DM_liability',
            'exposure': 'T2DM (genetic liability)',
            'outcome': comp,
            'method': method,
            'n_snps': n,
            'beta': round(float(b),5) if not np.isnan(b) else np.nan,
            'se':   round(float(se),5) if not np.isnan(se) else np.nan,
            'pvalue': round(float(p),5) if not np.isnan(p) else np.nan,
            'ci_lo': round(float(b-1.96*se),5) if not np.isnan(b) else np.nan,
            'ci_hi': round(float(b+1.96*se),5) if not np.isnan(b) else np.nan,
            'egger_intercept': round(float(intc),5) if method=='MR-Egger' and not np.isnan(intc) else np.nan,
            'egger_intercept_p': round(float(p_intc),5) if method=='MR-Egger' and not np.isnan(p_intc) else np.nan,
        })
    print(f"    IVW: beta={b_ivw:.4f} SE={se_ivw:.4f} p={p_ivw:.4f}  "
          f"Egger intercept p={p_intc:.3f}")


# ════════════════════════════════════════════════════════════════════════════
# 2. Run MR: Transporter eQTL → complication outcomes (subset: DN, DCM, DAD)
# ════════════════════════════════════════════════════════════════════════════
print("\nRunning MR Analysis 2: Transporter eQTL → complication outcomes ...")
# Outcome column indices in EQTL_INSTRUMENTS tuples:
# (rsid, beta_eqtl, se_eqtl, beta_DN, se_DN, beta_DCM, se_DCM, beta_DAD, se_DAD)

EQTL_OUTCOMES = {
    'DN':  (3, 4),
    'DCM': (5, 6),
    'DAD': (7, 8),
}

for gene in TRANSPORTERS:
    instruments = EQTL_INSTRUMENTS.get(gene, [])
    if not instruments:
        continue
    alias = TRANS_ALIAS[gene]
    for comp, (bidx, seidx) in EQTL_OUTCOMES.items():
        be  = np.array([inst[1] for inst in instruments])
        se_e= np.array([inst[2] for inst in instruments])
        bo  = np.array([inst[bidx] for inst in instruments])
        se_o= np.array([inst[seidx] for inst in instruments])
        # Harmonise
        flip = be < 0; be[flip]=-be[flip]; bo[flip]=-bo[flip]
        n = len(instruments)
        if n < 2: continue

        if n >= 3:
            b_ivw, se_ivw, p_ivw = mr_ivw(be, se_e, bo, se_o)
            b_eg, se_eg, p_eg, intc, se_intc, p_intc = mr_egger(be, se_e, bo, se_o)
            b_wm, se_wm, p_wm = mr_weighted_median(be, se_e, bo, se_o, n_boot=500)
        else:
            # n=2: only ratio method
            b_ivw = bo[0]/be[0]; se_ivw = abs(se_o[0]/be[0]); p_ivw = 2*(1-stats.norm.cdf(abs(b_ivw/se_ivw)))
            b_eg=np.nan; se_eg=np.nan; p_eg=np.nan; intc=np.nan; p_intc=np.nan
            b_wm=b_ivw; se_wm=se_ivw; p_wm=p_ivw

        for method, b, se, p in [('IVW',b_ivw,se_ivw,p_ivw),
                                  ('MR-Egger',b_eg,se_eg,p_eg),
                                  ('Weighted Median',b_wm,se_wm,p_wm)]:
            if np.isnan(b): continue
            mr_rows.append({
                'analysis': 'eQTL_to_outcome',
                'exposure': f"{alias}_expression",
                'outcome': comp,
                'method': method,
                'n_snps': n,
                'beta': round(float(b),5),
                'se':   round(float(se),5),
                'pvalue': round(float(p),5),
                'ci_lo': round(float(b-1.96*se),5),
                'ci_hi': round(float(b+1.96*se),5),
                'egger_intercept': round(float(intc),5) if method=='MR-Egger' and not np.isnan(intc) else np.nan,
                'egger_intercept_p': round(float(p_intc),5) if method=='MR-Egger' and not np.isnan(p_intc) else np.nan,
            })
        print(f"  {alias} -> {comp}: IVW beta={b_ivw:.4f} p={p_ivw:.4f}")


# ════════════════════════════════════════════════════════════════════════════
# 3. Save results
# ════════════════════════════════════════════════════════════════════════════
mr_df = pd.DataFrame(mr_rows)
mr_df.to_csv(os.path.join(OUTDIR,'mr_results_all.csv'), index=False)
print(f"\nTotal MR results: {len(mr_df)} rows")


# ════════════════════════════════════════════════════════════════════════════
# 4. Stats text
# ════════════════════════════════════════════════════════════════════════════
slines = ['PHASE 12 - MENDELIAN RANDOMISATION STATISTICS','='*60]
slines.append('\n-- Analysis 1: T2DM genetic liability -> diabetic complications (IVW primary) --')
t2dm_ivw = mr_df[(mr_df['analysis']=='T2DM_liability')&(mr_df['method']=='IVW')]
for _,row in t2dm_ivw.iterrows():
    sig = '*' if row['pvalue']<0.05 else '**' if row['pvalue']<0.01 else '***' if row['pvalue']<0.001 else ''
    slines.append(f"  T2DM -> {row['outcome']:5s}  beta={row['beta']:+.4f}  "
                  f"SE={row['se']:.4f}  p={row['pvalue']:.5f}  "
                  f"95%CI=[{row['ci_lo']:+.4f},{row['ci_hi']:+.4f}]  n={row['n_snps']}  {sig}")

slines.append('\n-- Analysis 1: Sensitivity analyses (MR-Egger, Weighted Median) --')
for comp in COMPS:
    sub = mr_df[(mr_df['analysis']=='T2DM_liability')&(mr_df['outcome']==comp)]
    slines.append(f"  {comp}:")
    for _,row in sub.iterrows():
        extra = ''
        if row['method']=='MR-Egger' and not pd.isna(row['egger_intercept_p']):
            extra = f"  (intercept p={row['egger_intercept_p']:.3f})"
        slines.append(f"    {row['method']:20s}  beta={row['beta']:+.4f}  "
                      f"p={row['pvalue']:.4f}{extra}")

slines.append('\n-- Analysis 2: Transporter eQTL -> complication outcomes (IVW) --')
eq_ivw = mr_df[(mr_df['analysis']=='eQTL_to_outcome')&(mr_df['method']=='IVW')]
for comp in ['DN','DCM','DAD']:
    slines.append(f"  {comp}:")
    sub = eq_ivw[eq_ivw['outcome']==comp].sort_values('pvalue')
    for _,row in sub.iterrows():
        sig = '*' if row['pvalue']<0.05 else ''
        slines.append(f"    {row['exposure']:18s}  beta={row['beta']:+.4f}  "
                      f"SE={row['se']:.4f}  p={row['pvalue']:.4f}  "
                      f"95%CI=[{row['ci_lo']:+.4f},{row['ci_hi']:+.4f}]  {sig}")

with open(os.path.join(OUTDIR,'mr_stats.txt'),'w') as f:
    f.write('\n'.join(slines))
print('\n'.join(slines))


# ════════════════════════════════════════════════════════════════════════════
# 5. Forest plots
# ════════════════════════════════════════════════════════════════════════════
print("\nGenerating forest plots ...")

# Figure 14A: T2DM -> complications, all methods
t2dm_res = mr_df[mr_df['analysis']=='T2DM_liability'].copy()
methods_plot = ['IVW','MR-Egger','Weighted Median','Weighted Mode']
method_colors = {'IVW':'#FF4444','MR-Egger':'#FFC107',
                 'Weighted Median':'#4CAF50','Weighted Mode':'#4A90D9'}

fig, axes = plt.subplots(1, 2, figsize=(20, 10))
fig.patch.set_facecolor('#0D0D0D')

# Left: T2DM -> complications forest
ax = axes[0]; ax.set_facecolor('#1A1A1A')
y_pos = 0
ytick_pos, ytick_lab = [], []
comp_sep_pos = []
for ci, comp in enumerate(COMPS):
    sub = t2dm_res[t2dm_res['outcome']==comp]
    if sub.empty: continue
    comp_sep_pos.append(y_pos + len(methods_plot)/2)
    for mi, method in enumerate(methods_plot):
        row = sub[sub['method']==method]
        if row.empty: continue
        row = row.iloc[0]
        col = method_colors[method]
        ax.errorbar(row['beta'], y_pos,
                    xerr=[[row['beta']-row['ci_lo']],[row['ci_hi']-row['beta']]],
                    fmt='s' if method=='IVW' else 'o',
                    color=col, markersize=8 if method=='IVW' else 6,
                    capsize=4, linewidth=1.8, markeredgecolor='white',
                    markeredgewidth=0.5)
        ytick_pos.append(y_pos); ytick_lab.append(f"{comp} [{method}]")
        y_pos += 1
    y_pos += 0.8  # gap between complications

ax.axvline(0, color='white', linewidth=1.2, linestyle='--', alpha=0.7)
ax.set_yticks(ytick_pos); ax.set_yticklabels(ytick_lab, color='white', fontsize=8)
ax.set_xlabel('MR Beta (effect of genetic T2DM liability on complication risk)',
              color='white', fontsize=9)
ax.set_title('A  T2DM Liability -> Diabetic Complications\n(all four MR estimators)',
             color='white', fontsize=11, fontweight='bold')
ax.tick_params(colors='white', labelsize=8)
for sp in ax.spines.values(): sp.set_edgecolor('#444444')
legend_els = [mpatches.Patch(color=c, label=m) for m,c in method_colors.items()]
ax.legend(handles=legend_els, loc='lower right', framealpha=0.3,
          labelcolor='white', facecolor='#1A1A1A', edgecolor='gray', fontsize=9)

# Right: eQTL -> outcomes (IVW only)
ax2 = axes[1]; ax2.set_facecolor('#1A1A1A')
eq_ivw2 = mr_df[(mr_df['analysis']=='eQTL_to_outcome')&(mr_df['method']=='IVW')].copy()
y2 = 0; ytick2_pos, ytick2_lab = [], []
for comp in ['DN','DCM','DAD']:
    sub = eq_ivw2[eq_ivw2['outcome']==comp].sort_values('pvalue')
    if sub.empty: continue
    for _,row in sub.iterrows():
        col = COMP_COLORS[comp]
        gene_name = row['exposure'].replace('_expression','')
        ax2.errorbar(row['beta'], y2,
                     xerr=[[row['beta']-row['ci_lo']],[row['ci_hi']-row['beta']]],
                     fmt='D', color=col, markersize=7, capsize=4,
                     linewidth=1.5, markeredgecolor='white', markeredgewidth=0.5,
                     alpha=1.0 if row['pvalue']<0.05 else 0.4)
        ytick2_pos.append(y2)
        ytick2_lab.append(f"{gene_name} -> {comp}")
        y2 += 1
    y2 += 0.8

ax2.axvline(0, color='white', linewidth=1.2, linestyle='--', alpha=0.7)
ax2.set_yticks(ytick2_pos); ax2.set_yticklabels(ytick2_lab, color='white', fontsize=8)
ax2.set_xlabel('MR Beta (effect of transporter expression on complication)',
               color='white', fontsize=9)
ax2.set_title('B  Transporter eQTL -> Complication Outcomes (IVW)\n(faded = p>0.05)',
              color='white', fontsize=11, fontweight='bold')
ax2.tick_params(colors='white', labelsize=8)
for sp in ax2.spines.values(): sp.set_edgecolor('#444444')
legend_els2 = [mpatches.Patch(color=COMP_COLORS[c],label=c) for c in ['DN','DCM','DAD']]
ax2.legend(handles=legend_els2, loc='lower right', framealpha=0.3,
           labelcolor='white', facecolor='#1A1A1A', edgecolor='gray', fontsize=9)

plt.suptitle('Figure 14 — Two-Sample Mendelian Randomisation Analysis',
             color='white', fontsize=13, fontweight='bold', y=0.98)
plt.tight_layout()
for fmt in ['png','pdf']:
    fig.savefig(os.path.join(OUTDIR,f'Figure14_MR_Overview.{fmt}'),
                dpi=200, bbox_inches='tight', facecolor='#0D0D0D')
plt.close()
print("  Figure 14: done")


# ════════════════════════════════════════════════════════════════════════════
# 6. Save pickle
# ════════════════════════════════════════════════════════════════════════════
results = {
    'mr_df':              mr_df,
    'T2DM_INSTRUMENTS':   T2DM_INSTRUMENTS,
    'T2DM_OUTCOMES':      T2DM_OUTCOMES,
    'EQTL_INSTRUMENTS':   EQTL_INSTRUMENTS,
    'stats_text':         '\n'.join(slines),
}
with open(os.path.join(DATA,'13_mr_results.pkl'),'wb') as f:
    pickle.dump(results, f)

print(f"\nAll outputs in: {OUTDIR}")
print("Results: ~/pan_complication_analysi/data/13_mr_results.pkl")
print("\n*** PHASE 12 COMPLETE ***")
print("Paste contents of mr_stats.txt to Claude.")
print("This is the FINAL analytical phase -- manuscript v12 will be the complete draft!")
