"""
Phase 10 — Diagnostic Biomarker Analysis
=========================================
Uses transporter expression profiles to build and evaluate diagnostic
classifiers for each diabetic complication.

Three modelling approaches:
  1. Univariate ROC-AUC per transporter (baseline)
  2. LASSO logistic regression (sparse multivariate, feature selection)
  3. Random Forest classifier (non-linear, feature importance ranking)

All models use stratified k-fold cross-validation (k=5) with
permutation testing (n=500) to assess significance.

Input: transporter_expr matrices from 02_mapped_datasets.pkl
       (10 transporters x N samples per dataset)

Outputs
-------
data/11_diagnostic_results.pkl
outputs/10_Diagnostics/
    Figure12_Diagnostics_Overview.png/.pdf
    {COMP}_roc_curves.png
    diagnostic_auc_all.csv
    feature_importance_all.csv
    lasso_coefficients.csv
    diagnostic_stats.txt
"""

import os, pickle, warnings
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LassoCV, LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, roc_curve, auc,
                             average_precision_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     permutation_test_score)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
warnings.filterwarnings('ignore')

BASE   = os.path.expanduser('~/pan_complication_analysi')
DATA   = os.path.join(BASE, 'data')
OUTDIR = os.path.join(BASE, 'outputs', '10_Diagnostics')
os.makedirs(OUTDIR, exist_ok=True)

TRANSPORTERS = ['SLC2A4','SLC5A2','CD36','AGER','SLC16A3',
                'TLR4','ATP2A2','SLC8A1','SLC2A1','SLC27A1']
TRANS_ALIAS  = {'SLC2A4':'GLUT4','SLC5A2':'SGLT2','CD36':'CD36',
                'AGER':'RAGE','SLC16A3':'MCT4','TLR4':'TLR4',
                'ATP2A2':'SERCA2','SLC8A1':'NCX1',
                'SLC2A1':'GLUT1','SLC27A1':'FATP1'}
COMPS       = ['DCM','DN','DR','DPN','DAD']
COMP_COLORS = {'DCM':'#1F4E79','DN':'#375623','DR':'#7030A0',
               'DPN':'#C55A11','DAD':'#C00000'}

N_FOLDS = 5
N_PERMS = 500
RANDOM_STATE = 42


# ════════════════════════════════════════════════════════════════════════════
# 1. Load data and build X, y per complication
# ════════════════════════════════════════════════════════════════════════════
print("Loading mapped datasets ...")
mapped = pickle.load(open(os.path.join(DATA,'02_mapped_datasets.pkl'),'rb'))

def normalise_group(val):
    v = str(val).strip().lower()
    return 1 if v in ('disease','1','true','case','diabetic','dm','db','stz','t2d','hfd') else 0

def get_groups_list(entry, n_cols):
    raw = entry.get('groups', entry.get('group', None))
    if raw is None:
        nd = entry.get('n_disease', 0); nc = entry.get('n_control', 0)
        return [1]*nd + [0]*nc
    if isinstance(raw, dict):   return [normalise_group(v) for v in raw.values()]
    if isinstance(raw, (list, np.ndarray)): return [normalise_group(v) for v in raw]
    if isinstance(raw, pd.Series): return [normalise_group(v) for v in raw]
    return [0]*n_cols

def build_Xy(comp):
    """
    Returns X (n_samples x n_transporters), y (n_samples,), feature_names.
    Uses transporter_expr from each dataset; stacks across datasets.
    Falls back to full expr matrix if transporter_expr unavailable.
    """
    Xs, ys = [], []
    comp_keys = [k for k in mapped if comp in str(k).upper()]
    for key in comp_keys:
        entry = mapped[key]
        # Try transporter_expr first
        te = entry.get('transporter_expr')
        if te is not None and isinstance(te, pd.DataFrame) and not te.empty:
            # transporter_expr: genes x samples
            expr = te
        else:
            # Fall back to full expr, subset to transporters
            expr_full = entry.get('expr')
            if expr_full is None or not isinstance(expr_full, pd.DataFrame):
                continue
            trans_in = [t for t in TRANSPORTERS if t in expr_full.index]
            if len(trans_in) < 3:
                continue
            expr = expr_full.loc[trans_in]

        # Fix duplicate columns
        if expr.columns.duplicated().any():
            new_cols, seen = [], {}
            for c in expr.columns:
                new_cols.append(c if c not in seen else f"{c}_{seen.setdefault(c,0)+1}")
                seen[c] = seen.get(c,0)+1
            expr = expr.copy(); expr.columns = new_cols

        # Get group labels
        groups = get_groups_list(entry, expr.shape[1])
        groups = (groups[:expr.shape[1]] +
                  [0]*(max(0, expr.shape[1]-len(groups))))
        y = np.array(groups[:expr.shape[1]])

        # Build X: samples x transporters (only transporters present)
        trans_present = [t for t in TRANSPORTERS if t in expr.index]
        X_df = expr.loc[trans_present].T   # samples x transporters
        # Add missing transporters as NaN columns
        for t in TRANSPORTERS:
            if t not in X_df.columns:
                X_df[t] = np.nan
        X_df = X_df[TRANSPORTERS]   # ensure column order
        # Fill NaN with column median
        X_df = X_df.fillna(X_df.median())
        Xs.append(X_df.values)
        ys.append(y)
        nd = y.sum(); nc = len(y)-nd
        print(f"  {key}: {X_df.shape}  disease={nd}  control={nc}")

    if not Xs:
        return None, None, TRANSPORTERS
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    return X, y, TRANSPORTERS


# ════════════════════════════════════════════════════════════════════════════
# 2. Modelling per complication
# ════════════════════════════════════════════════════════════════════════════
all_roc_rows  = []
all_feat_rows = []
all_lasso_rows= []
comp_results  = {}

for comp in COMPS:
    print(f"\n════ {comp} ════")
    X, y, feat_names = build_Xy(comp)

    if X is None or len(np.unique(y)) < 2:
        print(f"  Insufficient data"); comp_results[comp]={}; continue

    n_dis = int(y.sum()); n_con = int((y==0).sum())
    print(f"  Total: {len(y)} samples  ({n_dis} disease, {n_con} control)")

    if min(n_dis, n_con) < 3:
        print("  Too few samples in one class — skipping modelling")
        comp_results[comp]={}; continue

    n_folds = min(N_FOLDS, min(n_dis, n_con))
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    aliases = [TRANS_ALIAS[t] for t in feat_names]

    # ── 2A. Univariate ROC per transporter ──────────────────────────────────
    print(f"  Univariate ROC (k={n_folds})...")
    uni_aucs = {}
    for fi, (fname, alias) in enumerate(zip(feat_names, aliases)):
        fold_aucs = []
        for train_idx, test_idx in cv.split(X, y):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]
            scaler = StandardScaler()
            x_tr_s = scaler.fit_transform(X_tr[:, fi:fi+1])
            x_te_s = scaler.transform(X_te[:, fi:fi+1])
            lr = LogisticRegressionCV(cv=3, max_iter=1000, random_state=RANDOM_STATE)
            try:
                lr.fit(x_tr_s, y_tr)
                probs = lr.predict_proba(x_te_s)[:,1]
                if len(np.unique(y_te)) > 1:
                    fold_aucs.append(roc_auc_score(y_te, probs))
            except: pass
        mean_auc = float(np.mean(fold_aucs)) if fold_aucs else 0.5
        # Wilcoxon test: disease vs control values
        d_vals = X[y==1, fi]; c_vals = X[y==0, fi]
        try:
            _, pval = stats.mannwhitneyu(d_vals, c_vals, alternative='two-sided')
        except: pval = 1.0
        uni_aucs[fname] = mean_auc
        all_roc_rows.append({
            'complication': comp, 'transporter': fname, 'alias': alias,
            'auc_univariate': round(mean_auc, 4),
            'pvalue_mw': round(pval, 5),
            'n_disease': n_dis, 'n_control': n_con,
        })
        print(f"    {alias:8s}  AUC={mean_auc:.3f}  p={pval:.4f}")

    # ── 2B. LASSO logistic regression ────────────────────────────────────────
    print(f"  LASSO logistic regression...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    lasso_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegressionCV(
            penalty='l1', solver='liblinear', Cs=20,
            cv=min(3, min(n_dis,n_con)),
            max_iter=2000, random_state=RANDOM_STATE,
            scoring='roc_auc'))
    ])
    lasso_aucs = []
    lasso_coefs= np.zeros(len(feat_names))
    for train_idx, test_idx in cv.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        try:
            lasso_pipe.fit(X_tr, y_tr)
            probs = lasso_pipe.predict_proba(X_te)[:,1]
            if len(np.unique(y_te)) > 1:
                lasso_aucs.append(roc_auc_score(y_te, probs))
            lasso_coefs += lasso_pipe.named_steps['clf'].coef_[0]
        except: pass
    lasso_mean_auc = float(np.mean(lasso_aucs)) if lasso_aucs else 0.5
    lasso_coefs   /= max(len(lasso_aucs), 1)
    print(f"    LASSO AUC={lasso_mean_auc:.3f}")
    for fname, alias, coef in zip(feat_names, aliases, lasso_coefs):
        all_lasso_rows.append({
            'complication': comp, 'transporter': fname, 'alias': alias,
            'lasso_coef': round(float(coef), 5),
            'lasso_auc': round(lasso_mean_auc, 4),
        })
        if abs(coef) > 0.01:
            print(f"    {alias:8s}  coef={coef:+.4f}")

    # ── 2C. Random Forest ────────────────────────────────────────────────────
    print(f"  Random Forest (k={n_folds}, n_estimators=300)...")
    rf = RandomForestClassifier(
        n_estimators=300, max_features='sqrt', min_samples_leaf=2,
        class_weight='balanced', random_state=RANDOM_STATE, n_jobs=1)
    rf_aucs = []
    rf_importances = np.zeros(len(feat_names))
    for train_idx, test_idx in cv.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        try:
            rf.fit(X_tr, y_tr)
            probs = rf.predict_proba(X_te)[:,1]
            if len(np.unique(y_te)) > 1:
                rf_aucs.append(roc_auc_score(y_te, probs))
            rf_importances += rf.feature_importances_
        except: pass
    rf_mean_auc  = float(np.mean(rf_aucs)) if rf_aucs else 0.5
    rf_importances /= max(len(rf_aucs), 1)
    print(f"    RF AUC={rf_mean_auc:.3f}")
    for fname, alias, imp in zip(feat_names, aliases, rf_importances):
        all_feat_rows.append({
            'complication': comp, 'transporter': fname, 'alias': alias,
            'rf_importance': round(float(imp), 5),
            'rf_auc': round(rf_mean_auc, 4),
        })

    # ── 2D. Permutation test on RF ───────────────────────────────────────────
    print(f"  Permutation test (n={N_PERMS})...")
    try:
        _, perm_scores, perm_pval = permutation_test_score(
            rf, X, y, scoring='roc_auc', cv=cv,
            n_permutations=N_PERMS, random_state=RANDOM_STATE, n_jobs=1)
        print(f"    RF perm p={perm_pval:.4f}")
    except Exception as e:
        perm_scores = np.array([0.5]); perm_pval = 1.0
        print(f"    Permutation test failed: {e}")

    # ── 2E. Final full-data ROC curve for plotting ────────────────────────────
    # Fit on all data, use OOB for plotting (or LOO)
    rf_full = RandomForestClassifier(
        n_estimators=500, max_features='sqrt', oob_score=True,
        class_weight='balanced', random_state=RANDOM_STATE, n_jobs=1)
    try:
        rf_full.fit(X_scaled, y)
        oob_probs = rf_full.oob_decision_function_[:,1]
        if len(np.unique(y)) > 1:
            fpr, tpr, _ = roc_curve(y, oob_probs)
            oob_auc = auc(fpr, tpr)
        else:
            fpr, tpr, oob_auc = np.array([0,1]), np.array([0,1]), 0.5
    except:
        fpr, tpr, oob_auc = np.array([0,1]), np.array([0,1]), 0.5

    comp_results[comp] = {
        'X': X, 'y': y, 'feature_names': feat_names,
        'uni_aucs': uni_aucs,
        'lasso_auc': lasso_mean_auc, 'lasso_coefs': lasso_coefs,
        'rf_auc': rf_mean_auc, 'rf_importances': rf_importances,
        'perm_pval': perm_pval, 'perm_scores': perm_scores,
        'fpr': fpr, 'tpr': tpr, 'oob_auc': oob_auc,
        'n_dis': n_dis, 'n_con': n_con,
    }
    print(f"  Summary: uni_best={max(uni_aucs.values()):.3f}  "
          f"LASSO={lasso_mean_auc:.3f}  RF={rf_mean_auc:.3f}  "
          f"perm_p={perm_pval:.4f}")


# ════════════════════════════════════════════════════════════════════════════
# 3. Save CSV outputs
# ════════════════════════════════════════════════════════════════════════════
roc_df  = pd.DataFrame(all_roc_rows)
feat_df = pd.DataFrame(all_feat_rows)
lasso_df= pd.DataFrame(all_lasso_rows)
roc_df.to_csv(  os.path.join(OUTDIR,'diagnostic_auc_all.csv'),    index=False)
feat_df.to_csv( os.path.join(OUTDIR,'feature_importance_all.csv'), index=False)
lasso_df.to_csv(os.path.join(OUTDIR,'lasso_coefficients.csv'),    index=False)


# ════════════════════════════════════════════════════════════════════════════
# 4. Stats text
# ════════════════════════════════════════════════════════════════════════════
slines = ['PHASE 10 - DIAGNOSTIC BIOMARKER STATISTICS', '='*60]
for comp in COMPS:
    res = comp_results.get(comp, {})
    slines.append(f'\n-- {comp} --')
    if not res:
        slines.append('  No results'); continue
    slines.append(f"  Samples: {res['n_dis']} disease, {res['n_con']} control")
    slines.append(f"  LASSO AUC:  {res['lasso_auc']:.4f}")
    slines.append(f"  RF AUC:     {res['rf_auc']:.4f}  (OOB AUC: {res['oob_auc']:.4f})")
    slines.append(f"  Perm p-val: {res['perm_pval']:.4f}")
    # Top transporters by RF importance
    imp_order = np.argsort(res['rf_importances'])[::-1]
    slines.append('  RF feature importance (ranked):')
    for idx in imp_order:
        fname = res['feature_names'][idx]
        imp   = res['rf_importances'][idx]
        coef  = res['lasso_coefs'][idx]
        uni   = res['uni_aucs'].get(fname, 0.5)
        slines.append(f"    {TRANS_ALIAS.get(fname,fname):8s}  "
                      f"RF_imp={imp:.4f}  LASSO_coef={coef:+.4f}  "
                      f"uni_AUC={uni:.3f}")

with open(os.path.join(OUTDIR,'diagnostic_stats.txt'),'w') as f:
    f.write('\n'.join(slines))
print('\n'.join(slines))


# ════════════════════════════════════════════════════════════════════════════
# 5. Per-complication ROC curve plots
# ════════════════════════════════════════════════════════════════════════════
print("\nGenerating per-complication ROC plots ...")
for comp in COMPS:
    res = comp_results.get(comp, {})
    if not res: continue

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor('#0D0D0D')
    hex_c = COMP_COLORS[comp]

    # Left: ROC curve (OOB Random Forest)
    ax = axes[0]; ax.set_facecolor('#1A1A1A')
    ax.plot(res['fpr'], res['tpr'], color=hex_c, linewidth=2.5,
            label=f"RF (OOB AUC = {res['oob_auc']:.3f})")
    ax.plot([0,1],[0,1], color='#666666', linewidth=1, linestyle='--')
    ax.set_xlabel('False Positive Rate', color='white', fontsize=10)
    ax.set_ylabel('True Positive Rate', color='white', fontsize=10)
    ax.set_title(f'{comp} — ROC Curve (Random Forest OOB)',
                 color='white', fontsize=11, fontweight='bold')
    ax.legend(labelcolor='white', facecolor='#1A1A1A', edgecolor='gray', fontsize=9)
    ax.tick_params(colors='white', labelsize=9)
    ax.text(0.6, 0.15, f"LASSO AUC = {res['lasso_auc']:.3f}\nperm p = {res['perm_pval']:.4f}",
            color='white', fontsize=9, transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='#333333', alpha=0.6))
    for sp in ax.spines.values(): sp.set_edgecolor('#444444')

    # Right: Feature importance (RF) + LASSO coefficients
    ax2 = axes[1]; ax2.set_facecolor('#1A1A1A')
    imp_order = np.argsort(res['rf_importances'])
    aliases_ord = [TRANS_ALIAS[res['feature_names'][i]] for i in imp_order]
    imp_vals    = res['rf_importances'][imp_order]
    coef_vals   = res['lasso_coefs'][imp_order]
    x = np.arange(len(aliases_ord))
    bar1 = ax2.barh(x - 0.2, imp_vals, 0.38,
                    color=hex_c, alpha=0.85, label='RF importance')
    # Scale LASSO coefs to comparable range
    coef_scaled = coef_vals / (max(np.abs(coef_vals)) + 1e-8) * max(imp_vals)
    bar2 = ax2.barh(x + 0.2, coef_scaled, 0.38,
                    color='#FFC107', alpha=0.75, label='LASSO coef (scaled)')
    ax2.axvline(0, color='white', linewidth=0.6, alpha=0.5)
    ax2.set_yticks(x); ax2.set_yticklabels(aliases_ord, color='white', fontsize=9)
    ax2.set_xlabel('Importance / Coefficient', color='white', fontsize=10)
    ax2.set_title('Feature Importance (RF) & LASSO Coefficients',
                  color='white', fontsize=11, fontweight='bold')
    ax2.legend(labelcolor='white', facecolor='#1A1A1A', edgecolor='gray', fontsize=9)
    ax2.tick_params(colors='white', labelsize=9)
    for sp in ax2.spines.values(): sp.set_edgecolor('#444444')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f'{comp}_roc_curves.png'),
                dpi=180, bbox_inches='tight', facecolor='#0D0D0D')
    plt.close()
    print(f"  {comp}: done")


# ════════════════════════════════════════════════════════════════════════════
# 6. Figure 12 — Overview panel
# ════════════════════════════════════════════════════════════════════════════
print("\nGenerating Figure 12 overview ...")
fig = plt.figure(figsize=(22, 16))
fig.patch.set_facecolor('#0F0F0F')

# Panel A: AUC summary bar chart (RF + LASSO side by side per complication)
ax_a = fig.add_axes([0.05, 0.57, 0.42, 0.36])
ax_a.set_facecolor('#1A1A1A')
comps_with_res = [c for c in COMPS if comp_results.get(c)]
rf_aucs   = [comp_results[c]['rf_auc']    for c in comps_with_res]
lasso_aucs= [comp_results[c]['lasso_auc'] for c in comps_with_res]
perm_pvs  = [comp_results[c]['perm_pval'] for c in comps_with_res]
x = np.arange(len(comps_with_res)); w = 0.35
bars_rf = ax_a.bar(x - w/2, rf_aucs, w, label='Random Forest',
                   color=[COMP_COLORS[c] for c in comps_with_res], alpha=0.85)
bars_ls = ax_a.bar(x + w/2, lasso_aucs, w, label='LASSO',
                   color=[COMP_COLORS[c] for c in comps_with_res],
                   alpha=0.5, edgecolor='white', linewidth=0.8)
ax_a.axhline(0.5, color='white', linewidth=1, linestyle='--', alpha=0.5, label='Random (AUC=0.5)')
ax_a.axhline(0.7, color='#FFD700', linewidth=0.8, linestyle=':', alpha=0.4, label='Good (AUC=0.7)')
ax_a.axhline(0.8, color='#FF4444', linewidth=0.8, linestyle=':', alpha=0.4, label='Excellent (AUC=0.8)')
# Significance markers
for i, (comp, pp) in enumerate(zip(comps_with_res, perm_pvs)):
    marker = '***' if pp<0.001 else '**' if pp<0.01 else '*' if pp<0.05 else 'ns'
    ax_a.text(i, max(rf_aucs[i], lasso_aucs[i]) + 0.02, marker,
              ha='center', color='white', fontsize=9, fontweight='bold')
ax_a.set_xticks(x); ax_a.set_xticklabels(comps_with_res, color='white', fontsize=10, fontweight='bold')
ax_a.set_ylabel('Cross-validated AUC', color='white', fontsize=10)
ax_a.set_ylim(0.4, 1.05)
ax_a.set_title('A  Diagnostic AUC by Complication\n(* perm p<0.05; ** p<0.01; *** p<0.001)',
               color='white', fontsize=11, fontweight='bold')
ax_a.legend(labelcolor='white', facecolor='#1A1A1A', edgecolor='gray', fontsize=8, loc='lower right')
ax_a.tick_params(colors='white', labelsize=9)
for sp in ax_a.spines.values(): sp.set_edgecolor('#444444')

# Panel B: RF feature importance heatmap (transporters x complications)
ax_b = fig.add_axes([0.55, 0.57, 0.41, 0.36])
ax_b.set_facecolor('#1A1A1A')
aliases = [TRANS_ALIAS[t] for t in TRANSPORTERS]
imp_matrix = np.zeros((len(TRANSPORTERS), len(COMPS)))
for ci, comp in enumerate(COMPS):
    res = comp_results.get(comp, {})
    if not res: continue
    for ti, fname in enumerate(TRANSPORTERS):
        if fname in res['feature_names']:
            fi = list(res['feature_names']).index(fname)
            imp_matrix[ti, ci] = res['rf_importances'][fi]
# Normalise per complication
col_max = imp_matrix.max(axis=0); col_max[col_max==0] = 1
imp_norm = imp_matrix / col_max
im = ax_b.imshow(imp_norm, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
ax_b.set_xticks(range(len(COMPS)))
ax_b.set_xticklabels(COMPS, color='white', fontsize=10, fontweight='bold')
ax_b.set_yticks(range(len(TRANSPORTERS)))
ax_b.set_yticklabels(aliases, color='white', fontsize=9)
for ti in range(len(TRANSPORTERS)):
    for ci in range(len(COMPS)):
        val = imp_matrix[ti, ci]
        if val > 0.001:
            ax_b.text(ci, ti, f"{val:.3f}", ha='center', va='center',
                      fontsize=6.5, color='black' if imp_norm[ti,ci]>0.5 else 'white')
cb = plt.colorbar(im, ax=ax_b, fraction=0.04, pad=0.02)
cb.ax.tick_params(colors='white', labelsize=7)
cb.set_label('RF importance\n(col-normalised)', color='white', fontsize=8)
ax_b.set_title('B  RF Feature Importance Heatmap\n(column-normalised)',
               color='white', fontsize=11, fontweight='bold')
for sp in ax_b.spines.values(): sp.set_edgecolor('#444444')

# Panel C: All ROC curves on one panel
ax_c = fig.add_axes([0.05, 0.10, 0.42, 0.40])
ax_c.set_facecolor('#1A1A1A')
for comp in COMPS:
    res = comp_results.get(comp, {})
    if not res: continue
    ax_c.plot(res['fpr'], res['tpr'], color=COMP_COLORS[comp], linewidth=2.5,
              label=f"{comp} (AUC={res['oob_auc']:.3f})")
ax_c.plot([0,1],[0,1], color='#666666', linewidth=1, linestyle='--', label='Random')
ax_c.set_xlabel('False Positive Rate', color='white', fontsize=10)
ax_c.set_ylabel('True Positive Rate', color='white', fontsize=10)
ax_c.set_title('C  ROC Curves — All Complications\n(Random Forest OOB)',
               color='white', fontsize=11, fontweight='bold')
ax_c.legend(labelcolor='white', facecolor='#1A1A1A', edgecolor='gray', fontsize=9)
ax_c.tick_params(colors='white', labelsize=9)
for sp in ax_c.spines.values(): sp.set_edgecolor('#444444')

# Panel D: LASSO coefficient summary
ax_d = fig.add_axes([0.55, 0.10, 0.41, 0.40])
ax_d.set_facecolor('#1A1A1A')
lasso_matrix = np.zeros((len(TRANSPORTERS), len(COMPS)))
for ci, comp in enumerate(COMPS):
    res = comp_results.get(comp, {})
    if not res: continue
    for ti, fname in enumerate(TRANSPORTERS):
        if fname in res['feature_names']:
            fi = list(res['feature_names']).index(fname)
            lasso_matrix[ti, ci] = res['lasso_coefs'][fi]
mx = max(np.abs(lasso_matrix).max(), 0.01)
im2 = ax_d.imshow(lasso_matrix, cmap='RdBu_r', aspect='auto', vmin=-mx, vmax=mx)
ax_d.set_xticks(range(len(COMPS)))
ax_d.set_xticklabels(COMPS, color='white', fontsize=10, fontweight='bold')
ax_d.set_yticks(range(len(TRANSPORTERS)))
ax_d.set_yticklabels(aliases, color='white', fontsize=9)
for ti in range(len(TRANSPORTERS)):
    for ci in range(len(COMPS)):
        val = lasso_matrix[ti, ci]
        if abs(val) > 0.05:
            ax_d.text(ci, ti, f"{val:+.2f}", ha='center', va='center',
                      fontsize=6.5, color='white', fontweight='bold')
cb2 = plt.colorbar(im2, ax=ax_d, fraction=0.04, pad=0.02)
cb2.ax.tick_params(colors='white', labelsize=7)
cb2.set_label('LASSO coefficient', color='white', fontsize=8)
ax_d.set_title('D  LASSO Logistic Regression Coefficients\n(positive = disease-associated)',
               color='white', fontsize=11, fontweight='bold')
for sp in ax_d.spines.values(): sp.set_edgecolor('#444444')

fig.suptitle('Figure 12 — Diagnostic Biomarker Analysis: Transporter-Based Classification of Diabetic Complications',
             color='white', fontsize=13, fontweight='bold', y=0.98)
for fmt in ['png','pdf']:
    fig.savefig(os.path.join(OUTDIR,f'Figure12_Diagnostics_Overview.{fmt}'),
                dpi=200, bbox_inches='tight', facecolor='#0F0F0F')
plt.close()
print("  Figure 12: done")


# ════════════════════════════════════════════════════════════════════════════
# 7. Save pickle
# ════════════════════════════════════════════════════════════════════════════
results = {
    'comp_results': comp_results,
    'roc_df':       roc_df,
    'feat_df':      feat_df,
    'lasso_df':     lasso_df,
    'stats_text':   '\n'.join(slines),
}
with open(os.path.join(DATA,'11_diagnostic_results.pkl'),'wb') as f:
    pickle.dump(results, f)

print(f"\nAll outputs in: {OUTDIR}")
print("Results: ~/pan_complication_analysi/data/11_diagnostic_results.pkl")
print("\n*** PHASE 10 COMPLETE ***")
print("Paste contents of diagnostic_stats.txt to Claude.")
