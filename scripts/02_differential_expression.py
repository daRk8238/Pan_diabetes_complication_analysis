# ============================================================
#  PAN-COMPLICATION TRANSPORTER STUDY
#  Script 02: Differential Expression Analysis
#  Phase 2 of 13
#
#  INPUT:  data/02_mapped_datasets.pkl
#  OUTPUT: outputs/02_DEA/
#          - Per-dataset volcano plots
#          - Transporter logFC heatmap
#          - DEG lists per complication
#          - DEA_results_all.xlsx
# ============================================================

import pickle, os, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler
import itertools
warnings.filterwarnings('ignore')

BASE_DIR   = os.path.expanduser("~/pan_complication_analysi")
DATA_DIR   = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "02_DEA")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Constants ─────────────────────────────────────────────────
TRANSPORTERS = {
    "SLC2A4":"GLUT4",  "SLC5A2":"SGLT2",
    "CD36":"CD36",     "AGER":"RAGE",
    "SLC16A3":"MCT4",  "TLR4":"TLR4",
    "ATP2A2":"SERCA2", "SLC8A1":"NCX1",
    "SLC2A1":"GLUT1",  "SLC27A1":"FATP1"
}

COMP_COLS = {
    "DCM":"#1F4E79", "DN":"#375623",
    "DR":"#7030A0",  "DPN":"#C55A11",
    "DAD":"#C00000"
}

FC_THRESH = 1.0   # |log2FC| threshold
P_THRESH  = 0.05  # adjusted p-value threshold

# ── Load data ─────────────────────────────────────────────────
print("\n" + "="*60)
print("  PHASE 2: DIFFERENTIAL EXPRESSION ANALYSIS")
print("  11 datasets | 5 complications | 10 transporters")
print("="*60)

mapped = pickle.load(
    open(os.path.join(DATA_DIR,"02_mapped_datasets.pkl"),"rb"))

# ── DEA function ──────────────────────────────────────────────
def run_DEA(expr_df, groups, gse_id, comp):
    """
    Welch t-test with BH correction.
    Returns full results dataframe.
    """
    disease_idx = [i for i,g in enumerate(groups) if g=="Disease"]
    control_idx = [i for i,g in enumerate(groups) if g=="Control"]

    if len(disease_idx) < 2 or len(control_idx) < 2:
        print(f"    ⚠️  Insufficient samples for DEA")
        return None

    disease_expr = expr_df.iloc[:, disease_idx]
    control_expr = expr_df.iloc[:, control_idx]

    results = []
    for gene in expr_df.index:
        try:
            d_vals = disease_expr.loc[gene].values.astype(float)
            c_vals = control_expr.loc[gene].values.astype(float)

            # Remove NaN
            d_vals = d_vals[~np.isnan(d_vals)]
            c_vals = c_vals[~np.isnan(c_vals)]

            if len(d_vals) < 2 or len(c_vals) < 2:
                continue

            # log2FC
            logFC = np.mean(d_vals) - np.mean(c_vals)

            # Welch t-test
            t_stat, p_val = ttest_ind(d_vals, c_vals,
                                       equal_var=False)

            results.append({
                'gene':   gene,
                'logFC':  logFC,
                'pvalue': p_val,
                'mean_disease': np.mean(d_vals),
                'mean_control': np.mean(c_vals),
                'gse_id': gse_id,
                'comp':   comp
            })
        except Exception:
            continue

    if not results:
        return None

    df = pd.DataFrame(results)

    # BH correction
    _, adj_p, _, _ = multipletests(
        df['pvalue'].fillna(1),
        method='fdr_bh'
    )
    df['adj_pvalue'] = adj_p
    df['sig'] = (
        (df['adj_pvalue'] < P_THRESH) &
        (df['logFC'].abs()  > FC_THRESH)
    )
    df['direction'] = df['logFC'].apply(
        lambda x: 'Up' if x > 0 else 'Down')
    df['is_transporter'] = df['gene'].isin(TRANSPORTERS.keys())

    n_up   = df[df['sig'] & (df['direction']=='Up')].shape[0]
    n_down = df[df['sig'] & (df['direction']=='Down')].shape[0]
    print(f"    DEGs: {n_up} up, {n_down} down "
          f"(|FC|≥{FC_THRESH}, FDR<{P_THRESH})")

    return df.sort_values('pvalue')

# ── Volcano plot ──────────────────────────────────────────────
def make_volcano(dea_df, gse_id, comp, save_dir):
    fig, ax = plt.subplots(figsize=(8, 7))

    col_map = {
        'Up':         '#FFAAAA',
        'Down':       '#AABBD6',
        'NS':         '#CCCCCC',
        'Trans_Up':   '#C00000',
        'Trans_Down': '#1F4E79',
        'Trans_NS':   '#FF9900'
    }

    # Assign colour category
    def get_cat(row):
        if row['is_transporter']:
            if row['sig'] and row['logFC'] > 0:
                return 'Trans_Up'
            elif row['sig'] and row['logFC'] < 0:
                return 'Trans_Down'
            else:
                return 'Trans_NS'
        elif row['sig'] and row['direction'] == 'Up':
            return 'Up'
        elif row['sig'] and row['direction'] == 'Down':
            return 'Down'
        else:
            return 'NS'

    dea_df = dea_df.copy()
    dea_df['category'] = dea_df.apply(get_cat, axis=1)
    dea_df['neg_log10_p'] = -np.log10(
        dea_df['adj_pvalue'].clip(lower=1e-300))

    # Plot non-transporters first
    for cat in ['NS','Up','Down']:
        sub = dea_df[dea_df['category']==cat]
        ax.scatter(sub['logFC'], sub['neg_log10_p'],
                  c=col_map[cat], s=4, alpha=0.4,
                  rasterized=True, zorder=1)

    # Plot transporters on top
    for cat in ['Trans_NS','Trans_Up','Trans_Down']:
        sub = dea_df[dea_df['category']==cat]
        ax.scatter(sub['logFC'], sub['neg_log10_p'],
                  c=col_map[cat], s=60, alpha=0.9,
                  zorder=3, edgecolors='black', linewidths=0.5)
        # Label transporters
        for _, row in sub.iterrows():
            alias = TRANSPORTERS.get(row['gene'], row['gene'])
            ax.annotate(alias,
                       (row['logFC'], row['neg_log10_p']),
                       xytext=(5, 3),
                       textcoords='offset points',
                       fontsize=7, fontweight='bold',
                       color=col_map[cat],
                       zorder=4)

    # Threshold lines
    ax.axhline(-np.log10(P_THRESH), color='grey',
               linestyle='--', linewidth=0.8, alpha=0.7)
    ax.axvline( FC_THRESH, color='grey',
               linestyle='--', linewidth=0.8, alpha=0.7)
    ax.axvline(-FC_THRESH, color='grey',
               linestyle='--', linewidth=0.8, alpha=0.7)

    # Labels
    n_up   = dea_df[dea_df['category']=='Up'].shape[0]
    n_down = dea_df[dea_df['category']=='Down'].shape[0]

    ax.set_xlabel("log₂ Fold Change (Disease vs Control)",
                  fontsize=11)
    ax.set_ylabel("-log₁₀(Adjusted p-value)", fontsize=11)
    ax.set_title(f"{gse_id}  |  {comp}\n"
                 f"↑{n_up} up   ↓{n_down} down",
                 fontsize=11, fontweight='bold')

    # Legend
    legend_elements = [
        mpatches.Patch(color='#FFAAAA', label=f'Up ({n_up})'),
        mpatches.Patch(color='#AABBD6', label=f'Down ({n_down})'),
        mpatches.Patch(color='#C00000', label='Transporter ↑'),
        mpatches.Patch(color='#1F4E79', label='Transporter ↓'),
        mpatches.Patch(color='#FF9900', label='Transporter NS'),
    ]
    ax.legend(handles=legend_elements, fontsize=8,
              loc='upper left', framealpha=0.8)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    path = os.path.join(save_dir, f"{gse_id}_volcano.pdf")
    plt.savefig(path.replace('.pdf','.png'), dpi=300, bbox_inches='tight')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    Volcano saved: {gse_id}_volcano.pdf")

# ── Run DEA for all datasets ──────────────────────────────────
all_DEA     = {}
all_trans   = []
summary_rows= []

for key, d in mapped.items():
    gse_id = d['gse_id']
    comp   = d['comp']
    print(f"\n── {gse_id} ({comp}) ──────────────────────────")

    dea = run_DEA(d['expr'], d['groups'], gse_id, comp)
    if dea is None:
        continue

    all_DEA[key] = dea
    make_volcano(dea, gse_id, comp, OUTPUT_DIR)

    # Extract transporter rows
    trans_rows = dea[dea['is_transporter']].copy()
    trans_rows['alias'] = trans_rows['gene'].map(TRANSPORTERS)
    all_trans.append(trans_rows)

    n_sig = dea['sig'].sum()
    summary_rows.append({
        'GSE':        gse_id,
        'Comp':       comp,
        'N_Disease':  d['n_disease'],
        'N_Control':  d['n_control'],
        'N_DEGs':     n_sig,
        'N_Up':       dea[dea['sig'] & (dea['direction']=='Up')].shape[0],
        'N_Down':     dea[dea['sig'] & (dea['direction']=='Down')].shape[0],
        'Trans_found':len(d['transporter_expr'])
    })

# ── Save all DEA results ──────────────────────────────────────
pickle.dump(all_DEA,
    open(os.path.join(DATA_DIR,"03_DEA_results.pkl"),"wb"))

# ── Build transporter expression matrix ───────────────────────
print("\n── Building pan-complication transporter matrix ────")

trans_df = pd.concat(all_trans, ignore_index=True)

# Median logFC per gene per complication
matrix = trans_df.groupby(['gene','comp'])['logFC'].median().unstack()
matrix.index = [f"{TRANSPORTERS.get(g,g)} ({g})"
                for g in matrix.index]

# Significance flags
sig_matrix = trans_df.groupby(['gene','comp']).apply(
    lambda x: (x['adj_pvalue'] < P_THRESH).any()
).unstack()

print(f"  Transporter matrix: {matrix.shape}")
print(f"\n  Pan-complication logFC matrix:")
print(matrix.round(2).to_string())

# ── Heatmap ───────────────────────────────────────────────────
print("\n── Generating Figure 2: Pan-complication heatmap ──")

comp_order = ['DCM','DN','DR','DPN','DAD']
mat_ordered = matrix.reindex(
    columns=[c for c in comp_order if c in matrix.columns])

fig, ax = plt.subplots(figsize=(10, 8))

# Colour map
vmax = max(abs(mat_ordered.values[~np.isnan(mat_ordered.values)]))
vmax = max(vmax, 1.0)

im = ax.imshow(mat_ordered.values,
               cmap='RdBu_r',
               vmin=-vmax, vmax=vmax,
               aspect='auto')

# Annotations
for i in range(mat_ordered.shape[0]):
    for j in range(mat_ordered.shape[1]):
        val = mat_ordered.values[i, j]
        if np.isnan(val):
            ax.text(j, i, 'N/A', ha='center', va='center',
                   fontsize=8, color='grey')
        else:
            # Significance star
            gene_key = list(TRANSPORTERS.keys())[
                list(TRANSPORTERS.values()).index(
                    mat_ordered.index[i].split(' ')[0]
                )
            ] if mat_ordered.index[i].split(' ')[0] in TRANSPORTERS.values() else None
            comp_key  = mat_ordered.columns[j]
            star = ''
            if (sig_matrix is not None and
                    gene_key in sig_matrix.index and
                    comp_key in sig_matrix.columns):
                if sig_matrix.loc[gene_key, comp_key]:
                    star = '*'
            txt_color = 'white' if abs(val) > vmax*0.6 else 'black'
            ax.text(j, i, f"{val:.2f}{star}",
                   ha='center', va='center',
                   fontsize=8.5, fontweight='bold',
                   color=txt_color)

# Axes
ax.set_xticks(range(len(mat_ordered.columns)))
ax.set_xticklabels(mat_ordered.columns,
                   fontsize=12, fontweight='bold')
ax.set_yticks(range(len(mat_ordered.index)))
ax.set_yticklabels(mat_ordered.index, fontsize=9)

# Complication colour bar on top
for j, comp in enumerate(mat_ordered.columns):
    ax.add_patch(plt.Rectangle(
        (j-0.5, -0.85), 1, 0.4,
        color=COMP_COLS.get(comp,'grey'),
        transform=ax.transData, clip_on=False
    ))

# Colourbar
cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
cbar.set_label('Median log₂FC\n(Disease vs Control)',
               fontsize=9)

ax.set_title(
    "Figure 2: Pan-Complication Expression of 10 Metabolic "
    "Transporters\nMedian log₂FC across datasets  |  * FDR < 0.05",
    fontsize=11, fontweight='bold', pad=20
)

plt.tight_layout()
heatmap_path = os.path.join(OUTPUT_DIR,
                             "Figure2_PanComplication_Heatmap.pdf")
plt.savefig(heatmap_path.replace('.pdf','.png'), dpi=300, bbox_inches='tight')
plt.savefig(heatmap_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  Saved: Figure2_PanComplication_Heatmap.pdf")

# ── Export to Excel ───────────────────────────────────────────
print("\n── Exporting results to Excel ──────────────────────")

try:
    with pd.ExcelWriter(
            os.path.join(OUTPUT_DIR,"DEA_results_all.xlsx"),
            engine='openpyxl') as writer:

        # Summary sheet
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_excel(writer, sheet_name='Summary',
                           index=False)

        # Transporter matrix
        matrix.to_excel(writer, sheet_name='Transporter_logFC')

        # Per-complication sheets
        for comp in ['DCM','DN','DR','DPN','DAD']:
            comp_dea = [dea for key,dea in all_DEA.items()
                       if dea['comp'].iloc[0]==comp]
            if comp_dea:
                merged = pd.concat(comp_dea)
                # Transporter rows only
                trans_only = merged[merged['is_transporter']]
                trans_only.to_excel(
                    writer,
                    sheet_name=f'{comp}_transporters',
                    index=False)
                # Top 200 DEGs
                top_degs = merged[merged['sig']].head(200)
                top_degs.to_excel(
                    writer,
                    sheet_name=f'{comp}_top200DEGs',
                    index=False)

    print("  Saved: DEA_results_all.xlsx")
except Exception as e:
    print(f"  Excel export failed: {e}")
    print("  Saving as CSV instead...")
    trans_df.to_csv(
        os.path.join(OUTPUT_DIR,"transporter_DEA_all.csv"),
        index=False)

# ── Final summary ─────────────────────────────────────────────
print("\n" + "="*60)
print("✅  Phase 2 complete!")
print()
print(pd.DataFrame(summary_rows).to_string(index=False))
print()
print("  Key outputs:")
print("  - outputs/02_DEA/Figure2_PanComplication_Heatmap.pdf")
print("  - outputs/02_DEA/*_volcano.pdf (11 plots)")
print("  - outputs/02_DEA/DEA_results_all.xlsx")
print("  - data/03_DEA_results.pkl")
print()
print("  Next: python scripts/03_pan_complication_analysis.py")
print("="*60)
