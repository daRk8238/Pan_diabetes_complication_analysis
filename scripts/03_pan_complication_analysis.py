# ============================================================
#  PAN-COMPLICATION TRANSPORTER STUDY
#  Script 03: Pan-Complication Overlap Analysis
#  Phase 3 of 13
#
#  INPUT:  data/03_DEA_results.pkl
#          data/02_mapped_datasets.pkl
#  OUTPUT: outputs/03_PanComplication/
#          - UpSet plot
#          - Complication correlation heatmap
#          - Transporter classification table
#          - Pan-complication bar chart
# ============================================================

import pickle, os, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from itertools import combinations
warnings.filterwarnings('ignore')

BASE_DIR   = os.path.expanduser("~/pan_complication_analysi")
DATA_DIR   = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "03_PanComplication")
os.makedirs(OUTPUT_DIR, exist_ok=True)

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

COMP_ORDER = ["DCM","DN","DR","DPN","DAD"]

print("\n" + "="*60)
print("  PHASE 3: PAN-COMPLICATION OVERLAP ANALYSIS")
print("="*60)

# ── Load data ─────────────────────────────────────────────────
all_DEA = pickle.load(
    open(os.path.join(DATA_DIR,"03_DEA_results.pkl"),"rb"))
mapped  = pickle.load(
    open(os.path.join(DATA_DIR,"02_mapped_datasets.pkl"),"rb"))

# ── Build transporter status table ───────────────────────────
print("\n── Building transporter status table ───────────────")

rows = []
for key, dea in all_DEA.items():
    comp   = dea['comp'].iloc[0]
    gse_id = dea['gse_id'].iloc[0]
    trans  = dea[dea['is_transporter']].copy()

    for _, row in trans.iterrows():
        gene  = row['gene']
        alias = TRANSPORTERS.get(gene, gene)
        rows.append({
            'gene':      gene,
            'alias':     alias,
            'comp':      comp,
            'gse_id':    gse_id,
            'logFC':     row['logFC'],
            'adj_pvalue':row['adj_pvalue'],
            'sig':       row['sig'],
            'direction': row['direction']
        })

trans_df = pd.DataFrame(rows)

# Aggregate per gene per complication
agg = trans_df.groupby(['gene','alias','comp']).agg(
    mean_logFC   = ('logFC','mean'),
    median_logFC = ('logFC','median'),
    n_sig        = ('sig', 'sum'),
    n_datasets   = ('gse_id','nunique'),
    direction    = ('direction', lambda x: x.mode()[0]
                    if len(x)>0 else 'Up')
).reset_index()

agg['significant'] = agg['n_sig'] > 0
agg['status'] = agg.apply(
    lambda r: r['direction'] if r['significant'] else 'NS',
    axis=1
)

print(agg[['alias','comp','median_logFC','n_sig',
           'significant','status']].to_string(index=False))

# ── Pan-complication score ────────────────────────────────────
print("\n── Computing pan-complication scores ───────────────")

pan_score = agg.groupby(['gene','alias']).agg(
    n_complications_sig   = ('significant','sum'),
    n_complications_total = ('comp','nunique'),
    mean_logFC_overall    = ('median_logFC','mean'),
    direction_consistency = ('direction',
        lambda x: 'Consistent' if x.nunique()==1 else 'Mixed')
).reset_index().sort_values('n_complications_sig', ascending=False)

pan_score['category'] = pan_score['n_complications_sig'].apply(
    lambda n:
    "Universal (5/5)"       if n == 5 else
    "Near-universal (4/5)"  if n == 4 else
    "Multi-complication (3/5)" if n == 3 else
    "Shared (2/5)"          if n == 2 else
    "Complication-specific" if n == 1 else
    "Not significant"
)

print("\n  Pan-complication classification:")
print(pan_score[['alias','n_complications_sig','category',
                  'mean_logFC_overall',
                  'direction_consistency']].to_string(index=False))

# Save
pan_score.to_csv(
    os.path.join(OUTPUT_DIR,"pan_complication_scores.csv"),
    index=False)
agg.to_csv(
    os.path.join(OUTPUT_DIR,"transporter_status_all.csv"),
    index=False)

# ── UpSet plot ────────────────────────────────────────────────
print("\n── Generating UpSet plot ────────────────────────────")

try:
    from upsetplot import UpSet, from_memberships

    # Build membership lists for each transporter
    memberships = []
    labels      = []

    for _, row in pan_score.iterrows():
        gene  = row['gene']
        alias = row['alias']
        gene_agg = agg[(agg['gene']==gene) & (agg['significant'])]
        comps = list(gene_agg['comp'].unique())
        if comps:
            memberships.append(comps)
            labels.append(alias)

    if memberships:
        data = from_memberships(
            memberships,
            data=labels
        )

        fig = plt.figure(figsize=(14, 7))
        upset = UpSet(data,
                     subset_size='count',
                     show_counts=True,
                     sort_by='degree',
                     sort_categories_by=None)

        # Colour by complication
        for comp, col in COMP_COLS.items():
            try:
                upset.style_subsets(
                    present=comp,
                    facecolor=col,
                    label=comp
                )
            except Exception:
                pass

        upset.plot(fig)
        plt.suptitle(
            "Figure 4: Overlap of Significant Transporter "
            "Dysregulation\nAcross Five Diabetic Complications",
            fontsize=12, fontweight='bold', y=1.02
        )
        plt.savefig(
            os.path.join(OUTPUT_DIR,"Figure4_UpSet.png"),
            dpi=300, bbox_inches='tight')
        plt.savefig(
            os.path.join(OUTPUT_DIR,"Figure4_UpSet.pdf"),
            dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: Figure4_UpSet.png")
    else:
        print("  ⚠️  No significant transporter-complication pairs")

except ImportError:
    print("  upsetplot not available — generating Venn-style bar instead")

# ── Transporter classification bar chart ─────────────────────
print("\n── Generating classification bar chart ─────────────")

cat_cols = {
    "Universal (5/5)":           "#C00000",
    "Near-universal (4/5)":      "#E06666",
    "Multi-complication (3/5)":  "#F4B942",
    "Shared (2/5)":              "#93C47D",
    "Complication-specific":     "#76A5AF",
    "Not significant":           "#CCCCCC"
}

fig, ax = plt.subplots(figsize=(12, 6))

plot_df = pan_score.sort_values(
    'n_complications_sig', ascending=False)

bars = ax.bar(
    range(len(plot_df)),
    plot_df['n_complications_sig'],
    color=[cat_cols.get(c,"#CCCCCC")
           for c in plot_df['category']],
    width=0.7,
    edgecolor='white',
    linewidth=1.2,
    zorder=3
)

# Threshold line
ax.axhline(3, color='#444444', linestyle='--',
           linewidth=1.2, alpha=0.7,
           label='Pan-complication threshold (≥3)')

# Labels
ax.set_xticks(range(len(plot_df)))
ax.set_xticklabels(plot_df['alias'],
                   fontsize=11, fontweight='bold',
                   rotation=30, ha='right')
ax.set_ylabel("Number of Complications\n"
              "with Significant Dysregulation",
              fontsize=11)
ax.set_ylim(0, 5.5)
ax.set_yticks([0,1,2,3,4,5])
ax.set_title(
    "Transporter Pan-Complication Coverage\n"
    "Number of diabetic complications with significant "
    "dysregulation (FDR < 0.05, |log₂FC| ≥ 1.0)",
    fontsize=11, fontweight='bold'
)

# Value labels on bars
for i, (bar, row) in enumerate(
        zip(bars, plot_df.itertuples())):
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x() + bar.get_width()/2,
                h + 0.08, str(int(h)),
                ha='center', va='bottom',
                fontsize=10, fontweight='bold')

# Legend
legend_elements = [
    mpatches.Patch(color=v, label=k)
    for k, v in cat_cols.items()
    if k in plot_df['category'].values
]
legend_elements.append(
    plt.Line2D([0],[0], color='#444444',
               linestyle='--', linewidth=1.2,
               label='Pan-complication threshold (≥3)')
)
ax.legend(handles=legend_elements,
          fontsize=9, loc='upper right',
          framealpha=0.9)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', alpha=0.3, zorder=0)

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR,
                 "Figure_Transporter_Classification.png"),
    dpi=300, bbox_inches='tight')
plt.savefig(
    os.path.join(OUTPUT_DIR,
                 "Figure_Transporter_Classification.pdf"),
    dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: Figure_Transporter_Classification.png")

# ── Complication correlation heatmap ──────────────────────────
print("\n── Generating complication correlation heatmap ──────")

# Build logFC matrix: transporters × complications
matrix = agg.pivot_table(
    index='alias', columns='comp',
    values='median_logFC', aggfunc='mean'
)
matrix = matrix.reindex(
    columns=[c for c in COMP_ORDER if c in matrix.columns])

# Pearson correlation between complications
corr = matrix.corr(method='pearson')

fig, ax = plt.subplots(figsize=(7, 6))

mask = np.zeros_like(corr, dtype=bool)

im = ax.imshow(corr.values,
               cmap='RdBu_r',
               vmin=-1, vmax=1,
               aspect='auto')

# Annotations
for i in range(len(corr)):
    for j in range(len(corr.columns)):
        val = corr.values[i,j]
        txt_color = 'white' if abs(val) > 0.6 else 'black'
        ax.text(j, i, f"{val:.2f}",
               ha='center', va='center',
               fontsize=11, fontweight='bold',
               color=txt_color)

ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.index)))
ax.set_xticklabels(corr.columns,
                   fontsize=12, fontweight='bold')
ax.set_yticklabels(corr.index,
                   fontsize=12, fontweight='bold')

# Colour the tick labels
for tick, comp in zip(ax.get_xticklabels(), corr.columns):
    tick.set_color(COMP_COLS.get(comp, '#000000'))
for tick, comp in zip(ax.get_yticklabels(), corr.index):
    tick.set_color(COMP_COLS.get(comp, '#000000'))

plt.colorbar(im, ax=ax, shrink=0.8,
             label="Pearson r")
ax.set_title(
    "Complication-to-Complication Correlation\n"
    "Based on Transporter log₂FC Profiles",
    fontsize=11, fontweight='bold'
)

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR,
                 "Figure_Complication_Correlation.png"),
    dpi=300, bbox_inches='tight')
plt.savefig(
    os.path.join(OUTPUT_DIR,
                 "Figure_Complication_Correlation.pdf"),
    dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: Figure_Complication_Correlation.png")

# ── Detailed heatmap: all transporters × all complications ────
print("\n── Generating detailed expression heatmap ───────────")

fig, ax = plt.subplots(figsize=(10, 9))

# Significance matrix
sig_matrix = agg.pivot_table(
    index='alias', columns='comp',
    values='significant', aggfunc='max'
).reindex(columns=[c for c in COMP_ORDER
                   if c in matrix.columns])
sig_matrix = sig_matrix.reindex(index=matrix.index)

vmax = np.nanmax(np.abs(matrix.values))
vmax = max(vmax, 1.5)

im = ax.imshow(matrix.values,
               cmap='RdBu_r',
               vmin=-vmax, vmax=vmax,
               aspect='auto')

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        val = matrix.values[i,j]
        if np.isnan(val):
            ax.text(j, i, 'N/D',
                   ha='center', va='center',
                   fontsize=8, color='grey')
        else:
            is_sig = (sig_matrix.values[i,j]
                      if not np.isnan(
                          sig_matrix.values[i,j] or 0)
                      else False)
            star = ' *' if is_sig else '  '
            txt_color = ('white'
                         if abs(val) > vmax*0.55
                         else 'black')
            ax.text(j, i,
                   f"{val:.2f}{star}",
                   ha='center', va='center',
                   fontsize=9, fontweight='bold',
                   color=txt_color)

ax.set_xticks(range(len(matrix.columns)))
ax.set_xticklabels(matrix.columns,
                   fontsize=12, fontweight='bold')
ax.set_yticks(range(len(matrix.index)))
ax.set_yticklabels(matrix.index,
                   fontsize=10, fontweight='bold')

for tick, comp in zip(ax.get_xticklabels(),
                      matrix.columns):
    tick.set_color(COMP_COLS.get(comp,'#000000'))

cbar = plt.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
cbar.set_label('Median log₂FC\n(Disease vs Control)',
               fontsize=9)

ax.set_title(
    "Pan-Complication Transporter Expression Atlas\n"
    "Median log₂FC  |  * FDR < 0.05  |  N/D = not detected",
    fontsize=11, fontweight='bold', pad=15
)

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR,
                 "Figure_Expression_Atlas.png"),
    dpi=300, bbox_inches='tight')
plt.savefig(
    os.path.join(OUTPUT_DIR,
                 "Figure_Expression_Atlas.pdf"),
    dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: Figure_Expression_Atlas.png")

# ── Save results pickle ───────────────────────────────────────
results = {
    'trans_df':   trans_df,
    'agg':        agg,
    'pan_score':  pan_score,
    'matrix':     matrix,
    'corr':       corr,
    'sig_matrix': sig_matrix
}
pickle.dump(results,
    open(os.path.join(DATA_DIR,"04_phase3_results.pkl"),"wb"))

# ── Final summary ─────────────────────────────────────────────
print("\n" + "="*60)
print("✅  Phase 3 complete!")
print()
print("  TRANSPORTER CLASSIFICATION:")
print("  " + "-"*50)
for _, row in pan_score.iterrows():
    bar = "█" * int(row['n_complications_sig'])
    bar += "░" * (5 - int(row['n_complications_sig']))
    print(f"  {row['alias']:8s}: {bar} "
          f"{int(row['n_complications_sig'])}/5  "
          f"— {row['category']}")

print()
print("  COMPLICATION CORRELATION MATRIX:")
print(corr.round(2).to_string())

print()
print("  Outputs saved to: outputs/03_PanComplication/")
print("  - Figure4_UpSet.png")
print("  - Figure_Transporter_Classification.png")
print("  - Figure_Complication_Correlation.png")
print("  - Figure_Expression_Atlas.png")
print("  - pan_complication_scores.csv")
print()
print("  Next: python scripts/04_enrichment_analysis.py")
print("="*60)
