"""
Phase 8 Figure Fix — regenerate Figure 10 overview with corrected GridSpec
Run: python scripts/08_tf_figure_fix.py
"""

import os, pickle, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
warnings.filterwarnings('ignore')

BASE   = os.path.expanduser('~/pan_complication_analysi')
DATA   = os.path.join(BASE, 'data')
OUTDIR = os.path.join(BASE, 'outputs', '08_TF')

results   = pickle.load(open(os.path.join(DATA,'09_tf_results.pkl'),'rb'))
scores_df = results['scores_df']
TF_REGULON= results['TF_REGULON']
tf_trans_df = results['tf_trans_df']
trans_tfs = set(tf_trans_df['TF'].tolist())

COMPS       = ['DCM','DN','DR','DPN','DAD']
COMP_COLORS = {'DCM':'#1F4E79','DN':'#375623','DR':'#7030A0','DPN':'#C55A11','DAD':'#C00000'}

# ── Figure 10: 2-column layout ──────────────────────────────────────────────
# Left col (full height): TF activity heatmap
# Right col (5 rows): per-complication bar plots
fig = plt.figure(figsize=(22, 18))
fig.patch.set_facecolor('#0F0F0F')

# Manual layout: left heatmap takes 40%, right 5 subplots take 60%
ax_hm = fig.add_axes([0.05, 0.07, 0.33, 0.84])   # left: heatmap
ax_hm.set_facecolor('#1A1A1A')

# 5 right panels, stacked vertically
right_axes = []
for i in range(5):
    ypos  = 0.07 + (4 - i) * (0.84 / 5) + 0.01
    ysize = 0.84 / 5 - 0.02
    ax = fig.add_axes([0.44, ypos, 0.53, ysize])
    ax.set_facecolor('#1A1A1A')
    right_axes.append(ax)

# ── Heatmap ──
sig_tfs = scores_df[
    (scores_df['pvalue'] < 0.05) &
    (scores_df['n_targets_found'] >= 3)
]['TF'].unique()
heat_df = scores_df[scores_df['TF'].isin(sig_tfs)].pivot(
    index='TF', columns='complication', values='activity_score').fillna(0)
heat_df = heat_df.reindex(columns=COMPS)
heat_df = heat_df.loc[heat_df.std(axis=1).sort_values(ascending=False).index]
piv_p = scores_df[scores_df['TF'].isin(sig_tfs)].pivot(
    index='TF', columns='complication', values='pvalue').fillna(1)
piv_p = piv_p.reindex(index=heat_df.index, columns=COMPS).fillna(1)

if not heat_df.empty:
    max_abs = max(heat_df.abs().max().max(), 0.01)
    im = ax_hm.imshow(heat_df.values, cmap='RdBu_r', aspect='auto',
                      vmin=-max_abs, vmax=max_abs)
    ax_hm.set_xticks(range(len(COMPS)))
    ax_hm.set_xticklabels(COMPS, color='white', fontsize=9, fontweight='bold')
    ax_hm.set_yticks(range(len(heat_df)))
    ax_hm.set_yticklabels(heat_df.index, color='white', fontsize=8)
    for yi, tf in enumerate(heat_df.index):
        if tf in trans_tfs:
            ax_hm.text(-0.6, yi, '*', color='#FFD700', fontsize=11,
                       ha='right', va='center', fontweight='bold')
    for yi in range(len(heat_df)):
        for xi in range(len(COMPS)):
            if piv_p.iloc[yi, xi] < 0.05:
                ax_hm.text(xi, yi, '·', ha='center', va='center',
                           color='white', fontsize=14)
    cb = plt.colorbar(im, ax=ax_hm, fraction=0.04, pad=0.02)
    cb.ax.tick_params(colors='white', labelsize=7)
    cb.set_label('Activity score', color='white', fontsize=8)
ax_hm.set_title('TF Activity Heatmap\n(* = transporter regulator; · = p<0.05)',
                color='white', fontsize=11, fontweight='bold', pad=10)
for sp in ax_hm.spines.values(): sp.set_edgecolor('#444444')

# ── Per-complication bars ──
for ci, (comp, ax) in enumerate(zip(COMPS, right_axes)):
    sub = scores_df[(scores_df['complication']==comp) &
                    (scores_df['n_targets_found']>=3)].copy()
    top5_up = sub[sub['activity_score']>0].nlargest(5,'activity_score')
    top5_dn = sub[sub['activity_score']<0].nsmallest(5,'activity_score')
    display = pd.concat([top5_dn, top5_up]).sort_values('activity_score')
    if display.empty:
        ax.text(0.5,0.5,'No significant TFs',ha='center',va='center',
                color='gray',transform=ax.transAxes,fontsize=8)
        ax.set_ylabel(comp, color=COMP_COLORS[comp], fontsize=9, fontweight='bold',
                      rotation=0, labelpad=40, va='center')
        ax.axis('off'); continue
    colors  = ['#4A90D9' if s<0 else COMP_COLORS[comp] for s in display['activity_score']]
    ec_list = ['#FFD700' if t in trans_tfs else 'none' for t in display['TF']]
    ax.barh(range(len(display)), display['activity_score'], color=colors,
            alpha=0.85, edgecolor=ec_list, linewidth=1.5)
    ax.set_yticks(range(len(display)))
    ax.set_yticklabels(display['TF'].tolist(), color='white', fontsize=8)
    ax.axvline(0, color='white', linewidth=0.6, alpha=0.4)
    ax.set_ylabel(comp, color=COMP_COLORS[comp], fontsize=10, fontweight='bold',
                  rotation=0, labelpad=44, va='center')
    ax.tick_params(colors='white', labelsize=7)
    for sp in ax.spines.values(): sp.set_edgecolor('#444444')
    if ci == 4:
        ax.set_xlabel('Activity score (VIPER)', color='white', fontsize=8)

fig.suptitle('Figure 10 — Transcription Factor Activity Analysis Across Five Diabetic Complications',
             color='white', fontsize=13, fontweight='bold', y=0.98)

for fmt in ['png','pdf']:
    fig.savefig(os.path.join(OUTDIR, f'Figure10_TF_Overview.{fmt}'),
                dpi=200, bbox_inches='tight', facecolor='#0F0F0F')
plt.close()
print("Figure 10 saved (PNG + PDF)")
print("Done.")
