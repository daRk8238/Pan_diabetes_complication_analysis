"""
Phase 9 — Immune Cell Infiltration Analysis (ssGSEA) — FIXED
=============================================================
Uses known data structure:
  mapped[key] = {'expr': DataFrame(genes x samples),
                  'groups': dict/list {sample -> disease/control},
                  'transporter_expr': DataFrame(transporters x samples), ...}
"""

import os, pickle, warnings
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

BASE   = os.path.expanduser('~/pan_complication_analysi')
DATA   = os.path.join(BASE, 'data')
OUTDIR = os.path.join(BASE, 'outputs', '09_Immune')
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

# ── Immune signatures (LM22/PanglaoDB/TIMER2.0) ─────────────────────────────
IMMUNE_SIGS = {
    'CD8_T_cells':       ['CD8A','CD8B','GZMB','PRF1','IFNG','GZMA','GZMK',
                          'NKG7','CXCR3','TBX21','EOMES','LAG3','PDCD1','HAVCR2'],
    'CD4_T_helper':      ['CD4','CD40LG','IL4','IL13','GATA3','IL17A','RORC',
                          'FOXP3','IL10','TGFB1','CCR4','CCR6'],
    'Tregs':             ['FOXP3','IL2RA','CTLA4','IKZF2','TIGIT','TNFRSF18',
                          'ENTPD1','IL10','TGFB1','CCR8','BATF'],
    'NK_cells':          ['NCAM1','KLRD1','NKG7','GNLY','PRF1','GZMB',
                          'FCGR3A','KIR2DL1','KIR2DL3','NCR1','KLRC1','TYROBP'],
    'Monocytes':         ['CD14','FCGR3A','CSF1R','CD68','CCR2','CX3CR1',
                          'S100A8','S100A9','LYZ','SELL','CD33','FCN1','VCAN'],
    'Macrophages_M1':    ['CD68','TLR4','IL1B','TNF','IL6','PTGS2','CXCL10',
                          'CXCL9','NOS2','IRF5','STAT1','CD80','CD86',
                          'IL12B','CCL5','FCGR1A'],
    'Macrophages_M2':    ['CD163','MRC1','ARG1','IL10','TGFB1','CCL18',
                          'VEGFA','MMP9','PPARG','FOLR2','LYVE1','STAB1',
                          'MAF','MAFB','FCGR2B','SELENOP'],
    'Dendritic_cells':   ['ITGAX','HLA-DRA','HLA-DRB1','CD1C','CLEC9A',
                          'FLT3','CCR7','CD83','LAMP3','IDO1','THBD'],
    'Neutrophils':       ['FCGR3B','CSF3R','CXCR2','MMP8','MMP9','MPO',
                          'ELANE','PRTN3','AZU1','LCN2','CEACAM8',
                          'S100A8','S100A9','CXCL8'],
    'Mast_cells':        ['TPSAB1','TPSB2','KIT','CPA3','HPGDS','MS4A2',
                          'FCER1A','HDC','GATA2'],
    'B_cells':           ['CD19','MS4A1','CD79A','CD79B','PAX5','BCL11A',
                          'BANK1','BLK','CD22','IGHM','IGLC2'],
    'Plasma_cells':      ['IGHG1','IGHG3','JCHAIN','MZB1','XBP1','IRF4',
                          'SDC1','CD38','DERL3','TXNDC5'],
    'Endothelial_cells': ['PECAM1','CDH5','VWF','CLDN5','KDR','NOS3',
                          'ICAM1','VCAM1','SELE','ANGPT2','ENG'],
    'Fibroblasts':       ['COL1A1','COL1A2','COL3A1','FAP','PDGFRA','DCN',
                          'LUM','POSTN','ACTA2','THY1','FBN1'],
    'Smooth_muscle':     ['ACTA2','MYH11','TAGLN','CNN1','CALD1','MYLK',
                          'ACTG2','TPM2','MYL9'],
}


# ════════════════════════════════════════════════════════════════════════════
# ssGSEA (Barbie et al. 2009)
# ════════════════════════════════════════════════════════════════════════════
def ssgsea_score(expr_series, gene_set, alpha=0.25):
    genes_in = [g for g in gene_set if g in expr_series.index]
    if len(genes_in) < 3:
        return np.nan
    ranked = expr_series.rank(method='average', ascending=True)
    n      = len(ranked)
    sort_v = ranked.sort_values(ascending=False)
    in_set = sort_v.index.isin(genes_in)
    s_rank = sort_v.values
    if in_set.sum() == 0 or (~in_set).sum() == 0:
        return np.nan
    up = np.cumsum(in_set  * (s_rank ** alpha))
    dn = np.cumsum(~in_set * np.ones(n))
    nu = up / (up[-1] + 1e-8)
    nd = dn / (dn[-1] + 1e-8)
    run = nu - nd
    return float(run[np.argmax(np.abs(run))])


# ════════════════════════════════════════════════════════════════════════════
# 1. Load data
# ════════════════════════════════════════════════════════════════════════════
print("Loading mapped datasets ...")
mapped = pickle.load(open(os.path.join(DATA,'02_mapped_datasets.pkl'),'rb'))
print(f"  Datasets: {list(mapped.keys())}")
k0 = list(mapped.keys())[0]
print(f"  Sub-keys: {list(mapped[k0].keys())}")

def normalise_group(val):
    v = str(val).strip().lower()
    return 'disease' if v in ('disease','1','true','case','diabetic','dm',
                               'db','stz','t2d','hfd') else 'control'

def get_groups(entry, n_cols):
    """Extract group labels as list aligned with expression columns."""
    raw = entry.get('groups', entry.get('group', None))
    if raw is None:
        # Try n_disease / n_control counts
        nd = entry.get('n_disease', 0)
        nc = entry.get('n_control', 0)
        return ['disease']*nd + ['control']*nc
    if isinstance(raw, dict):
        return [normalise_group(v) for v in raw.values()]
    if isinstance(raw, (list, np.ndarray)):
        return [normalise_group(v) for v in raw]
    if isinstance(raw, pd.Series):
        return [normalise_group(v) for v in raw]
    return ['unknown'] * n_cols


# ════════════════════════════════════════════════════════════════════════════
# 2. Per-complication ssGSEA
# ════════════════════════════════════════════════════════════════════════════
all_stat   = []   # collected Mann-Whitney results
all_corr   = []   # Spearman transporter-immune correlations

for comp in COMPS:
    print(f"\n── {comp} ──")
    comp_keys = [k for k in mapped if comp in str(k).upper()]
    if not comp_keys:
        print("  No datasets"); continue

    for key in comp_keys:
        entry = mapped[key]
        expr  = entry.get('expr')
        if not isinstance(expr, pd.DataFrame) or expr.empty:
            print(f"  {key}: no expr"); continue

        # Fix duplicate columns by appending suffix
        if expr.columns.duplicated().any():
            new_cols, seen = [], {}
            for c in expr.columns:
                new_cols.append(c if c not in seen else f"{c}_{seen.setdefault(c,0)+1}")
                seen[c] = seen.get(c,0) + 1
            expr = expr.copy(); expr.columns = new_cols

        groups_list = get_groups(entry, expr.shape[1])
        # Truncate / pad to match columns
        groups_list = groups_list[:expr.shape[1]]
        while len(groups_list) < expr.shape[1]:
            groups_list.append('unknown')

        group_series = pd.Series(groups_list, index=expr.columns)
        n_d = (group_series=='disease').sum()
        n_c = (group_series=='control').sum()
        print(f"  {key}: {expr.shape}  disease={n_d}  control={n_c}")

        if n_d < 2 or n_c < 2:
            print("  Insufficient samples — skipping"); continue

        # Z-score normalise per sample
        expr_norm = expr.apply(lambda col:(col-col.mean())/(col.std()+1e-8), axis=0).fillna(0)

        # ssGSEA per sample
        sig_scores = {sig: {} for sig in IMMUNE_SIGS}
        for samp in expr_norm.columns:
            s = expr_norm[samp]
            for sig, markers in IMMUNE_SIGS.items():
                sig_scores[sig][samp] = ssgsea_score(s, markers)

        # Mann-Whitney for each signature
        for sig, sample_dict in sig_scores.items():
            scores = pd.Series(sample_dict)
            d_vals = pd.to_numeric(scores[group_series=='disease'],  errors='coerce').dropna().values
            c_vals = pd.to_numeric(scores[group_series=='control'], errors='coerce').dropna().values
            if len(d_vals) < 2 or len(c_vals) < 2: continue
            try:
                _, pval = stats.mannwhitneyu(d_vals, c_vals, alternative='two-sided')
            except:
                pval = 1.0
            delta = float(np.median(d_vals) - np.median(c_vals))
            all_stat.append({
                'complication': comp, 'dataset': key, 'cell_type': sig,
                'delta': round(delta,5), 'pvalue': round(pval,5),
                'n_disease': len(d_vals), 'n_control': len(c_vals),
                'median_disease': round(float(np.median(d_vals)),4),
                'median_control': round(float(np.median(c_vals)),4),
            })

        # Spearman: transporter expression vs immune score
        trans_expr = entry.get('transporter_expr')
        if trans_expr is not None and isinstance(trans_expr, pd.DataFrame):
            for trans in TRANSPORTERS:
                if trans not in trans_expr.index: continue
                t_vals = trans_expr.loc[trans]
                for sig, sample_dict in sig_scores.items():
                    i_series = pd.to_numeric(pd.Series(sample_dict), errors='coerce').dropna()
                    common   = t_vals.index.intersection(i_series.index)
                    if len(common) < 5: continue
                    try:
                        r, p = stats.spearmanr(t_vals[common].values, i_series[common].values)
                    except:
                        r, p = 0, 1
                    all_corr.append({
                        'complication':comp,'dataset':key,
                        'transporter':trans,'alias':TRANS_ALIAS.get(trans,trans),
                        'cell_type':sig,'spearman_r':round(r,4),'pvalue':round(p,4),
                    })

stat_df = pd.DataFrame(all_stat)
corr_df = pd.DataFrame(all_corr)

# BH per complication
if not stat_df.empty:
    corrected = []
    for comp in COMPS:
        sub = stat_df[stat_df['complication']==comp].copy()
        if sub.empty: continue
        pv = sub['pvalue'].values; n = len(pv)
        order = np.argsort(pv); bh = np.zeros(n)
        for ri,idx in enumerate(order): bh[idx] = (ri+1)/n*0.05
        sub['sig'] = pv <= bh
        corrected.append(sub)
    stat_df = pd.concat(corrected, ignore_index=True)

stat_df.to_csv(os.path.join(OUTDIR,'immune_scores_all.csv'), index=False)
corr_df.to_csv(os.path.join(OUTDIR,'transporter_immune_correlation.csv'), index=False)
print(f"\nTotal stat tests: {len(stat_df)}  Total correlations: {len(corr_df)}")


# ════════════════════════════════════════════════════════════════════════════
# 3. Stats text
# ════════════════════════════════════════════════════════════════════════════
slines = ['PHASE 9 - IMMUNE INFILTRATION STATISTICS (ssGSEA + Mann-Whitney U)',
          '='*60]
for comp in COMPS:
    slines.append(f'\n-- {comp} --')
    sub = stat_df[stat_df['complication']==comp].copy() if not stat_df.empty else pd.DataFrame()
    if sub.empty: slines.append('  No data'); continue
    # Aggregate across datasets: take mean delta and min pvalue per cell type
    agg = sub.groupby('cell_type').agg(
        delta=('delta','mean'), pvalue=('pvalue','min'),
        n_disease=('n_disease','max'), n_control=('n_control','max')).reset_index()
    agg = agg.sort_values('delta',ascending=False)
    nd  = int(agg['n_disease'].max()); nc = int(agg['n_control'].max())
    slines.append(f'  Samples: {nd} disease, {nc} control')
    enr = agg[(agg['delta']>0)&(agg['pvalue']<0.05)]
    dep = agg[(agg['delta']<0)&(agg['pvalue']<0.05)]
    slines.append('  Enriched in disease (p<0.05):')
    for _,r in enr.iterrows():
        slines.append(f"    {r['cell_type']:25s}  delta={r['delta']:+.4f}  p={r['pvalue']:.4f}")
    slines.append('  Depleted in disease (p<0.05):')
    for _,r in dep.sort_values('delta').iterrows():
        slines.append(f"    {r['cell_type']:25s}  delta={r['delta']:+.4f}  p={r['pvalue']:.4f}")

if not corr_df.empty:
    slines.append('\n-- Top transporter-immune Spearman correlations (|r|>=0.3, p<0.05) --')
    strong = corr_df[(corr_df['spearman_r'].abs()>=0.3)&
                     (corr_df['pvalue']<0.05)].sort_values('spearman_r',ascending=False)
    for _,r in strong.head(20).iterrows():
        slines.append(f"  [{r['complication']}|{r['dataset'].split('_')[-1]}] "
                      f"{r['alias']:8s} <-> {r['cell_type']:25s}  "
                      f"r={r['spearman_r']:+.3f}  p={r['pvalue']:.4f}")

with open(os.path.join(OUTDIR,'immune_stats.txt'),'w') as f:
    f.write('\n'.join(slines))
print('\n'.join(slines))


# ════════════════════════════════════════════════════════════════════════════
# 4. Figures
# ════════════════════════════════════════════════════════════════════════════
def plot_comp(agg_df, comp, outpath):
    if agg_df.empty: return
    dp = agg_df.sort_values('delta')
    cols = [COMP_COLORS[comp] if d>0 else '#4A90D9' for d in dp['delta']]
    ec   = ['#FFD700' if p<0.05 else 'none' for p in dp['pvalue']]
    fig,ax = plt.subplots(figsize=(10,max(6,len(dp)*0.5+1.5)))
    fig.patch.set_facecolor('#0D0D0D'); ax.set_facecolor('#1A1A1A')
    ax.barh(dp['cell_type'],dp['delta'],color=cols,alpha=0.85,edgecolor=ec,linewidth=1.5)
    ax.axvline(0,color='white',linewidth=0.7,alpha=0.5)
    nd=int(dp['n_disease'].max()) if 'n_disease' in dp else '?'
    nc=int(dp['n_control'].max()) if 'n_control' in dp else '?'
    ax.set_xlabel('ssGSEA delta (disease - control)',color='white',fontsize=9)
    ax.set_title(f'{comp} — Immune Infiltration (n={nd}D/{nc}C; gold=p<0.05)',
                 color='white',fontsize=11,fontweight='bold')
    ax.tick_params(colors='white',labelsize=8.5)
    for sp in ax.spines.values(): sp.set_edgecolor('#444444')
    plt.tight_layout()
    plt.savefig(outpath,dpi=180,bbox_inches='tight',facecolor='#0D0D0D')
    plt.close()

print("\nGenerating per-complication plots ...")
for comp in COMPS:
    if stat_df.empty: break
    sub = stat_df[stat_df['complication']==comp]
    if sub.empty: continue
    agg = sub.groupby('cell_type').agg(delta=('delta','mean'),pvalue=('pvalue','min'),
        n_disease=('n_disease','max'),n_control=('n_control','max')).reset_index()
    plot_comp(agg, comp, os.path.join(OUTDIR,f'{comp}_immune_scores.png'))
    print(f"  {comp}: done")

# Figure 11 overview
print("Generating Figure 11 ...")
fig = plt.figure(figsize=(22,16)); fig.patch.set_facecolor('#0F0F0F')

ax_a = fig.add_axes([0.05,0.36,0.43,0.57]); ax_a.set_facecolor('#1A1A1A')
if not stat_df.empty:
    agg_all = stat_df.groupby(['complication','cell_type']).agg(
        delta=('delta','mean'),pvalue=('pvalue','min')).reset_index()
    heat = agg_all.pivot(index='cell_type',columns='complication',values='delta').fillna(0)
    heat = heat.reindex(columns=COMPS)
    heat = heat.loc[heat.std(axis=1).sort_values(ascending=False).index]
    mx   = max(heat.abs().max().max(),0.01)
    im   = ax_a.imshow(heat.values,cmap='RdBu_r',aspect='auto',vmin=-mx,vmax=mx)
    ax_a.set_xticks(range(len(COMPS))); ax_a.set_xticklabels(COMPS,color='white',fontsize=10,fontweight='bold')
    ax_a.set_yticks(range(len(heat))); ax_a.set_yticklabels(heat.index,color='white',fontsize=8.5)
    piv_p = agg_all.pivot(index='cell_type',columns='complication',values='pvalue').fillna(1)
    piv_p = piv_p.reindex(index=heat.index,columns=COMPS).fillna(1)
    for yi in range(len(heat)):
        for xi in range(len(COMPS)):
            if piv_p.iloc[yi,xi]<0.05:
                ax_a.text(xi,yi,'·',ha='center',va='center',color='white',fontsize=14)
    cb=plt.colorbar(im,ax=ax_a,fraction=0.04,pad=0.02)
    cb.ax.tick_params(colors='white',labelsize=7); cb.set_label('ssGSEA delta',color='white',fontsize=8)
ax_a.set_title('A  Immune Infiltration Heatmap (· = p<0.05)',color='white',fontsize=11,fontweight='bold')
for sp in ax_a.spines.values(): sp.set_edgecolor('#444444')

ax_b = fig.add_axes([0.55,0.62,0.41,0.31]); ax_b.set_facecolor('#1A1A1A')
if not stat_df.empty:
    m1_d,m2_d,cl=[],[],[]
    for comp in COMPS:
        sub=stat_df[stat_df['complication']==comp]
        m1=sub[sub['cell_type']=='Macrophages_M1']['delta'].mean()
        m2=sub[sub['cell_type']=='Macrophages_M2']['delta'].mean()
        if not np.isnan(m1) and not np.isnan(m2):
            m1_d.append(m1);m2_d.append(m2);cl.append(comp)
    if cl:
        x=np.arange(len(cl));w=0.35
        ax_b.bar(x-w/2,m1_d,w,label='M1 macrophage',color='#FF4444',alpha=0.85)
        ax_b.bar(x+w/2,m2_d,w,label='M2 macrophage',color='#4A90D9',alpha=0.85)
        ax_b.set_xticks(x);ax_b.set_xticklabels(cl,color='white',fontsize=10,fontweight='bold')
        ax_b.axhline(0,color='white',linewidth=0.6,alpha=0.4)
        ax_b.set_ylabel('ssGSEA delta',color='white',fontsize=9)
        ax_b.legend(labelcolor='white',facecolor='#1A1A1A',edgecolor='gray',fontsize=9)
ax_b.set_title('B  M1 vs M2 Macrophage Balance',color='white',fontsize=11,fontweight='bold')
ax_b.tick_params(colors='white',labelsize=9)
for sp in ax_b.spines.values(): sp.set_edgecolor('#444444')

ax_c = fig.add_axes([0.05,0.06,0.43,0.26]); ax_c.set_facecolor('#1A1A1A')
if not corr_df.empty:
    m1c=corr_df[corr_df['cell_type']=='Macrophages_M1']
    for trans,col in [('TLR4','#FF4444'),('CD36','#FFA500'),('SERCA2','#4A90D9'),('GLUT4','#4CAF50')]:
        sub=m1c[m1c['alias']==trans]
        if sub.empty: continue
        by_comp=sub.groupby('complication')['spearman_r'].mean()
        for comp,rv in by_comp.items():
            ax_c.scatter(rv,COMPS.index(comp) if comp in COMPS else 0,
                        c=col,s=150,alpha=0.85,edgecolors='white',linewidths=0.5)
    ax_c.set_yticks(range(len(COMPS)));ax_c.set_yticklabels(COMPS,color='white',fontsize=9)
    ax_c.axvline(0,color='white',linewidth=0.6,alpha=0.4)
    ax_c.set_xlabel('Spearman r vs M1 macrophage score',color='white',fontsize=9)
    from matplotlib.lines import Line2D
    leg=[Line2D([0],[0],marker='o',color='w',mfc=c,ms=9,label=t)
         for t,c in [('TLR4','#FF4444'),('CD36','#FFA500'),('SERCA2','#4A90D9'),('GLUT4','#4CAF50')]]
    ax_c.legend(handles=leg,labelcolor='white',facecolor='#1A1A1A',edgecolor='gray',fontsize=9)
ax_c.set_title('C  Transporter vs M1 Macrophage Spearman r',color='white',fontsize=11,fontweight='bold')
ax_c.tick_params(colors='white',labelsize=8)
for sp in ax_c.spines.values(): sp.set_edgecolor('#444444')

ax_d = fig.add_axes([0.55,0.06,0.41,0.51]); ax_d.set_facecolor('#1A1A1A')
if not stat_df.empty:
    top=stat_df[stat_df['pvalue']<0.05].sort_values('delta',ascending=False)
    top=top.groupby('complication').head(3)
    yt,yl,bv,bc=[],[],[],[]
    yi=0
    for comp in COMPS:
        for _,r in top[top['complication']==comp].iterrows():
            yt.append(yi);yl.append(f"[{comp}] {r['cell_type'].replace('_',' ')}")
            bv.append(r['delta']);bc.append(COMP_COLORS[comp] if r['delta']>0 else '#4A90D9');yi+=1
        yi+=0.5
    if bv:
        ax_d.barh(yt,bv,color=bc,alpha=0.85)
        ax_d.set_yticks(yt);ax_d.set_yticklabels(yl,color='white',fontsize=8)
        ax_d.axvline(0,color='white',linewidth=0.6,alpha=0.4)
        ax_d.set_xlabel('ssGSEA delta',color='white',fontsize=9)
ax_d.set_title('D  Top Enriched Cell Types per Complication',color='white',fontsize=11,fontweight='bold')
ax_d.tick_params(colors='white',labelsize=8)
for sp in ax_d.spines.values(): sp.set_edgecolor('#444444')

fig.suptitle('Figure 11 — Immune Cell Infiltration Analysis (ssGSEA) Across Diabetic Complications',
             color='white',fontsize=13,fontweight='bold',y=0.98)
for fmt in ['png','pdf']:
    fig.savefig(os.path.join(OUTDIR,f'Figure11_Immune_Overview.{fmt}'),
                dpi=200,bbox_inches='tight',facecolor='#0F0F0F')
plt.close()
print("  Figure 11: done")

# Save
results={'stat_df':stat_df,'corr_df':corr_df,'IMMUNE_SIGS':IMMUNE_SIGS,'stats_text':'\n'.join(slines)}
with open(os.path.join(DATA,'10_immune_results.pkl'),'wb') as f:
    pickle.dump(results,f)

print(f"\nAll outputs in: {OUTDIR}")
print("Results: ~/pan_complication_analysi/data/10_immune_results.pkl")
print("\n*** PHASE 9 COMPLETE ***")
print("Paste contents of immune_stats.txt to Claude.")
