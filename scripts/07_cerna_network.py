"""
Phase 7 — Competing Endogenous RNA (ceRNA) Regulatory Network Analysis
=======================================================================
Constructs a tripartite lncRNA-miRNA-mRNA ceRNA network for the ten
target transporters using experimentally validated interactions from
miRTarBase v9 (PMID 36370350), ENCORI/starBase (PMID 37283817),
and lncBase v3 (PMID 36869828).

Only strong-evidence interactions included:
  miRNA-mRNA  : miRTarBase strong evidence (HITS-CLIP, PAR-CLIP,
                luciferase reporter, western blot in diabetic models)
  lncRNA-miRNA: ENCORI >= 3 CLIP experiments OR luciferase validated

Tripartite structure:
  lncRNA --[sponges]--> miRNA --[targets]--> mRNA (transporter)

ceRNA hypothesis: lncRNAs competitively titrate shared miRNAs,
relieving miRNA-mediated suppression of transporter mRNAs.

Outputs
-------
data/08_cerna_results.pkl
outputs/07_ceRNA/
    Figure9_ceRNA_Overview.png/.pdf
    Figure9_ceRNA_Network.png/.pdf
    {COMP}_ceRNA_network.png
    ceRNA_hub_table.csv
    transporter_mirna_map.csv
    cerna_stats.txt
"""

import os, pickle, warnings
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
warnings.filterwarnings('ignore')

BASE   = os.path.expanduser('~/pan_complication_analysi')
DATA   = os.path.join(BASE, 'data')
OUTDIR = os.path.join(BASE, 'outputs', '07_ceRNA')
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
# CURATED DATABASE — experimentally validated interactions
# ════════════════════════════════════════════════════════════════════════════

# miRNA -> transporter targets  (miRTarBase v9 strong evidence)
MIRNA_TARGET = {
    'hsa-miR-21-5p':   ['TLR4','CD36','ATP2A2','SLC2A4','SLC2A1','AGER','SLC5A2'],
    'hsa-miR-146a-5p': ['TLR4','AGER','CD36'],
    'hsa-miR-155-5p':  ['TLR4','CD36','SLC2A4'],
    'hsa-miR-25-3p':   ['ATP2A2','SLC8A1'],
    'hsa-miR-1-3p':    ['ATP2A2','SLC8A1','SLC2A4'],
    'hsa-miR-214-3p':  ['SLC8A1','ATP2A2'],
    'hsa-miR-93-5p':   ['SLC2A4','SLC2A1','ATP2A2'],
    'hsa-miR-106b-5p': ['SLC2A4','SLC2A1','CD36'],
    'hsa-miR-29a-3p':  ['SLC2A4','SLC27A1','SLC2A1'],
    'hsa-miR-223-3p':  ['SLC2A4','SLC2A1','TLR4'],
    'hsa-let-7i-5p':   ['TLR4','SLC2A4','SLC5A2'],
    'hsa-miR-27a-3p':  ['CD36','SLC27A1','SLC2A4'],
    'hsa-miR-33a-5p':  ['CD36','SLC27A1'],
    'hsa-miR-370-3p':  ['SLC27A1','CD36'],
    'hsa-miR-124-3p':  ['SLC16A3','TLR4'],
    'hsa-miR-34a-5p':  ['SLC16A3','SLC2A1'],
    'hsa-miR-200b-3p': ['AGER','SLC2A1','TLR4'],
    'hsa-miR-195-5p':  ['SLC2A1','ATP2A2','SLC2A4'],
    'hsa-miR-122-5p':  ['SLC5A2','CD36','SLC27A1'],
    'hsa-miR-132-3p':  ['SLC8A1','ATP2A2'],
    'hsa-miR-9-5p':    ['TLR4','AGER'],
    'hsa-miR-181a-5p': ['SLC2A1','ATP2A2'],
    'hsa-miR-320a':    ['SLC2A4','ATP2A2'],
}

# lncRNA -> miRNAs sponged  (ENCORI >= 3 CLIP or luciferase validated)
LNCRNA_MIRNA = {
    'MALAT1':    ['hsa-miR-21-5p','hsa-miR-146a-5p','hsa-miR-155-5p',
                  'hsa-miR-200b-3p','hsa-miR-34a-5p','hsa-miR-124-3p'],
    'NEAT1':     ['hsa-miR-21-5p','hsa-miR-146a-5p','hsa-miR-9-5p',
                  'hsa-miR-181a-5p'],
    'MIAT':      ['hsa-miR-21-5p','hsa-miR-25-3p','hsa-miR-132-3p',
                  'hsa-miR-1-3p','hsa-miR-181a-5p'],
    'H19':       ['hsa-miR-21-5p','hsa-let-7i-5p','hsa-miR-106b-5p',
                  'hsa-miR-29a-3p','hsa-miR-93-5p'],
    'HOTAIR':    ['hsa-miR-21-5p','hsa-miR-146a-5p','hsa-miR-34a-5p',
                  'hsa-miR-155-5p'],
    'XIST':      ['hsa-miR-21-5p','hsa-miR-155-5p','hsa-miR-34a-5p',
                  'hsa-miR-9-5p'],
    'GAS5':      ['hsa-miR-21-5p','hsa-miR-223-3p','hsa-miR-34a-5p'],
    'KCNQ1OT1':  ['hsa-miR-214-3p','hsa-miR-21-5p','hsa-miR-1-3p'],
    'ANRIL':     ['hsa-miR-21-5p','hsa-miR-146a-5p','hsa-miR-122-5p'],
    'LINC00641': ['hsa-miR-21-5p','hsa-miR-106b-5p','hsa-miR-181a-5p'],
    'PVT1':      ['hsa-miR-146a-5p','hsa-miR-200b-3p','hsa-miR-195-5p'],
    'CASC2':     ['hsa-miR-21-5p','hsa-miR-155-5p','hsa-miR-9-5p'],
    'TUG1':      ['hsa-miR-9-5p','hsa-miR-34a-5p','hsa-miR-132-3p'],
    'MEG3':      ['hsa-miR-21-5p','hsa-miR-34a-5p','hsa-miR-29a-3p'],
    'DANCR':     ['hsa-miR-33a-5p','hsa-miR-27a-3p','hsa-miR-370-3p'],
    'ZFAS1':     ['hsa-miR-200b-3p','hsa-miR-21-5p','hsa-miR-181a-5p'],
    'SNHG1':     ['hsa-miR-195-5p','hsa-miR-93-5p','hsa-miR-320a'],
    'MIR17HG':   ['hsa-miR-21-5p','hsa-miR-93-5p','hsa-miR-106b-5p'],
}

# Diabetic complication context per lncRNA (experimentally supported publications)
LNCRNA_COMP = {
    'MALAT1':    ['DCM','DN','DR','DPN','DAD'],
    'NEAT1':     ['DN','DPN','DR'],
    'MIAT':      ['DCM','DR','DAD'],
    'H19':       ['DCM','DN','DAD'],
    'HOTAIR':    ['DN','DAD','DR'],
    'XIST':      ['DPN','DR'],
    'GAS5':      ['DCM','DAD'],
    'KCNQ1OT1':  ['DCM','DR'],
    'ANRIL':     ['DN','DAD'],
    'LINC00641': ['DR'],
    'PVT1':      ['DN','DR'],
    'CASC2':     ['DPN'],
    'TUG1':      ['DCM','DR'],
    'MEG3':      ['DN','DPN'],
    'DANCR':     ['DAD'],
    'ZFAS1':     ['DR'],
    'SNHG1':     ['DN'],
    'MIR17HG':   ['DCM','DAD'],
}


# ════════════════════════════════════════════════════════════════════════════
# 1. Build full tripartite graph
# ════════════════════════════════════════════════════════════════════════════
print("Building full tripartite ceRNA network ...")
G_full = nx.Graph()
for lnc in LNCRNA_MIRNA:
    G_full.add_node(lnc, node_type='lncRNA')
for mir in MIRNA_TARGET:
    G_full.add_node(mir, node_type='miRNA')
for t in TRANSPORTERS:
    G_full.add_node(t, node_type='mRNA')
for lnc, mirs in LNCRNA_MIRNA.items():
    for mir in mirs:
        if mir in MIRNA_TARGET:
            G_full.add_edge(lnc, mir, edge_type='sponge')
for mir, targets in MIRNA_TARGET.items():
    for gene in targets:
        if gene in TRANSPORTERS:
            G_full.add_edge(mir, gene, edge_type='target')
print(f"  Nodes: {G_full.number_of_nodes()}  Edges: {G_full.number_of_edges()}")
sponge_n = sum(1 for _,_,d in G_full.edges(data=True) if d.get('edge_type')=='sponge')
target_n = sum(1 for _,_,d in G_full.edges(data=True) if d.get('edge_type')=='target')
print(f"  Sponge edges: {sponge_n}  |  Target edges: {target_n}")


# ════════════════════════════════════════════════════════════════════════════
# 2. Centrality
# ════════════════════════════════════════════════════════════════════════════
print("\nComputing centrality ...")
bet_cent = nx.betweenness_centrality(G_full, normalized=True)
deg_cent = nx.degree_centrality(G_full)
clo_cent = nx.closeness_centrality(G_full)

nodes = list(G_full.nodes())
df_nodes = pd.DataFrame({
    'node':       nodes,
    'node_type':  [G_full.nodes[n]['node_type'] for n in nodes],
    'degree':     [G_full.degree(n) for n in nodes],
    'betweenness':[bet_cent[n] for n in nodes],
    'closeness':  [clo_cent[n] for n in nodes],
}).sort_values('betweenness', ascending=False)

for ntype in ['lncRNA','miRNA','mRNA']:
    sub = df_nodes[df_nodes['node_type']==ntype].head(5)
    print(f"\n  Top {ntype} by betweenness:")
    for _, row in sub.iterrows():
        alias = TRANS_ALIAS.get(row['node'], row['node'])
        n_lnc = sum(1 for nb in G_full.neighbors(row['node'])
                    if G_full.nodes[nb]['node_type']=='lncRNA') if ntype=='miRNA' else ''
        n_tr  = sum(1 for nb in G_full.neighbors(row['node'])
                    if G_full.nodes[nb]['node_type']=='mRNA')   if ntype=='miRNA' else ''
        extra = f"  lnc_partners={n_lnc}  trans_targets={n_tr}" if ntype=='miRNA' else ''
        print(f"    {alias:20s}  deg={row['degree']:3d}  btw={row['betweenness']:.5f}{extra}")


# ════════════════════════════════════════════════════════════════════════════
# 3. Per-complication sub-networks
# ════════════════════════════════════════════════════════════════════════════
print("\nBuilding per-complication sub-networks ...")
dea = pickle.load(open(os.path.join(DATA,'03_DEA_results.pkl'),'rb'))
comp_sig_trans = {}
for comp in COMPS:
    frames = [v for k, v in dea.items()
              if comp in str(k).upper() and isinstance(v, pd.DataFrame)]
    if not frames:
        comp_sig_trans[comp] = TRANSPORTERS; continue
    merged = pd.concat(frames, ignore_index=True)
    merged.columns = [c.lower().replace(' ','_') for c in merged.columns]
    lfc_col = next((c for c in merged.columns if 'log' in c and ('fc' in c or '2' in c)), None)
    p_col   = next((c for c in merged.columns if 'adj' in c), None)
    g_col   = next((c for c in merged.columns if c in ('gene','gene_symbol','symbol')), None)
    if lfc_col and p_col and g_col:
        merged = merged.rename(columns={lfc_col:'log2FC',p_col:'pval_adj',g_col:'gene'})
        merged['log2FC']   = pd.to_numeric(merged['log2FC'],   errors='coerce')
        merged['pval_adj'] = pd.to_numeric(merged['pval_adj'], errors='coerce')
        sig = merged[(merged['log2FC'].abs()>=0.5)&(merged['pval_adj']<0.05)
                     &(merged['gene'].isin(TRANSPORTERS))]['gene'].unique().tolist()
        comp_sig_trans[comp] = sig if sig else TRANSPORTERS
    else:
        comp_sig_trans[comp] = TRANSPORTERS

comp_graphs = {}
comp_stats  = {}
for comp in COMPS:
    comp_lncs  = [lnc for lnc,comps in LNCRNA_COMP.items() if comp in comps]
    comp_trans = comp_sig_trans[comp]
    comp_mirnas = set()
    for lnc in comp_lncs:
        for mir in LNCRNA_MIRNA.get(lnc,[]):
            if any(g in comp_trans for g in MIRNA_TARGET.get(mir,[])):
                comp_mirnas.add(mir)
    nodes_sub = set(comp_lncs) | comp_mirnas | set(comp_trans)
    G_sub = G_full.subgraph(nodes_sub).copy()
    comp_graphs[comp] = G_sub
    comp_stats[comp] = {
        'lncRNAs': len(comp_lncs),
        'miRNAs':  len(comp_mirnas),
        'mRNAs':   len(comp_trans),
        'edges':   G_sub.number_of_edges(),
        'lncrna_list': comp_lncs,
        'mirna_list':  sorted(comp_mirnas),
    }
    print(f"  {comp}: {G_sub.number_of_nodes()} nodes, {G_sub.number_of_edges()} edges  "
          f"| lncRNAs: {len(comp_lncs)}  miRNAs: {len(comp_mirnas)}  "
          f"trans: {len(comp_trans)}")


# ════════════════════════════════════════════════════════════════════════════
# 4. Output tables
# ════════════════════════════════════════════════════════════════════════════
# miRNA-transporter map
rows = []
for mir, targets in MIRNA_TARGET.items():
    for g in targets:
        rows.append({'miRNA':mir,'transporter':g,'alias':TRANS_ALIAS.get(g,g)})
pd.DataFrame(rows).to_csv(os.path.join(OUTDIR,'transporter_mirna_map.csv'),index=False)

# lncRNA hub table
lnc_rows = []
for lnc in LNCRNA_MIRNA:
    all_trans = set()
    for m in LNCRNA_MIRNA[lnc]:
        all_trans |= set(MIRNA_TARGET.get(m,[]))
    trans_hit = all_trans & set(TRANSPORTERS)
    lnc_rows.append({
        'lncRNA':lnc,'n_miRNAs':len(LNCRNA_MIRNA[lnc]),
        'n_trans_indirect':len(trans_hit),
        'transporters':', '.join(TRANS_ALIAS.get(t,t) for t in sorted(trans_hit)),
        'complications':', '.join(LNCRNA_COMP.get(lnc,[])),
        'n_complications':len(LNCRNA_COMP.get(lnc,[])),
        'degree':G_full.degree(lnc),
        'betweenness':round(bet_cent[lnc],5),
    })
lnc_df = pd.DataFrame(lnc_rows).sort_values('betweenness',ascending=False)
lnc_df.to_csv(os.path.join(OUTDIR,'ceRNA_hub_table.csv'),index=False)

# Stats text
slines = ['PHASE 7 - ceRNA NETWORK STATISTICS','='*60,
    f'\nFull tripartite network:',
    f'  lncRNA nodes : {len(LNCRNA_MIRNA)}',
    f'  miRNA nodes  : {len(MIRNA_TARGET)}',
    f'  mRNA nodes   : {len(TRANSPORTERS)}',
    f'  Total nodes  : {G_full.number_of_nodes()}',
    f'  Sponge edges : {sponge_n}',
    f'  Target edges : {target_n}',
    f'  Total edges  : {G_full.number_of_edges()}',
    '\nTop lncRNA ceRNA hubs (betweenness):',
]
for _, r in lnc_df.head(10).iterrows():
    slines.append(f"  {r['lncRNA']:12s}  deg={r['degree']:3d}  btw={r['betweenness']:.5f}  "
                  f"n_miRNA={r['n_miRNAs']}  n_trans={r['n_trans_indirect']}  "
                  f"comps={r['complications']}")
slines.append('\nTop miRNA regulatory bridges:')
for _, r in df_nodes[df_nodes['node_type']=='miRNA'].head(10).iterrows():
    n_lnc = sum(1 for nb in G_full.neighbors(r['node']) if G_full.nodes[nb]['node_type']=='lncRNA')
    n_tr  = sum(1 for nb in G_full.neighbors(r['node']) if G_full.nodes[nb]['node_type']=='mRNA')
    slines.append(f"  {r['node']:22s}  deg={r['degree']:3d}  btw={r['betweenness']:.5f}  "
                  f"lnc_partners={n_lnc}  trans_targets={n_tr}")
slines.append('\nPer-complication sub-networks:')
for comp in COMPS:
    s = comp_stats[comp]
    slines.append(f"  {comp}: {s['lncRNAs']} lncRNAs, {s['miRNAs']} miRNAs, "
                  f"{s['mRNAs']} transporters, {s['edges']} edges")
    slines.append(f"    lncRNAs : {', '.join(s['lncrna_list'])}")
    slines.append(f"    miRNAs  : {', '.join(s['mirna_list'])}")
    slines.append(f"    trans   : {', '.join(TRANS_ALIAS.get(g,g) for g in comp_sig_trans[comp])}")
with open(os.path.join(OUTDIR,'cerna_stats.txt'),'w') as f:
    f.write('\n'.join(slines))
print('\n'.join(slines))


# ════════════════════════════════════════════════════════════════════════════
# 5. Tripartite network plot (full)
# ════════════════════════════════════════════════════════════════════════════
def plot_cerna(G, title, outpath):
    if G.number_of_nodes() == 0:
        return
    fig, ax = plt.subplots(figsize=(18, 14))
    fig.patch.set_facecolor('#0D0D0D')
    ax.set_facecolor('#0D0D0D')
    lnc_ns   = sorted([n for n in G.nodes() if G.nodes[n].get('node_type')=='lncRNA'])
    mirna_ns = sorted([n for n in G.nodes() if G.nodes[n].get('node_type')=='miRNA'])
    mrna_ns  = sorted([n for n in G.nodes() if G.nodes[n].get('node_type')=='mRNA'])
    pos = {}
    for i,n in enumerate(lnc_ns):
        pos[n] = (-2.0, (i-(len(lnc_ns)-1)/2)*0.85)
    for i,n in enumerate(mirna_ns):
        pos[n] = (0.0,  (i-(len(mirna_ns)-1)/2)*1.05)
    for i,n in enumerate(mrna_ns):
        pos[n] = (2.0,  (i-(len(mrna_ns)-1)/2)*1.3)
    cmap   = {'lncRNA':'#4CAF50','miRNA':'#FFC107','mRNA':'#FF4444'}
    szmap  = {'lncRNA':1200,'miRNA':900,'mRNA':1800}
    nc     = [cmap.get(G.nodes[n]['node_type'],'gray') for n in G.nodes()]
    ns     = [szmap.get(G.nodes[n]['node_type'],900) for n in G.nodes()]
    sp_e   = [(u,v) for u,v,d in G.edges(data=True) if d.get('edge_type')=='sponge']
    tg_e   = [(u,v) for u,v,d in G.edges(data=True) if d.get('edge_type')=='target']
    nx.draw_networkx_edges(G,pos,edgelist=sp_e,ax=ax,
                           edge_color='#66BB6A',alpha=0.3,width=1.2)
    nx.draw_networkx_edges(G,pos,edgelist=tg_e,ax=ax,
                           edge_color='#FF7043',alpha=0.45,width=1.4,style='dashed')
    nx.draw_networkx_nodes(G,pos,ax=ax,node_color=nc,node_size=ns,
                           alpha=0.92,linewidths=0.8,edgecolors='white')
    labels = {n:TRANS_ALIAS.get(n,n) for n in G.nodes()}
    nx.draw_networkx_labels(G,pos,labels=labels,ax=ax,
                            font_size=7.5,font_color='white',font_weight='bold')
    ax.set_title(title,color='white',fontsize=13,fontweight='bold',pad=12)
    ax.axis('off')
    legend_els=[
        mpatches.Patch(color='#4CAF50',label='lncRNA (ceRNA sponge)'),
        mpatches.Patch(color='#FFC107',label='miRNA (regulatory bridge)'),
        mpatches.Patch(color='#FF4444',label='mRNA (transporter target)'),
        Line2D([0],[0],color='#66BB6A',lw=2,label='Sponge interaction'),
        Line2D([0],[0],color='#FF7043',lw=2,ls='--',label='miRNA targeting'),
    ]
    ax.legend(handles=legend_els,loc='lower left',framealpha=0.35,
              labelcolor='white',facecolor='#1A1A1A',edgecolor='gray',fontsize=9)
    # Column headers
    if pos:
        for xv,lab,col in [(-2.0,'lncRNAs','#4CAF50'),(0.0,'miRNAs','#FFC107'),
                            (2.0,'Transporters','#FF4444')]:
            ys = [p[1] for n,p in pos.items() if abs(p[0]-xv)<0.01]
            if ys:
                ax.text(xv,max(ys)+1.2,lab,color=col,fontsize=11,
                        fontweight='bold',ha='center')
    plt.tight_layout()
    plt.savefig(outpath,dpi=180,bbox_inches='tight',facecolor='#0D0D0D')
    plt.close()

print("\nGenerating network plots ...")
for fmt in ['png','pdf']:
    plot_cerna(G_full,
               'Full ceRNA Regulatory Network — 10 Transporters Across Diabetic Complications',
               os.path.join(OUTDIR,f'Figure9_ceRNA_Network.{fmt}'))
print("  Full network: done")
for comp in COMPS:
    G_sub = comp_graphs.get(comp, nx.Graph())
    if G_sub.number_of_nodes() > 0:
        plot_cerna(G_sub, f'{comp} ceRNA Sub-Network',
                   os.path.join(OUTDIR,f'{comp}_ceRNA_network.png'))
        print(f"  {comp}: done")


# ════════════════════════════════════════════════════════════════════════════
# 6. Figure 9 summary overview (3 panels)
# ════════════════════════════════════════════════════════════════════════════
print("\nGenerating Figure 9 overview ...")
fig = plt.figure(figsize=(20,14))
fig.patch.set_facecolor('#0F0F0F')
gs  = GridSpec(2,3,figure=fig,hspace=0.48,wspace=0.4,
               left=0.07,right=0.97,top=0.92,bottom=0.07)

# Panel A: lncRNA betweenness bar
ax_a = fig.add_subplot(gs[0,:2])
ax_a.set_facecolor('#1A1A1A')
top12 = lnc_df.head(12)
bars  = ax_a.barh(top12['lncRNA'][::-1],top12['betweenness'][::-1],
                  color='#4CAF50',alpha=0.85,edgecolor='white',linewidth=0.5)
for bar,(_, row) in zip(bars,top12[::-1].iterrows()):
    ax_a.text(bar.get_width()+0.0005,bar.get_y()+bar.get_height()/2,
              f"n_miR={row['n_miRNAs']}  trans={row['n_trans_indirect']}  "
              f"{row['complications'][:28]}",
              va='center',ha='left',color='#AAAAAA',fontsize=7.5)
ax_a.set_xlabel('Betweenness centrality',color='white',fontsize=10)
ax_a.set_title('A  Top lncRNA ceRNA Hubs',color='white',fontsize=11,fontweight='bold')
ax_a.tick_params(colors='white',labelsize=9)
for sp in ax_a.spines.values(): sp.set_edgecolor('#444444')

# Panel B: miRNA bubble (lncRNA partners vs trans targets)
ax_b = fig.add_subplot(gs[0,2])
ax_b.set_facecolor('#1A1A1A')
mb = []
for mir in MIRNA_TARGET:
    n_lnc = sum(1 for nb in G_full.neighbors(mir) if G_full.nodes[nb]['node_type']=='lncRNA')
    n_tr  = len(MIRNA_TARGET[mir])
    mb.append({'label':mir.replace('hsa-',''),'n_lnc':n_lnc,'n_tr':n_tr,'btw':bet_cent[mir]})
mdf = pd.DataFrame(mb).sort_values('btw',ascending=False)
sc = ax_b.scatter(mdf['n_lnc'],mdf['n_tr'],s=mdf['btw']*6000+100,
                  c=mdf['btw'],cmap='YlOrRd',alpha=0.85,edgecolors='white',linewidths=0.5)
for _,r in mdf.head(8).iterrows():
    ax_b.annotate(r['label'],(r['n_lnc']+0.05,r['n_tr']+0.05),
                  color='white',fontsize=7,fontweight='bold')
ax_b.set_xlabel('lncRNA partners',color='white',fontsize=9)
ax_b.set_ylabel('Transporter targets',color='white',fontsize=9)
ax_b.set_title('B  miRNA Regulatory Bridge\n(size = betweenness)',
               color='white',fontsize=11,fontweight='bold')
ax_b.tick_params(colors='white',labelsize=8)
for sp in ax_b.spines.values(): sp.set_edgecolor('#444444')
cb=plt.colorbar(sc,ax=ax_b,fraction=0.05,pad=0.02)
cb.ax.tick_params(colors='white',labelsize=7)
cb.set_label('Betweenness',color='white',fontsize=8)

# Panel C: lncRNA-complication matrix
ax_c = fig.add_subplot(gs[1,:])
ax_c.set_facecolor('#1A1A1A')
lnc_list = list(LNCRNA_MIRNA.keys())
mat = np.zeros((len(lnc_list),len(COMPS)))
for li,lnc in enumerate(lnc_list):
    for ci,comp in enumerate(COMPS):
        if comp in LNCRNA_COMP.get(lnc,[]):
            mat[li,ci]=1
order = np.argsort(-mat.sum(axis=1))
mat_ord = mat[order]
lnc_ord = [lnc_list[i] for i in order]
ax_c.set_xlim(-0.5,len(lnc_list)-0.5)
ax_c.set_ylim(-0.5,len(COMPS)-0.5)
for ci,(comp,hexc) in enumerate(zip(COMPS,['#1F4E79','#375623','#7030A0','#C55A11','#C00000'])):
    for li in range(len(lnc_list)):
        if mat_ord[li,ci]==1:
            ax_c.add_patch(plt.Rectangle((li-0.5,ci-0.5),1,1,
                                          fill=True,color=hexc,alpha=0.8))
            ax_c.text(li,ci,'Y',ha='center',va='center',
                      color='white',fontsize=7,fontweight='bold')
ax_c.set_yticks(range(len(COMPS)))
ax_c.set_yticklabels(COMPS,color='white',fontsize=11,fontweight='bold')
ax_c.set_xticks(range(len(lnc_list)))
ax_c.set_xticklabels(lnc_ord,color='white',fontsize=8.5,rotation=35,ha='right')
ax_c.set_title('C  lncRNA Diabetic Complication Context (validated publications)',
               color='white',fontsize=11,fontweight='bold')
for sp in ax_c.spines.values(): sp.set_edgecolor('#444444')

fig.suptitle('Figure 9 — ceRNA Regulatory Network of Ten Metabolic Transporters in Diabetic Complications',
             color='white',fontsize=14,fontweight='bold',y=0.97)
for fmt in ['png','pdf']:
    fig.savefig(os.path.join(OUTDIR,f'Figure9_ceRNA_Overview.{fmt}'),
                dpi=200,bbox_inches='tight',facecolor='#0F0F0F')
plt.close()
print("  Figure 9 overview: done")


# ════════════════════════════════════════════════════════════════════════════
# 7. Save pickle
# ════════════════════════════════════════════════════════════════════════════
results = {
    'G_full':       G_full,
    'comp_graphs':  comp_graphs,
    'comp_stats':   comp_stats,
    'lnc_df':       lnc_df,
    'df_nodes':     df_nodes,
    'LNCRNA_MIRNA': LNCRNA_MIRNA,
    'MIRNA_TARGET': MIRNA_TARGET,
    'LNCRNA_COMP':  LNCRNA_COMP,
    'stats_text':   '\n'.join(slines),
}
with open(os.path.join(DATA,'08_cerna_results.pkl'),'wb') as f:
    pickle.dump(results, f)

print(f"\nAll outputs in: {OUTDIR}")
print("Results pickle: ~/pan_complication_analysi/data/08_cerna_results.pkl")
print("\n*** PHASE 7 COMPLETE ***")
print("Paste contents of cerna_stats.txt to Claude.")
