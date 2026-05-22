"""
Phase 6 — Protein-Protein Interaction Network Analysis
=======================================================
Uses STRING API to build PPI networks for each diabetic complication,
calculates network topology metrics, identifies hub genes via multiple
centrality measures (degree, betweenness, closeness, eigenvector),
and characterises transporter connectivity within each network.

Outputs
-------
data/07_ppi_results.pkl
outputs/06_PPI/
    Figure8_PPI_Overview.png/.pdf
    {COMP}_network.png
    {COMP}_hub_table.csv
    transporter_connectivity_all.csv
    ppi_network_stats.txt
"""

import os, sys, time, json, warnings, pickle
import requests
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
warnings.filterwarnings('ignore')

# ── Paths ─────────────────────────────────────────────────────────────────
BASE   = os.path.expanduser('~/pan_complication_analysi')
DATA   = os.path.join(BASE, 'data')
OUTDIR = os.path.join(BASE, 'outputs', '06_PPI')
os.makedirs(OUTDIR, exist_ok=True)

# ── Constants ──────────────────────────────────────────────────────────────
TRANSPORTERS = ['SLC2A4','SLC5A2','CD36','AGER','SLC16A3',
                'TLR4','ATP2A2','SLC8A1','SLC2A1','SLC27A1']
TRANS_ALIAS  = {'SLC2A4':'GLUT4','SLC5A2':'SGLT2','CD36':'CD36',
                'AGER':'RAGE','SLC16A3':'MCT4','TLR4':'TLR4',
                'ATP2A2':'SERCA2','SLC8A1':'NCX1',
                'SLC2A1':'GLUT1','SLC27A1':'FATP1'}
COMPS        = ['DCM','DN','DR','DPN','DAD']
COMP_COLORS  = {'DCM':'#1F4E79','DN':'#375623','DR':'#7030A0',
                'DPN':'#C55A11','DAD':'#C00000'}
STRING_API   = 'https://string-db.org/api/json'
SPECIES      = 9606

# Thresholds
DEG_LFC_THR  = 0.5
DEG_P_THR    = 0.05
STRING_SCORE = 400
MAX_GENES    = 400
N_HUBS       = 20


# ═══════════════════════════════════════════════════════════════════════════
# 1. Load DEA results
# ═══════════════════════════════════════════════════════════════════════════
print("Loading DEA results ...")
dea = pickle.load(open(os.path.join(DATA, '03_DEA_results.pkl'), 'rb'))

# Inspect structure
print("  DEA keys:", list(dea.keys())[:8])
first_val = next(iter(dea.values()))
print("  First entry type:", type(first_val))
if isinstance(first_val, pd.DataFrame):
    print("  Columns:", first_val.columns.tolist()[:8])

# Build per-complication gene lists
# Try to detect key structure: may be {comp: df} or {dataset_key: df}
comp_genes = {}
for comp in COMPS:
    frames = []
    for key, val in dea.items():
        key_str = str(key).upper()
        if comp in key_str and isinstance(val, pd.DataFrame):
            frames.append(val)
    if not frames:
        # fallback: try nested dict
        for key, val in dea.items():
            if isinstance(val, dict) and comp in str(val.keys()).upper():
                for subkey, subval in val.items():
                    if comp in str(subkey).upper() and isinstance(subval, pd.DataFrame):
                        frames.append(subval)
    if not frames:
        print(f"  {comp}: no DEA frame found")
        comp_genes[comp] = {'up':[], 'down':[], 'all':[]}
        continue

    merged = pd.concat(frames, ignore_index=True)
    # Normalise column names
    merged.columns = [c.lower().replace(' ','_') for c in merged.columns]
    lfc_col = next((c for c in merged.columns if 'log2' in c or 'lfc' in c or 'logfc' in c), None)
    p_col   = next((c for c in merged.columns if 'adj' in c and 'p' in c), None)
    g_col   = next((c for c in merged.columns if c in ('gene','gene_symbol','symbol')), None)
    if not all([lfc_col, p_col, g_col]):
        print(f"  {comp}: column detection failed. cols={merged.columns.tolist()[:6]}")
        comp_genes[comp] = {'up':[], 'down':[], 'all':[]}
        continue

    merged = merged.rename(columns={lfc_col:'log2FC', p_col:'pval_adj', g_col:'gene'})
    merged['log2FC']  = pd.to_numeric(merged['log2FC'],  errors='coerce')
    merged['pval_adj'] = pd.to_numeric(merged['pval_adj'], errors='coerce')
    merged = merged.dropna(subset=['log2FC','pval_adj','gene'])
    merged['abs_lfc'] = merged['log2FC'].abs()
    merged = merged.sort_values('abs_lfc', ascending=False).drop_duplicates('gene')

    up   = merged[(merged['log2FC'] >  DEG_LFC_THR) & (merged['pval_adj'] < DEG_P_THR)]['gene'].tolist()
    down = merged[(merged['log2FC'] < -DEG_LFC_THR) & (merged['pval_adj'] < DEG_P_THR)]['gene'].tolist()
    all_genes = list(set(up + down + TRANSPORTERS))
    if len(all_genes) > MAX_GENES:
        top = merged.nlargest(MAX_GENES - len(TRANSPORTERS), 'abs_lfc')['gene'].tolist()
        all_genes = list(set(top + TRANSPORTERS))

    comp_genes[comp] = {'up':up, 'down':down, 'all':all_genes, 'merged':merged}
    print(f"  {comp}: {len(up)} up, {len(down)} down -> {len(all_genes)} genes for PPI")


# ═══════════════════════════════════════════════════════════════════════════
# 2. STRING API query
# ═══════════════════════════════════════════════════════════════════════════
def query_string(genes, species=9606, score_thr=400, retries=3):
    if not genes:
        return []
    url = f"{STRING_API}/network"
    params = {
        'identifiers': '\r'.join(genes),
        'species': species,
        'required_score': score_thr,
        'caller_identity': 'pan_complication_study'
    }
    for attempt in range(retries):
        try:
            resp = requests.post(url, data=params, timeout=90)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            print(f"    STRING attempt {attempt+1} failed: {e}")
            time.sleep(8 * (attempt + 1))
    return []

print("\nQuerying STRING database ...")
ppi_edges = {}
for comp in COMPS:
    genes = comp_genes[comp].get('all', [])
    if not genes:
        ppi_edges[comp] = []
        continue
    print(f"  {comp}: querying {len(genes)} genes ...", end='', flush=True)
    raw = query_string(genes, species=SPECIES, score_thr=STRING_SCORE)
    edges = []
    for e in raw:
        a = e.get('preferredName_A','').upper()
        b = e.get('preferredName_B','').upper()
        s = float(e.get('score', 0))
        if a and b and a != b:
            edges.append((a, b, s))
    ppi_edges[comp] = edges
    print(f" -> {len(edges)} interactions")
    time.sleep(1.5)


# ═══════════════════════════════════════════════════════════════════════════
# 3. Build NetworkX graphs and compute centrality
# ═══════════════════════════════════════════════════════════════════════════
print("\nBuilding networks and computing centrality ...")
graphs     = {}
hub_tables = {}
trans_conn = {}

for comp in COMPS:
    edges = ppi_edges.get(comp, [])
    if not edges:
        print(f"  {comp}: no edges")
        graphs[comp]     = nx.Graph()
        hub_tables[comp] = pd.DataFrame()
        trans_conn[comp] = {}
        continue

    G = nx.Graph()
    for a, b, s in edges:
        G.add_edge(a, b, weight=s)

    # Keep largest connected component
    if not nx.is_connected(G):
        largest = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest).copy()

    print(f"  {comp}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges (LCC)")

    # Centrality
    deg_cent = nx.degree_centrality(G)
    bet_cent = nx.betweenness_centrality(G, normalized=True, weight='weight')
    clo_cent = nx.closeness_centrality(G)
    try:
        eig_cent = nx.eigenvector_centrality(G, max_iter=500, weight='weight')
    except:
        eig_cent = {n: 0.0 for n in G.nodes()}

    nodes = list(G.nodes())
    df_cent = pd.DataFrame({
        'gene':        nodes,
        'degree':      [G.degree(n) for n in nodes],
        'degree_cent': [deg_cent[n] for n in nodes],
        'betweenness': [bet_cent[n] for n in nodes],
        'closeness':   [clo_cent[n] for n in nodes],
        'eigenvector': [eig_cent[n] for n in nodes],
    })
    for col in ['degree_cent','betweenness','closeness','eigenvector']:
        df_cent[f'{col}_rank'] = df_cent[col].rank(ascending=False)
    df_cent['hub_score']      = df_cent[['degree_cent_rank','betweenness_rank',
                                          'closeness_rank','eigenvector_rank']].mean(axis=1)
    df_cent['is_transporter'] = df_cent['gene'].isin(TRANSPORTERS)
    df_cent['complication']   = comp
    df_cent = df_cent.sort_values('hub_score')

    graphs[comp]     = G
    hub_tables[comp] = df_cent

    # Transporter metrics
    tc = {}
    for t in TRANSPORTERS:
        if t not in G.nodes():
            continue
        neighbors = list(G.neighbors(t))
        row = df_cent[df_cent['gene'] == t]
        tc[t] = {
            'degree':      G.degree(t),
            'betweenness': round(bet_cent.get(t, 0), 5),
            'closeness':   round(clo_cent.get(t, 0), 5),
            'eigenvector': round(eig_cent.get(t, 0), 5),
            'hub_score':   round(float(row['hub_score'].values[0]), 2) if len(row) else None,
            'n_neighbors': len(neighbors),
            'neighbors':   neighbors[:10],
        }
    trans_conn[comp] = tc
    if tc:
        print(f"    Transporters in network: {[TRANS_ALIAS.get(g,g) for g in tc]}")


# ═══════════════════════════════════════════════════════════════════════════
# 4. Save CSVs and stats text
# ═══════════════════════════════════════════════════════════════════════════
all_hub_frames = []
for comp in COMPS:
    df = hub_tables.get(comp, pd.DataFrame())
    if not df.empty:
        df.to_csv(os.path.join(OUTDIR, f'{comp}_hub_table.csv'), index=False)
        all_hub_frames.append(df.head(N_HUBS))

if all_hub_frames:
    pd.concat(all_hub_frames).to_csv(
        os.path.join(OUTDIR, 'hub_genes_all_complications.csv'), index=False)

# Transporter connectivity table
rows = []
for comp, tc in trans_conn.items():
    for gene, m in tc.items():
        rows.append({'complication': comp, 'transporter': gene,
                     'alias': TRANS_ALIAS.get(gene, gene),
                     'degree': m['degree'], 'betweenness': m['betweenness'],
                     'closeness': m['closeness'], 'eigenvector': m['eigenvector'],
                     'hub_score': m['hub_score'], 'n_neighbors': m['n_neighbors']})
conn_df = pd.DataFrame(rows)
conn_df.to_csv(os.path.join(OUTDIR, 'transporter_connectivity_all.csv'), index=False)

# Stats text
stats_lines = ['PHASE 6 - PPI NETWORK STATISTICS', '='*60]
for comp in COMPS:
    G  = graphs.get(comp, nx.Graph())
    tc = trans_conn.get(comp, {})
    df = hub_tables.get(comp, pd.DataFrame())
    stats_lines.append(f'\n-- {comp} --')
    if G.number_of_nodes() == 0:
        stats_lines.append('  No network')
        continue
    dens   = nx.density(G)
    avg_d  = sum(dict(G.degree()).values()) / G.number_of_nodes()
    avg_cc = nx.average_clustering(G)
    try:
        avg_sp = nx.average_shortest_path_length(G)
        avg_sp_str = f'{avg_sp:.2f}'
    except:
        avg_sp_str = 'N/A'
    stats_lines += [
        f'  Nodes (LCC):         {G.number_of_nodes()}',
        f'  Edges (LCC):         {G.number_of_edges()}',
        f'  Network density:     {dens:.4f}',
        f'  Avg degree:          {avg_d:.2f}',
        f'  Avg clustering coef: {avg_cc:.4f}',
        f'  Avg shortest path:   {avg_sp_str}',
        f'  Top 10 hub genes:',
    ]
    if not df.empty:
        for _, row in df.head(10).iterrows():
            flag = ' [TRANSPORTER]' if row['is_transporter'] else ''
            stats_lines.append(
                f"    {row['gene']:12s}  deg={row['degree']:4d}  "
                f"btw={row['betweenness']:.5f}  eig={row['eigenvector']:.5f}{flag}")
    stats_lines.append('  Transporter connectivity:')
    for gene, m in sorted(tc.items(), key=lambda x: -x[1]['degree']):
        alias = TRANS_ALIAS.get(gene, gene)
        stats_lines.append(
            f"    {alias:8s} ({gene:10s})  deg={m['degree']:4d}  "
            f"btw={m['betweenness']:.5f}  clo={m['closeness']:.5f}  eig={m['eigenvector']:.5f}")

stat_path = os.path.join(OUTDIR, 'ppi_network_stats.txt')
with open(stat_path, 'w') as f:
    f.write('\n'.join(stats_lines))
print('\n'.join(stats_lines))


# ═══════════════════════════════════════════════════════════════════════════
# 5. Per-complication network plots
# ═══════════════════════════════════════════════════════════════════════════
def plot_network(G, comp, hub_df, tc, outpath, max_nodes=150):
    if G.number_of_nodes() == 0:
        return
    if G.number_of_nodes() > max_nodes:
        keep = set(hub_df.head(max_nodes - len(tc)).gene.tolist()) | set(tc.keys())
        G    = G.subgraph(keep).copy()

    fig, ax = plt.subplots(figsize=(14, 11))
    fig.patch.set_facecolor('#0D0D0D')
    ax.set_facecolor('#0D0D0D')

    pos   = nx.spring_layout(G, seed=42, k=0.6, iterations=80)
    deg   = dict(G.degree())
    max_d = max(deg.values()) if deg else 1
    sizes = [max(80, 1400 * (deg[n] / max_d) ** 0.7) for n in G.nodes()]

    top10 = set(hub_df.head(10)['gene'].tolist()) if not hub_df.empty else set()
    trans_set = set(tc.keys())
    colors = ['#FF4444' if n in trans_set
              else '#FFA500' if n in top10
              else '#4A90D9' for n in G.nodes()]
    edge_w = [G[u][v].get('weight', 400) for u, v in G.edges()]
    max_ew = max(edge_w) if edge_w else 1

    for (u, v), w in zip(G.edges(), edge_w):
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color='#AAAAAA', alpha=0.1 + 0.5*(w/max_ew), linewidth=0.6, zorder=1)

    ec = ['white' if n in trans_set else 'none' for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes, node_color=colors,
                           alpha=0.92, linewidths=0.8, edgecolors=ec)
    labels = {n: TRANS_ALIAS.get(n, n) if n in trans_set else n
              for n in G.nodes() if n in trans_set or n in top10}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax,
                            font_size=7.5, font_color='white', font_weight='bold')

    ax.set_title(f'{comp} — PPI Network   '
                 f'({G.number_of_nodes()} nodes · {G.number_of_edges()} edges)',
                 color='white', fontsize=14, fontweight='bold', pad=12)
    ax.axis('off')
    legend_els = [
        Line2D([0],[0], marker='o', color='w', markerfacecolor='#FF4444',
               markersize=11, label='Target transporter', markeredgecolor='white'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor='#FFA500',
               markersize=11, label='Top-10 hub gene'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor='#4A90D9',
               markersize=8, label='Other DEG'),
    ]
    ax.legend(handles=legend_els, loc='lower left', framealpha=0.35,
              labelcolor='white', facecolor='#1A1A1A', edgecolor='gray', fontsize=10)
    plt.tight_layout()
    plt.savefig(outpath, dpi=180, bbox_inches='tight', facecolor='#0D0D0D')
    plt.close()

print("\nGenerating per-complication network plots ...")
for comp in COMPS:
    G  = graphs.get(comp, nx.Graph())
    df = hub_tables.get(comp, pd.DataFrame())
    tc = trans_conn.get(comp, {})
    if G.number_of_nodes() == 0:
        continue
    outpath = os.path.join(OUTDIR, f'{comp}_network.png')
    plot_network(G, comp, df, tc, outpath)
    print(f"  {comp}: saved")


# ═══════════════════════════════════════════════════════════════════════════
# 6. Figure 8 — Overview panel
# ═══════════════════════════════════════════════════════════════════════════
print("\nGenerating Figure 8 ...")
fig = plt.figure(figsize=(20, 16))
fig.patch.set_facecolor('#0F0F0F')
gs  = GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.45,
               left=0.06, right=0.97, top=0.93, bottom=0.06)

# Panels A-E: degree rank curves per complication
for ci, comp in enumerate(COMPS):
    row, col = divmod(ci, 3)
    ax = fig.add_subplot(gs[row, col])
    ax.set_facecolor('#1A1A1A')
    G   = graphs.get(comp, nx.Graph())
    tc  = trans_conn.get(comp, {})
    hex_c = COMP_COLORS.get(comp, '#888888')

    if G.number_of_nodes() == 0:
        ax.text(0.5, 0.5, 'No network', ha='center', va='center',
                color='gray', fontsize=12, transform=ax.transAxes)
        ax.set_title(comp, color='white', fontweight='bold')
        ax.axis('off')
        continue

    deg_sorted = sorted([d for _, d in G.degree()], reverse=True)
    ax.plot(range(len(deg_sorted)), deg_sorted, color=hex_c, linewidth=2.5)
    ax.fill_between(range(len(deg_sorted)), deg_sorted, alpha=0.2, color=hex_c)

    ranked = sorted(G.degree(), key=lambda x: -x[1])
    for gene, m in tc.items():
        for ri, (n, d) in enumerate(ranked):
            if n == gene:
                ax.axvline(ri, color='#FF4444', linewidth=1.2, linestyle='--', alpha=0.8)
                ax.text(ri + 0.5, d + 0.5, TRANS_ALIAS.get(gene, gene),
                        color='#FF4444', fontsize=6, ha='left', va='bottom', rotation=65)
                break

    ax.set_xlabel('Node rank', color='#AAAAAA', fontsize=9)
    ax.set_ylabel('Degree', color='#AAAAAA', fontsize=9)
    ax.set_title(f'{comp}  ({G.number_of_nodes()}N · {G.number_of_edges()}E)',
                 color='white', fontweight='bold', fontsize=11)
    ax.tick_params(colors='#AAAAAA', labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor('#444444')

# Panel F: Transporter degree heatmap
ax_hm = fig.add_subplot(gs[1:, 2])
ax_hm.set_facecolor('#1A1A1A')

trans_aliases = [TRANS_ALIAS[t] for t in TRANSPORTERS]
heat = np.full((len(TRANSPORTERS), len(COMPS)), np.nan)
for ci, comp in enumerate(COMPS):
    for ti, gene in enumerate(TRANSPORTERS):
        tc = trans_conn.get(comp, {})
        if gene in tc:
            heat[ti, ci] = tc[gene]['degree']

col_max = np.nanmax(heat, axis=0)
col_max[col_max == 0] = 1
heat_norm = heat / col_max

im = ax_hm.imshow(heat_norm, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
ax_hm.set_xticks(range(len(COMPS)))
ax_hm.set_xticklabels(COMPS, color='white', fontsize=10, fontweight='bold')
ax_hm.set_yticks(range(len(TRANSPORTERS)))
ax_hm.set_yticklabels(trans_aliases, color='white', fontsize=9)
ax_hm.set_title('Transporter Network Degree\n(column-normalised)', color='white',
                fontsize=10, fontweight='bold')
for ti in range(len(TRANSPORTERS)):
    for ci in range(len(COMPS)):
        val = heat[ti, ci]
        if not np.isnan(val):
            txt_col = 'black' if heat_norm[ti, ci] > 0.55 else 'white'
            ax_hm.text(ci, ti, str(int(val)), ha='center', va='center',
                       fontsize=8, color=txt_col, fontweight='bold')

cb = plt.colorbar(im, ax=ax_hm, fraction=0.04, pad=0.02)
cb.ax.tick_params(colors='white', labelsize=8)
cb.set_label('Relative degree', color='white', fontsize=9)

fig.suptitle('Figure 8 — PPI Network Analysis of Ten Transporters Across Five Diabetic Complications',
             color='white', fontsize=14, fontweight='bold', y=0.97)

for fmt in ['png', 'pdf']:
    fig.savefig(os.path.join(OUTDIR, f'Figure8_PPI_Overview.{fmt}'),
                dpi=200, bbox_inches='tight', facecolor='#0F0F0F')
plt.close()
print("  Figure 8 saved (PNG + PDF)")


# ═══════════════════════════════════════════════════════════════════════════
# 7. Save results pickle
# ═══════════════════════════════════════════════════════════════════════════
results = {
    'graphs':     graphs,
    'hub_tables': hub_tables,
    'trans_conn': trans_conn,
    'ppi_edges':  ppi_edges,
    'stats_text': '\n'.join(stats_lines),
}
with open(os.path.join(DATA, '07_ppi_results.pkl'), 'wb') as f:
    pickle.dump(results, f)

print(f"\nAll outputs in: {OUTDIR}")
print("Results pickle: ~/pan_complication_analysi/data/07_ppi_results.pkl")
print("\n*** PHASE 6 COMPLETE ***")
print("Paste the contents of ppi_network_stats.txt to Claude.")
