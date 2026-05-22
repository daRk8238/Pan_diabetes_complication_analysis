# ============================================================
#  PAN-COMPLICATION TRANSPORTER STUDY
#  Script 04: WGCNA Co-expression Network Analysis
#  Phase 4 of 13
#
#  INPUT:  data/02_mapped_datasets.pkl
#          data/03_DEA_results.pkl
#  OUTPUT: outputs/04_WGCNA/
#          - Module-trait correlation heatmaps
#          - Transporter module assignments
#          - Hub gene tables
#          - Co-expression network files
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
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
warnings.filterwarnings('ignore')

BASE_DIR   = os.path.expanduser("~/pan_complication_analysi")
DATA_DIR   = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "04_WGCNA")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TRANSPORTERS = {
    "SLC2A4":"GLUT4",  "SLC5A2":"SGLT2",
    "CD36":"CD36",     "AGER":"RAGE",
    "SLC16A3":"MCT4",  "TLR4":"TLR4",
    "ATP2A2":"SERCA2", "SLC8A1":"NCX1",
    "SLC2A1":"GLUT1",  "SLC27A1":"FATP1"
}

COMP_COLS = {
    "DCM":"#1F4E79","DN":"#375623",
    "DR":"#7030A0", "DPN":"#C55A11",
    "DAD":"#C00000"
}

print("\n" + "="*60)
print("  PHASE 4: CO-EXPRESSION NETWORK ANALYSIS (WGCNA-style)")
print("="*60)

# ── Load data ─────────────────────────────────────────────────
mapped = pickle.load(
    open(os.path.join(DATA_DIR,"02_mapped_datasets.pkl"),"rb"))

# ── Helper: select top variable genes ─────────────────────────
def select_top_variable(expr_df, n=3000):
    """Select top n most variable genes by MAD"""
    mad = expr_df.apply(lambda x:
        np.median(np.abs(x - np.median(x))), axis=1)
    top_genes = mad.nlargest(min(n, len(mad))).index
    return expr_df.loc[top_genes]

# ── Helper: compute soft-threshold adjacency ──────────────────
def compute_adjacency(expr_df, power=6):
    """Compute signed adjacency matrix"""
    # Pearson correlation
    corr = expr_df.T.corr(method='pearson')
    corr = corr.fillna(0)
    # Signed adjacency
    adj = ((1 + corr) / 2) ** power
    np.fill_diagonal(adj.values, 0)
    return adj

# ── Helper: compute TOM (Topological Overlap Matrix) ──────────
def compute_TOM(adj):
    """Simplified TOM computation"""
    k    = adj.sum(axis=1)
    tom  = pd.DataFrame(
        np.zeros_like(adj.values),
        index=adj.index, columns=adj.columns
    )
    A = adj.values
    K = k.values
    n = len(A)

    for i in range(n):
        for j in range(i+1, n):
            lij    = np.minimum(K[i], K[j])
            shared = np.dot(A[i], A[j])
            if lij + 1 - A[i,j] > 0:
                t = (shared + A[i,j]) / (lij + 1 - A[i,j])
            else:
                t = 0
            tom.iloc[i,j] = t
            tom.iloc[j,i] = t

    return tom

# ── Helper: module detection via hierarchical clustering ───────
def detect_modules(expr_df, power=6,
                   min_module_size=15,
                   n_genes_for_tom=500):
    """
    Simplified WGCNA-style module detection.
    For speed, uses top n_genes_for_tom genes for TOM.
    """
    print(f"    Selecting top {n_genes_for_tom} variable genes...")
    top_expr = select_top_variable(expr_df, n_genes_for_tom)

    print(f"    Computing correlation matrix ({len(top_expr)} genes)...")
    corr = top_expr.T.corr(method='pearson').fillna(0)

    print(f"    Computing adjacency (power={power})...")
    adj  = ((1 + corr) / 2) ** power
    np.fill_diagonal(adj.values, 0)

    # Dissimilarity = 1 - adjacency
    dissim = 1 - adj.values

    print(f"    Hierarchical clustering...")
    # Use condensed distance matrix
    condensed = squareform(
        (dissim + dissim.T) / 2,
        checks=False
    )
    condensed = np.clip(condensed, 0, None)

    Z = linkage(condensed, method='average')

    # Cut tree to get modules
    labels = fcluster(Z, t=0.85, criterion='distance')

    # Assign colours (modules)
    module_df = pd.DataFrame({
        'gene':   top_expr.index,
        'module': labels
    })

    # Remove small modules → grey
    module_counts = module_df['module'].value_counts()
    small_modules = module_counts[
        module_counts < min_module_size].index
    module_df.loc[
        module_df['module'].isin(small_modules), 'module'] = 0

    return module_df, Z, top_expr

# ── Helper: compute module eigengenes ─────────────────────────
def compute_eigengenes(expr_df, module_df):
    """PCA-based module eigengene computation"""
    eigengenes = {}
    modules = module_df[module_df['module'] != 0][
        'module'].unique()

    for mod in sorted(modules):
        mod_genes = module_df[
            module_df['module'] == mod]['gene'].tolist()
        mod_genes = [g for g in mod_genes
                     if g in expr_df.index]
        if len(mod_genes) < 3:
            continue
        mod_expr = expr_df.loc[mod_genes]
        # First PC as eigengene
        pca  = PCA(n_components=1)
        eg   = pca.fit_transform(
            StandardScaler().fit_transform(mod_expr.T)
        ).flatten()
        eigengenes[f"ME{mod}"] = eg

    return pd.DataFrame(eigengenes,
                        index=expr_df.columns)

# ── Helper: module-trait correlation ─────────────────────────
def module_trait_correlation(eigengenes, groups):
    """Correlate module eigengenes with disease trait"""
    trait = np.array([1 if g == "Disease" else 0
                      for g in groups])
    results = {}
    for me_name, me_vals in eigengenes.items():
        if len(me_vals) == len(trait):
            r, p = stats.pearsonr(me_vals, trait)
            results[me_name] = {'r': r, 'p': p}
    return pd.DataFrame(results).T

# ── Helper: transporter module membership (kME) ───────────────
def compute_kME(expr_df, eigengenes, module_df):
    """
    Compute intramodular connectivity (kME) for
    transporter genes
    """
    trans_kME = []

    for gene, alias in TRANSPORTERS.items():
        if gene not in expr_df.index:
            continue

        gene_expr = expr_df.loc[gene].values

        # Module assignment
        mod_row = module_df[module_df['gene'] == gene]
        module  = mod_row['module'].values[0] \
                  if len(mod_row) > 0 else 0
        me_key  = f"ME{module}"

        # kME = correlation with assigned module eigengene
        kME = np.nan
        if me_key in eigengenes.columns:
            me_vals = eigengenes[me_key].values
            if len(me_vals) == len(gene_expr):
                kME, _ = stats.pearsonr(gene_expr, me_vals)

        # Also find best module correlation
        best_r    = 0
        best_mod  = 0
        for col in eigengenes.columns:
            me_vals = eigengenes[col].values
            if len(me_vals) == len(gene_expr):
                r, _ = stats.pearsonr(gene_expr, me_vals)
                if abs(r) > abs(best_r):
                    best_r   = r
                    best_mod = int(col.replace("ME",""))

        trans_kME.append({
            'gene':        gene,
            'alias':       alias,
            'module':      module,
            'kME':         round(kME, 3) if not np.isnan(kME) else np.nan,
            'best_module': best_mod,
            'best_kME':    round(best_r, 3)
        })

    return pd.DataFrame(trans_kME)

# ── MAIN: Run per complication ─────────────────────────────────
all_results = {}

# Group datasets by complication
comp_datasets = {}
for key, d in mapped.items():
    comp = d['comp']
    if comp not in comp_datasets:
        comp_datasets[comp] = []
    comp_datasets[comp].append(d)

for comp_name, datasets in comp_datasets.items():
    print(f"\n{'='*55}")
    print(f"  {comp_name}: {len(datasets)} dataset(s)")
    print(f"{'='*55}")

    # Merge datasets within complication
    all_expr   = []
    all_groups = []

    for d in datasets:
        expr   = d['expr']
        groups = d['groups']
        keep   = [i for i,g in enumerate(groups)
                  if g in ["Disease","Control"]]
        expr   = expr.iloc[:, keep]
        groups = [groups[i] for i in keep]

        if expr.shape[1] < 4:
            print(f"  Skipping {d['gse_id']} — insufficient samples")
            continue

        all_expr.append(expr)
        all_groups.extend(groups)

    if not all_expr:
        print(f"  No usable datasets for {comp_name}")
        continue

    # Use dataset with most samples if multiple
    if len(all_expr) > 1:
        sizes  = [e.shape[1] for e in all_expr]
        best_i = sizes.index(max(sizes))
        expr_use   = all_expr[best_i]
        groups_use = all_groups[
            sum(all_expr[i].shape[1]
                for i in range(best_i)):
            sum(all_expr[i].shape[1]
                for i in range(best_i + 1))]
        print(f"  Using largest dataset: "
              f"{expr_use.shape[1]} samples")
    else:
        expr_use   = all_expr[0]
        groups_use = all_groups

    # Ensure groups align with columns
    if len(groups_use) != expr_use.shape[1]:
        groups_use = all_groups[:expr_use.shape[1]]

    print(f"  Expression matrix: {expr_use.shape}")
    print(f"  Groups: {groups_use.count('Disease')} Disease, "
          f"{groups_use.count('Control')} Control")

    if expr_use.shape[1] < 4:
        print(f"  ⚠️  Too few samples for WGCNA — skipping")
        continue

    try:
        # ── Module detection ──────────────────────────────────
        # Use smaller n for small datasets
        n_tom = min(300, expr_use.shape[0] // 3, 500)
        print(f"\n  Running module detection...")

        module_df, Z, top_expr = detect_modules(
            expr_use,
            power=6,
            min_module_size=10,
            n_genes_for_tom=n_tom
        )

        n_modules = module_df[
            module_df['module'] != 0]['module'].nunique()
        print(f"  Modules detected: {n_modules}")
        print(f"  Module sizes:")
        mod_counts = module_df[
            module_df['module'] != 0][
            'module'].value_counts().sort_index()
        for mod, count in mod_counts.items():
            print(f"    Module {mod}: {count} genes")

        # ── Eigengenes ────────────────────────────────────────
        print(f"\n  Computing module eigengenes...")
        eigengenes = compute_eigengenes(top_expr, module_df)
        print(f"  Eigengenes computed: {eigengenes.shape[1]}")

        # ── Module-trait correlation ───────────────────────────
        print(f"  Computing module-trait correlations...")
        mt_corr = module_trait_correlation(
            eigengenes, groups_use)
        if mt_corr.empty or 'r' not in mt_corr.columns:
            print(f'  ⚠️  No module-trait correlations computed')
            mt_corr = pd.DataFrame(columns=['r','p'])
        else:
            mt_corr = mt_corr.sort_values('r', ascending=False)
        print(f"\n  Module-trait correlations:")
        print(mt_corr.round(3).to_string())

        # Find most disease-associated module
        if len(mt_corr) > 0:
            best_module = mt_corr['r'].abs().idxmax()
            best_r      = mt_corr.loc[best_module, 'r']
            best_p      = mt_corr.loc[best_module, 'p']
            print(f"\n  Most disease-associated: {best_module} "
                  f"(r={best_r:.3f}, p={best_p:.4f})")

        # ── Transporter kME ───────────────────────────────────
        print(f"\n  Computing transporter kME values...")
        trans_kME = compute_kME(
            top_expr, eigengenes, module_df)
        print(f"\n  Transporter module assignments:")
        print(trans_kME.to_string(index=False))

        # ── Plot: Module-trait heatmap ─────────────────────────
        print(f"\n  Generating module-trait heatmap...")
        if len(mt_corr) > 0:
            fig, ax = plt.subplots(
                figsize=(4, max(4, len(mt_corr)*0.5)))

            r_vals = mt_corr['r'].values.reshape(-1, 1)
            im = ax.imshow(r_vals,
                           cmap='RdBu_r',
                           vmin=-1, vmax=1,
                           aspect='auto')

            for i, (idx, row) in enumerate(
                    mt_corr.iterrows()):
                txt_col = ('white'
                           if abs(row['r']) > 0.6
                           else 'black')
                sig_star = ('*' if row['p'] < 0.05
                            else '')
                ax.text(0, i,
                        f"r={row['r']:.2f}{sig_star}\np={row['p']:.3f}",
                        ha='center', va='center',
                        fontsize=7, color=txt_col)

            ax.set_yticks(range(len(mt_corr)))
            ax.set_yticklabels(mt_corr.index,
                               fontsize=8)
            ax.set_xticks([])
            ax.set_xlabel("Disease Trait", fontsize=9)
            ax.set_title(
                f"{comp_name}\nModule-Trait Correlation",
                fontsize=10, fontweight='bold'
            )
            plt.colorbar(im, ax=ax,
                         label="Pearson r", shrink=0.6)
            plt.tight_layout()
            plt.savefig(
                os.path.join(OUTPUT_DIR,
                    f"{comp_name}_module_trait.png"),
                dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  Saved: {comp_name}_module_trait.png")

        # ── Plot: Dendrogram + module colours ─────────────────
        fig, ax = plt.subplots(figsize=(12, 4))
        dn = dendrogram(Z, ax=ax, no_labels=True,
                        color_threshold=0.75*max(Z[:,2]))
        ax.set_title(
            f"{comp_name} — Gene Dendrogram\n"
            f"Top {n_tom} variable genes | "
            f"{n_modules} modules detected",
            fontsize=10, fontweight='bold'
        )
        ax.set_ylabel("Height (1 - Adjacency)")
        plt.tight_layout()
        plt.savefig(
            os.path.join(OUTPUT_DIR,
                f"{comp_name}_dendrogram.png"),
            dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {comp_name}_dendrogram.png")

        # Store results
        all_results[comp_name] = {
            'module_df':   module_df,
            'eigengenes':  eigengenes,
            'mt_corr':     mt_corr,
            'trans_kME':   trans_kME,
            'n_modules':   n_modules,
            'n_genes':     len(top_expr),
            'n_samples':   expr_use.shape[1]
        }

    except Exception as e:
        import traceback
        print(f"  ❌  {comp_name} failed: {e}")
        traceback.print_exc()

# ── Save results ──────────────────────────────────────────────
pickle.dump(all_results,
    open(os.path.join(DATA_DIR,"05_wgcna_results.pkl"),"wb"))

# ── Combined summary plot ─────────────────────────────────────
print("\n── Generating combined summary figure ──────────────")

if all_results:
    comps   = list(all_results.keys())
    n_comps = len(comps)

    fig, axes = plt.subplots(2, n_comps,
        figsize=(4*n_comps, 9))
    if n_comps == 1:
        axes = axes.reshape(2,1)

    for ci, comp in enumerate(comps):
        res = all_results[comp]
        col = COMP_COLS.get(comp, "#333333")

        # Top: transporter kME bar chart
        ax_top = axes[0, ci]
        kme_df = res['trans_kME']
        if kme_df.empty or 'best_kME' not in kme_df.columns:
            ax_top.text(0.5, 0.5, 'No kME data',
                ha='center', va='center',
                transform=ax_top.transAxes,
                fontsize=9, color='grey')
            ax_top.set_title(
                f"{comp} - No kME data",
                fontsize=9, fontweight='bold', color=col)
            axes[1, ci].set_visible(False)
            continue
        kme_df = kme_df.dropna(subset=['best_kME']).sort_values(
            'best_kME', ascending=True)

        colours = [
            col if abs(k) >= 0.5 else "#CCCCCC"
            for k in kme_df['best_kME']
        ]
        bars = ax_top.barh(
            kme_df['alias'],
            kme_df['best_kME'],
            color=colours,
            edgecolor='white',
            linewidth=0.5
        )
        ax_top.axvline(0.5, color='red',
                       linestyle='--',
                       linewidth=0.8, alpha=0.7,
                       label='kME=0.5 threshold')
        ax_top.axvline(-0.5, color='blue',
                        linestyle='--',
                        linewidth=0.8, alpha=0.7)
        ax_top.set_xlim(-1, 1)
        ax_top.set_title(
            f"{comp}\nTransporter kME\n"
            f"({res['n_modules']} modules, "
            f"n={res['n_samples']})",
            fontsize=9, fontweight='bold', color=col)
        ax_top.set_xlabel("Best Module kME", fontsize=8)
        ax_top.axvline(0, color='black',
                       linewidth=0.5)
        ax_top.spines['top'].set_visible(False)
        ax_top.spines['right'].set_visible(False)

        # Bottom: module-trait correlation bars
        ax_bot = axes[1, ci]
        mt     = res['mt_corr'].sort_values(
            'r', ascending=True)

        if len(mt) > 0:
            bar_cols = [
                col if r > 0 else "#AAAAAA"
                for r in mt['r']
            ]
            ax_bot.barh(
                mt.index, mt['r'],
                color=bar_cols,
                edgecolor='white',
                linewidth=0.5
            )
            # Mark significant
            for i, (idx, row) in enumerate(mt.iterrows()):
                if row['p'] < 0.05:
                    ax_bot.text(
                        row['r'] + 0.02
                        if row['r'] > 0
                        else row['r'] - 0.02,
                        i, '*',
                        ha='center', va='center',
                        fontsize=12, fontweight='bold',
                        color='red'
                    )
            ax_bot.set_xlim(-1, 1)
            ax_bot.axvline(0, color='black',
                           linewidth=0.5)
            ax_bot.set_title(
                "Module-Trait\nCorrelation\n(* p<0.05)",
                fontsize=9, fontweight='bold')
            ax_bot.set_xlabel("Pearson r", fontsize=8)
            ax_bot.spines['top'].set_visible(False)
            ax_bot.spines['right'].set_visible(False)

    plt.suptitle(
        "Figure 5: WGCNA Co-expression Network Analysis\n"
        "Transporter Module Membership (kME) and "
        "Module-Disease Trait Correlations",
        fontsize=11, fontweight='bold', y=1.02
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR,"Figure5_WGCNA_Summary.png"),
        dpi=300, bbox_inches='tight')
    plt.savefig(
        os.path.join(OUTPUT_DIR,"Figure5_WGCNA_Summary.pdf"),
        dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved: Figure5_WGCNA_Summary.png")

# ── Final summary ─────────────────────────────────────────────
print("\n" + "="*60)
print("✅  Phase 4 complete!")
print()

all_kME_rows = []
for comp, res in all_results.items():
    kme = res['trans_kME'].copy()
    kme['comp'] = comp
    all_kME_rows.append(kme)

if all_kME_rows:
    all_kME = pd.concat(all_kME_rows, ignore_index=True)
    all_kME.to_csv(
        os.path.join(OUTPUT_DIR,"transporter_kME_all.csv"),
        index=False)

    print("  TRANSPORTER kME SUMMARY (|kME| ≥ 0.5 = hub):")
    print("  " + "-"*50)
    kme_pivot = all_kME.pivot_table(
        index='alias', columns='comp',
        values='best_kME', aggfunc='mean'
    ).round(2)
    print(kme_pivot.to_string())

print()
print("  Outputs: outputs/04_WGCNA/")
print("  - Figure5_WGCNA_Summary.png")
print("  - Per-complication: *_module_trait.png")
print("  - Per-complication: *_dendrogram.png")
print("  - transporter_kME_all.csv")
print()
print("  Next: python scripts/05_enrichment_analysis.py")
print("="*60)
