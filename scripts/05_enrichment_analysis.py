# ============================================================
#  PAN-COMPLICATION TRANSPORTER STUDY
#  Script 05: Functional Enrichment Analysis
#  Phase 5 of 13
#
#  INPUT:  data/03_DEA_results.pkl
#          data/02_mapped_datasets.pkl
#  OUTPUT: outputs/05_Enrichment/
#          - GO/KEGG enrichment per complication
#          - GSEA results
#          - Cross-complication bubble matrix
#          - Transporter pathway summary
# ============================================================

import pickle, os, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import gseapy as gp
from gseapy import barplot, dotplot
warnings.filterwarnings('ignore')

BASE_DIR   = os.path.expanduser("~/pan_complication_analysi")
DATA_DIR   = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "05_Enrichment")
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

COMP_ORDER = ["DCM","DN","DR","DPN","DAD"]

# Key pathways containing transporter genes
TRANSPORTER_PATHWAYS = [
    "Fatty acid metabolism",
    "Fatty acid transport",
    "PPAR signaling pathway",
    "Insulin signaling pathway",
    "Insulin resistance",
    "Diabetic cardiomyopathy",
    "AGE-RAGE signaling",
    "Toll-like receptor signaling",
    "NF-kappa B signaling",
    "Calcium signaling pathway",
    "Oxidative phosphorylation",
    "Reactive oxygen species",
    "Glycolysis / Gluconeogenesis",
    "TGF-beta signaling",
    "PI3K-Akt signaling",
    "MAPK signaling pathway",
    "Inflammatory mediator regulation",
    "Cardiac muscle contraction",
    "Diabetic nephropathy",
    "mTOR signaling pathway"
]

print("\n" + "="*60)
print("  PHASE 5: FUNCTIONAL ENRICHMENT ANALYSIS")
print("  GO | KEGG | GSEA")
print("="*60)

# ── Load DEA results ─────────────────────────────────────────
all_DEA = pickle.load(
    open(os.path.join(DATA_DIR,"03_DEA_results.pkl"),"rb"))

# ── Helper: run enrichment ───────────────────────────────────
def run_enrichment(gene_list, organism, comp, direction,
                   min_genes=5):
    """Run GO and KEGG enrichment via gseapy"""
    results = {}

    if len(gene_list) < min_genes:
        print(f"    ⚠️  Too few genes ({len(gene_list)}) "
              f"for enrichment")
        return results

    # Map organism
    org_map = {"Human":"human","Mouse":"mouse"}
    org = org_map.get(organism,"Human")

    # ── GO Biological Process ─────────────────────────────
    try:
        go_bp = gp.enrichr(
            gene_list   = gene_list,
            gene_sets   = [os.path.expanduser("~/pan_complication_analysi/genesets/GO_BP_2023.gmt")],
            organism    = org,
            outdir      = None,
            verbose     = False
        )
        if go_bp is not None and not go_bp.results.empty:
            res = go_bp.results
            res = res[res["Adjusted P-value"] < 0.05]
            res = res.sort_values("Adjusted P-value")
            results["GO_BP"] = res.head(20)
            print(f"    GO-BP: {len(results['GO_BP'])} "
                  f"significant terms")
        else:
            print(f"    GO-BP: no results")
    except Exception as e:
        print(f"    GO-BP failed: {e}")

    # ── KEGG Pathways ─────────────────────────────────────
    try:
        kegg = gp.enrichr(
            gene_list   = gene_list,
            gene_sets   = [os.path.expanduser("~/pan_complication_analysi/genesets/KEGG_2021_Human.gmt")],
            organism    = org,
            outdir      = None,
            verbose     = False
        )
        if kegg is not None and not kegg.results.empty:
            res = kegg.results
            res = res[res["Adjusted P-value"] < 0.05]
            res = res.sort_values("Adjusted P-value")
            results["KEGG"] = res.head(20)
            print(f"    KEGG: {len(results['KEGG'])} "
                  f"significant pathways")
        else:
            print(f"    KEGG: no results")
    except Exception as e:
        print(f"    KEGG failed: {e}")

    # ── Reactome ─────────────────────────────────────────
    try:
        reactome = gp.enrichr(
            gene_list   = gene_list,
            gene_sets   = [os.path.expanduser("~/pan_complication_analysi/genesets/Reactome_2022.gmt")],
            organism    = org,
            outdir      = None,
            verbose     = False
        )
        if (reactome is not None and
                not reactome.results.empty):
            res = reactome.results
            res = res[res["Adjusted P-value"] < 0.05]
            res = res.sort_values("Adjusted P-value")
            results["Reactome"] = res.head(20)
            print(f"    Reactome: "
                  f"{len(results['Reactome'])} "
                  f"significant terms")
        else:
            print(f"    Reactome: no results")
    except Exception as e:
        print(f"    Reactome failed: {e}")

    return results

# ── Helper: run GSEA preranked ────────────────────────────────
def run_gsea(dea_df, comp, organism):
    """Run GSEA preranked on full DEA results"""
    try:
        # Rank metric: sign(logFC) * -log10(pvalue)
        dea_ranked = dea_df.copy()
        dea_ranked["rank"] = (
            np.sign(dea_ranked["logFC"]) *
            -np.log10(dea_ranked["pvalue"].clip(lower=1e-300))
        )
        dea_ranked = dea_ranked.sort_values(
            "rank", ascending=False)
        dea_ranked = dea_ranked.drop_duplicates(
            subset=["gene"])

        rnk = dea_ranked[["gene","rank"]].set_index("gene")

        org = "Human" if organism == "Human" else "Mouse"

        gsea_res = gp.prerank(
            rnk            = rnk,
            gene_sets      = os.path.expanduser("~/pan_complication_analysi/genesets/KEGG_2021_Human.gmt"),
            outdir         = None,
            verbose        = False,
            permutation_num= 100,
            min_size       = 5,
            max_size       = 500,
            seed           = 42
        )

        if gsea_res is not None:
            res = gsea_res.res2d
            res = res[res["FDR q-val"] < 0.25]
            res = res.sort_values("NES", ascending=False)
            print(f"    GSEA: {len(res)} significant "
                  f"gene sets (FDR<0.25)")
            return res
        return None

    except Exception as e:
        print(f"    GSEA failed: {e}")
        return None

# ── Helper: enrichment dot plot ───────────────────────────────
def make_dotplot(enrich_df, title, save_path,
                 n_terms=15, col="#2E75B6"):
    """Generate enrichment dot plot"""
    if enrich_df is None or enrich_df.empty:
        return

    df = enrich_df.head(n_terms).copy()

    # Parse overlap ratio
    def parse_overlap(s):
        try:
            parts = str(s).split("/")
            return int(parts[0]) / int(parts[1])
        except Exception:
            return 0.0

    if "Overlap" in df.columns:
        df["ratio"] = df["Overlap"].apply(parse_overlap)
    else:
        df["ratio"] = 0.1

    # Shorten long term names
    df["Term_short"] = df["Term"].apply(
        lambda x: x[:55]+"…" if len(x)>55 else x)

    df = df.sort_values("Adjusted P-value", ascending=True)
    df["-log10p"] = -np.log10(
        df["Adjusted P-value"].clip(lower=1e-50))

    fig, ax = plt.subplots(
        figsize=(10, max(5, len(df)*0.45)))

    scatter = ax.scatter(
        df["-log10p"],
        range(len(df)),
        s   = df["ratio"] * 800 + 20,
        c   = df["-log10p"],
        cmap="RdBu_r",
        alpha=0.85,
        edgecolors="white",
        linewidths=0.5,
        zorder=3
    )

    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["Term_short"], fontsize=8)
    ax.set_xlabel("-log₁₀(Adjusted p-value)", fontsize=10)
    ax.set_title(title, fontsize=10,
                 fontweight='bold', pad=10)

    plt.colorbar(scatter, ax=ax,
                 label="-log₁₀(adj. p)", shrink=0.5)

    # Size legend
    sizes = [0.05, 0.1, 0.2, 0.3]
    for s in sizes:
        ax.scatter([], [], s=s*800+20,
                  c='grey', alpha=0.6,
                  label=f"Gene ratio={s:.2f}")
    ax.legend(fontsize=7, loc='lower right',
              title="Gene ratio", title_fontsize=7)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace(".png",".pdf"),
                dpi=300, bbox_inches='tight')
    plt.close()

# ── Main enrichment loop ──────────────────────────────────────
all_enrichment = {}
all_gsea       = {}

for key, dea in all_DEA.items():
    comp = dea['comp'].iloc[0]
    gse  = dea['gse_id'].iloc[0]
    print(f"\n{'='*55}")
    print(f"  {comp} — {gse}")
    print(f"{'='*55}")

    # Use human gene symbols (mouse already mapped to human)
    up_genes   = dea[dea['sig'] & (dea['direction']=='Up')
                    ]['gene'].tolist()
    down_genes = dea[dea['sig'] & (dea['direction']=='Down')
                    ]['gene'].tolist()
    all_sig    = dea[dea['sig']]['gene'].tolist()

    print(f"  DEGs: {len(up_genes)} up, "
          f"{len(down_genes)} down")

    comp_results = {}

    # Upregulated gene enrichment
    if len(up_genes) >= 5:
        print(f"\n  ── Upregulated genes enrichment ──")
        up_res = run_enrichment(
            up_genes, "Human", comp, "Up")
        comp_results['up'] = up_res

        # Dot plot for KEGG up
        if "KEGG" in up_res and not up_res["KEGG"].empty:
            make_dotplot(
                up_res["KEGG"],
                f"{comp} — Upregulated Genes: KEGG Pathways",
                os.path.join(OUTPUT_DIR,
                    f"{comp}_KEGG_Up.png")
            )
    else:
        print(f"  ⚠️  Insufficient upregulated genes "
              f"({len(up_genes)}) — skipping enrichment")
        comp_results['up'] = {}

    # Downregulated gene enrichment
    if len(down_genes) >= 5:
        print(f"\n  ── Downregulated genes enrichment ──")
        dn_res = run_enrichment(
            down_genes, "Human", comp, "Down")
        comp_results['down'] = dn_res

        if "KEGG" in dn_res and not dn_res["KEGG"].empty:
            make_dotplot(
                dn_res["KEGG"],
                f"{comp} — Downregulated Genes: KEGG Pathways",
                os.path.join(OUTPUT_DIR,
                    f"{comp}_KEGG_Down.png")
            )
    else:
        print(f"  ⚠️  Insufficient downregulated genes "
              f"({len(down_genes)}) — skipping")
        comp_results['down'] = {}

    # GSEA preranked
    print(f"\n  ── GSEA preranked ──")
    gsea_res = run_gsea(dea, comp, "Human")
    all_gsea[comp] = gsea_res

    if gsea_res is not None and not gsea_res.empty:
        # GSEA bar plot
        try:
            top_pos = gsea_res[gsea_res["NES"]>0].head(10)
            top_neg = gsea_res[gsea_res["NES"]<0].head(10)
            gsea_plot = pd.concat([top_pos,top_neg])

            if not gsea_plot.empty:
                fig, ax = plt.subplots(figsize=(10,7))
                colours = [
                    COMP_COLS.get(comp,"#2E75B6")
                    if n > 0 else "#AAAAAA"
                    for n in gsea_plot["NES"]
                ]
                # Shorten names
                names = [
                    t[:50]+"…" if len(t)>50 else t
                    for t in list(gsea_plot.index)
                ]
                ax.barh(
                    names,
                    gsea_plot["NES"],
                    color=colours,
                    edgecolor='white',
                    linewidth=0.5
                )
                ax.axvline(0, color='black', linewidth=0.8)
                ax.set_xlabel(
                    "Normalised Enrichment Score (NES)",
                    fontsize=10)
                ax.set_title(
                    f"{comp} — GSEA (KEGG)\n"
                    f"Top enriched gene sets (FDR<0.25)",
                    fontsize=10, fontweight='bold')
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                plt.savefig(
                    os.path.join(OUTPUT_DIR,
                        f"{comp}_GSEA.png"),
                    dpi=300, bbox_inches='tight')
                plt.close()
                print(f"  Saved: {comp}_GSEA.png")
        except Exception as e:
            print(f"  GSEA plot failed: {e}")

    all_enrichment[comp] = comp_results

# ── Cross-complication pathway bubble matrix ──────────────────
print("\n── Building cross-complication bubble matrix ────────")

# Collect all significant KEGG pathways across complications
pathway_comp_data = {}

for comp, results in all_enrichment.items():
    for direction in ['up', 'down']:
        if direction not in results:
            continue
        if "KEGG" not in results[direction]:
            continue
        kegg_df = results[direction]["KEGG"]
        if kegg_df is None or kegg_df.empty:
            continue
        for _, row in kegg_df.iterrows():
            term = row["Term"]
            if term not in pathway_comp_data:
                pathway_comp_data[term] = {}
            # Store NES-like score: neg log10 p * direction
            sign = 1 if direction=='up' else -1
            p    = row["Adjusted P-value"]
            score= sign * (-np.log10(max(p, 1e-50)))
            pathway_comp_data[term][comp] = score

if pathway_comp_data:
    # Keep pathways appearing in ≥ 2 complications
    multi_pathways = {
        k: v for k, v in pathway_comp_data.items()
        if len(v) >= 2
    }

    if multi_pathways:
        bubble_df = pd.DataFrame(multi_pathways).T
        bubble_df = bubble_df.reindex(
            columns=[c for c in COMP_ORDER
                     if c in bubble_df.columns])

        # Shorten pathway names
        bubble_df.index = [
            t[:50]+"…" if len(t)>50 else t
            for t in bubble_df.index
        ]

        fig, ax = plt.subplots(
            figsize=(max(8, len(bubble_df.columns)*2),
                     max(6, len(bubble_df)*0.5)))

        vmax = max(abs(bubble_df.values[
            ~np.isnan(bubble_df.values)]),
            default=5)
        vmax = max(vmax, 3)

        im = ax.imshow(
            bubble_df.values,
            cmap='RdBu_r',
            vmin=-vmax, vmax=vmax,
            aspect='auto'
        )

        for i in range(bubble_df.shape[0]):
            for j in range(bubble_df.shape[1]):
                val = bubble_df.values[i,j]
                if not np.isnan(val):
                    txt_col = ('white'
                               if abs(val) > vmax*0.6
                               else 'black')
                    ax.text(j, i,
                           f"{val:.1f}",
                           ha='center', va='center',
                           fontsize=7.5,
                           fontweight='bold',
                           color=txt_col)

        ax.set_xticks(range(len(bubble_df.columns)))
        ax.set_xticklabels(
            bubble_df.columns,
            fontsize=11, fontweight='bold')
        ax.set_yticks(range(len(bubble_df.index)))
        ax.set_yticklabels(
            bubble_df.index, fontsize=8)

        for tick, comp in zip(
                ax.get_xticklabels(),
                bubble_df.columns):
            tick.set_color(
                COMP_COLS.get(comp,'#000000'))

        cbar = plt.colorbar(im, ax=ax,
                            shrink=0.5, pad=0.02)
        cbar.set_label(
            "Signed -log₁₀(adj.p)\n"
            "(+ = upregulated, − = downregulated)",
            fontsize=8)
        ax.set_title(
            "Cross-Complication KEGG Pathway Enrichment\n"
            "Pathways significant in ≥ 2 complications",
            fontsize=10, fontweight='bold', pad=15)

        plt.tight_layout()
        plt.savefig(
            os.path.join(OUTPUT_DIR,
                "Figure6_CrossComplication_Pathways.png"),
            dpi=300, bbox_inches='tight')
        plt.savefig(
            os.path.join(OUTPUT_DIR,
                "Figure6_CrossComplication_Pathways.pdf"),
            dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: Figure6_CrossComplication_Pathways.png")
    else:
        print("  No pathways shared across ≥2 complications")
else:
    print("  No KEGG results available for bubble matrix")

# ── Transporter pathway detection ────────────────────────────
print("\n── Checking transporter-containing pathways ─────────")

trans_pathway_hits = {}
for comp, results in all_enrichment.items():
    hits = []
    for direction in ['up','down']:
        if direction not in results:
            continue
        for db, df in results[direction].items():
            if df is None or df.empty:
                continue
            # Check if any transporter appears in Genes column
            if "Genes" not in df.columns:
                continue
            for _, row in df.iterrows():
                genes_in_set = str(
                    row.get("Genes","")).split(";")
                trans_found = [
                    TRANSPORTERS[g]
                    for g in TRANSPORTERS
                    if g in genes_in_set
                ]
                if trans_found:
                    hits.append({
                        "pathway":   row["Term"],
                        "db":        db,
                        "direction": direction,
                        "transporters": ", ".join(trans_found),
                        "adj_p":     row["Adjusted P-value"]
                    })
    trans_pathway_hits[comp] = hits
    if hits:
        print(f"\n  {comp}: {len(hits)} pathways "
              f"containing target transporters")
        for h in hits[:5]:
            print(f"    [{h['direction'].upper()}] "
                  f"{h['pathway'][:50]} "
                  f"→ {h['transporters']}")

# ── Save all results ──────────────────────────────────────────
pickle.dump(
    {'enrichment': all_enrichment,
     'gsea':       all_gsea,
     'trans_hits': trans_pathway_hits},
    open(os.path.join(DATA_DIR,"06_enrichment_results.pkl"),
         "wb")
)

# ── Final summary ─────────────────────────────────────────────
print("\n" + "="*60)
print("✅  Phase 5 complete!")
print()
print("  ENRICHMENT SUMMARY:")
print("  " + "-"*50)

for comp in COMP_ORDER:
    if comp not in all_enrichment:
        continue
    results = all_enrichment[comp]
    n_kegg_up   = len(results.get('up',{}).get('KEGG',
                       pd.DataFrame()))
    n_kegg_down = len(results.get('down',{}).get('KEGG',
                       pd.DataFrame()))
    gsea_result = all_gsea.get(comp, None)
    n_gsea = len(gsea_result) if gsea_result is not None and not gsea_result.empty else 0
    print(f"  {comp}: KEGG ↑{n_kegg_up} ↓{n_kegg_down} "
          f"| GSEA {n_gsea} sets")

print()
print("  Outputs: outputs/05_Enrichment/")
print("  - *_KEGG_Up.png / *_KEGG_Down.png")
print("  - *_GSEA.png")
print("  - Figure6_CrossComplication_Pathways.png")
print()
print("  Next: python scripts/06_ppi_network.py")
print("="*60)
