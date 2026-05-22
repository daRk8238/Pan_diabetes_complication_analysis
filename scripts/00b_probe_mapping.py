# ============================================================
#  Script 00b: Probe ID to Gene Symbol Mapping
#  Maps all 12 datasets from probe IDs to gene symbols
#  Uses GEO platform annotation + mygene API
# ============================================================

import pickle, os, re
import pandas as pd
import numpy as np
import GEOparse
import mygene
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.expanduser("~/pan_complication_analysi")
DATA_DIR = os.path.join(BASE_DIR, "data")

mg = mygene.MyGeneInfo()

# ── Platform detection ────────────────────────────────────────
def detect_platform(index_vals):
    idx = str(index_vals[0])
    if idx.startswith('(+)E1A') or idx.startswith('A_'):
        return 'agilent'
    elif '_at' in idx or idx.startswith('AFFX'):
        return 'affymetrix'
    elif idx.startswith('ILMN_'):
        return 'illumina'
    elif idx.startswith('PH_hs_'):
        return 'agilent_custom'
    elif idx.startswith('28') and '_st' in idx:
        return 'affymetrix_hta'
    elif str(idx).isdigit() or (len(idx) > 5 and idx[:5].isdigit()):
        return 'numeric'
    else:
        return 'unknown'

# ── GEO platform annotation mapping ──────────────────────────
def get_platform_annotation(gse_id, soft_path):
    """Extract probe→gene mapping from GEO platform annotation"""
    try:
        gse = GEOparse.get_GEO(filepath=soft_path, silent=True)
        for gpl_id, gpl in gse.gpls.items():
            table = gpl.table
            if table.empty:
                continue
            # Find gene symbol column
            sym_cols = [c for c in table.columns
                       if any(kw in c.lower() for kw in
                              ['gene_symbol','gene symbol','symbol',
                               'gene_name','genesymbol','gene.symbol'])]
            id_cols  = [c for c in table.columns
                       if any(kw in c.lower() for kw in
                              ['id','probe','spot'])]
            if sym_cols:
                id_col  = id_cols[0]  if id_cols  else table.columns[0]
                sym_col = sym_cols[0]
                mapping = dict(zip(
                    table[id_col].astype(str),
                    table[sym_col].astype(str)
                ))
                # Clean mapping
                mapping = {k: v.split('///')[0].strip()
                          for k, v in mapping.items()
                          if v and v not in ['nan','---','N/A','']}
                print(f"    GPL annotation: {len(mapping)} probes mapped")
                return mapping
    except Exception as e:
        print(f"    GPL annotation failed: {e}")
    return {}

# ── mygene fallback mapping ───────────────────────────────────
def map_via_mygene(probe_ids, platform, organism):
    """Use mygene API to map probe IDs to gene symbols"""
    try:
        scope_map = {
            'affymetrix':     'reporter',
            'affymetrix_hta': 'reporter',
            'illumina':       'reporter',
            'agilent':        'reporter',
            'numeric':        'entrezgene',
        }
        species_map = {
            'Human': 'human',
            'Mouse': 'mouse'
        }
        scope   = scope_map.get(platform, 'reporter')
        species = species_map.get(organism, 'human')

        # Query in batches of 1000
        results = {}
        probe_list = list(probe_ids)
        batch_size = 1000

        for i in range(0, len(probe_list), batch_size):
            batch = probe_list[i:i+batch_size]
            out   = mg.querymany(
                batch,
                scopes=scope,
                fields='symbol',
                species=species,
                returnall=False,
                verbose=False
            )
            for r in out:
                if 'symbol' in r and 'query' in r:
                    results[str(r['query'])] = r['symbol']

        print(f"    mygene: {len(results)} probes mapped")
        return results

    except Exception as e:
        print(f"    mygene failed: {e}")
        return {}

# ── Main mapping function ─────────────────────────────────────
def map_probes_to_genes(expr_df, gse_id, organism,
                         soft_path=None):
    """Convert probe index to gene symbols"""
    index_vals = list(expr_df.index)
    platform   = detect_platform(index_vals)
    print(f"    Platform detected: {platform}")

    # Try GPL annotation first
    mapping = {}
    if soft_path and os.path.exists(soft_path):
        mapping = get_platform_annotation(gse_id, soft_path)

    # Fall back to mygene if GPL annotation insufficient
    if len(mapping) < 100:
        print(f"    Falling back to mygene API...")
        mapping = map_via_mygene(
            set(str(x) for x in index_vals),
            platform,
            organism
        )

    # Apply mapping to expression dataframe
    gene_symbols = [mapping.get(str(p), None) for p in index_vals]

    # Build mapped dataframe
    expr_df = expr_df.copy()
    expr_df['gene_symbol'] = gene_symbols

    # Keep only mapped rows
    expr_df = expr_df.dropna(subset=['gene_symbol'])
    expr_df = expr_df[expr_df['gene_symbol'] != '']
    expr_df = expr_df[~expr_df['gene_symbol'].isin(
        ['nan','---','N/A','None'])]

    # Collapse duplicates — keep highest mean expression
    expr_df['mean_expr'] = expr_df.drop(
        columns=['gene_symbol']).mean(axis=1)
    expr_df = expr_df.sort_values(
        'mean_expr', ascending=False)
    expr_df = expr_df.drop_duplicates(
        subset=['gene_symbol'], keep='first')
    expr_df = expr_df.drop(columns=['mean_expr'])
    expr_df = expr_df.set_index('gene_symbol')

    print(f"    Mapped: {len(expr_df)} unique genes")
    return expr_df

# ── Process all 12 datasets ───────────────────────────────────
print("\n" + "="*60)
print("  PROBE MAPPING: Probe IDs → Gene Symbols")
print("  12 datasets | 10 target transporters")
print("="*60)

data = pickle.load(
    open(os.path.join(DATA_DIR,"01_all_datasets.pkl"),"rb"))

TRANSPORTERS = {
    "SLC2A4":"GLUT4","SLC5A2":"SGLT2","CD36":"CD36",
    "AGER":"RAGE","SLC16A3":"MCT4","TLR4":"TLR4",
    "ATP2A2":"SERCA2","SLC8A1":"NCX1",
    "SLC2A1":"GLUT1","SLC27A1":"FATP1"
}

mapped_data    = {}
mapping_report = []

for key, d in data.items():
    gse_id   = d['gse_id']
    organism = d['organism']
    print(f"\n── {gse_id} ({d['comp']} | {organism}) ──")

    soft_path = os.path.join(
        DATA_DIR, f"{gse_id}_family.soft")

    try:
        expr_mapped = map_probes_to_genes(
            d['expr'], gse_id, organism, soft_path)

        # Find transporters in mapped data
        found_trans = {}
        for gene in TRANSPORTERS:
            if gene in expr_mapped.index:
                found_trans[gene] = expr_mapped.loc[gene]

        # Also check mouse gene equivalents
        mouse_map = {
            "Slc2a4":"SLC2A4","Slc5a2":"SLC5A2","Cd36":"CD36",
            "Ager":"AGER","Slc16a3":"SLC16A3","Tlr4":"TLR4",
            "Atp2a2":"ATP2A2","Slc8a1":"SLC8A1",
            "Slc2a1":"SLC2A1","Slc27a1":"SLC27A1"
        }
        if organism == "Mouse":
            for mouse_gene, human_gene in mouse_map.items():
                if (mouse_gene in expr_mapped.index and
                        human_gene not in found_trans):
                    found_trans[human_gene] = \
                        expr_mapped.loc[mouse_gene]

        print(f"    Transporters: {len(found_trans)}/10 found")
        if found_trans:
            print(f"    Found: {list(found_trans.keys())}")

        # Update dataset
        d_updated = d.copy()
        d_updated['expr']             = expr_mapped
        d_updated['transporter_expr'] = found_trans
        d_updated['n_genes']          = len(expr_mapped)
        mapped_data[key] = d_updated

        mapping_report.append({
            "GSE":         gse_id,
            "Comp":        d['comp'],
            "Genes_before":len(d['expr']),
            "Genes_after": len(expr_mapped),
            "Transporters":len(found_trans),
            "Status":      "✅ OK"
        })

    except Exception as e:
        print(f"    ❌ Failed: {e}")
        mapped_data[key] = d
        mapping_report.append({
            "GSE":         gse_id,
            "Comp":        d['comp'],
            "Genes_before":len(d['expr']),
            "Genes_after": 0,
            "Transporters":0,
            "Status":      f"❌ {str(e)[:50]}"
        })

# ── Save mapped data ──────────────────────────────────────────
pickle.dump(mapped_data,
    open(os.path.join(DATA_DIR,"02_mapped_datasets.pkl"),"wb"))

report_df = pd.DataFrame(mapping_report)
report_df.to_csv(
    os.path.join(DATA_DIR,"mapping_report.csv"), index=False)

print("\n" + "="*60)
print("✅  Probe mapping complete!")
print(f"    Datasets mapped: {len(mapped_data)}")
print()
print(report_df.to_string(index=False))
print("="*60)
print("\nNext: python scripts/02_differential_expression.py")
