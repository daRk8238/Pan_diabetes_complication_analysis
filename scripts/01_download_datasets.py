import requests, gzip, shutil, os, pickle, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import GEOparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

BASE_DIR   = os.path.expanduser("~/pan_complication_analysi")
DATA_DIR   = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "01_QC")
os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

TRANSPORTERS = {
    "SLC2A4":"GLUT4","SLC5A2":"SGLT2","CD36":"CD36",
    "AGER":"RAGE","SLC16A3":"MCT4","TLR4":"TLR4",
    "ATP2A2":"SERCA2","SLC8A1":"NCX1",
    "SLC2A1":"GLUT1","SLC27A1":"FATP1"
}

def get_group_char(gsm, disease_vals, control_vals, char_key="disease state"):
    """Assign group using characteristics metadata"""
    chars = gsm.metadata.get('characteristics_ch1', [])
    for c in chars:
        if char_key in c.lower():
            val = c.split(':', 1)[-1].strip().lower()
            if any(d.lower() in val for d in disease_vals):
                return "Disease"
            elif any(ct.lower() in val for ct in control_vals):
                return "Control"
    return "Unknown"

def get_group_title(title, disease_kw, control_kw,
                    exclude_kw=None):
    """Assign group using sample title"""
    t = str(title).lower()
    if exclude_kw and any(e.lower() in t for e in exclude_kw):
        return "Exclude"
    if any(d.lower() in t for d in disease_kw):
        return "Disease"
    if any(c.lower() in t for c in control_kw):
        return "Control"
    return "Unknown"

def assign_all_groups(gse, info):
    """Route to correct group assignment method"""
    groups = []
    method = info.get("method","title")
    titles = [gsm.metadata.get('title',[''])[0]
              for gsm in gse.gsms.values()]

    if method == "char":
        for gsm in gse.gsms.values():
            groups.append(get_group_char(
                gsm,
                info["disease_kw"],
                info["control_kw"],
                info.get("char_key","disease state")
            ))
    else:
        for title in titles:
            groups.append(get_group_title(
                title,
                info["disease_kw"],
                info["control_kw"],
                info.get("exclude_kw", None)
            ))
    return groups, titles

# ── Dataset registry with corrected labels ────────────────────
DATASETS = {
    "DCM":[
        {"gse":"GSE123975","organism":"Mouse","tissue":"Heart",
         "method":"title",
         "disease_kw":["con_stz"],
         "control_kw":["con_veh"],
         "exclude_kw":["mg4h"]},
        {"gse":"GSE155377","organism":"Mouse","tissue":"Heart",
         "method":"title",
         "disease_kw":["diabetes mellitus"],
         "control_kw":["negative control"],
         "exclude_kw":["angiv"]},
        {"gse":"GSE21610","organism":"Human","tissue":"Heart",
         "method":"char",
         "char_key":"disease status",
         "disease_kw":["dcm","icm","ischemic","dilated"],
         "control_kw":["none"]},
        {"gse":"GSE183852","organism":"Human","tissue":"Heart",
         "method":"char",
         "char_key":"disease state",
         "disease_kw":["dilated cardiomyopathy"],
         "control_kw":["non-diseased"]},
    ],
    "DN":[
        {"gse":"GSE30528","organism":"Human","tissue":"Kidney",
         "method":"title",
         "disease_kw":["diabetic human kidney"],
         "control_kw":["control human kidney"]},
        {"gse":"GSE1009","organism":"Human","tissue":"Kidney_Glomerulus",
         "method":"title",
         "disease_kw":["diabetes"],
         "control_kw":["control"]},
        {"gse":"GSE111154","organism":"Human","tissue":"Kidney",
         "method":"title",
         "disease_kw":["edn"],
         "control_kw":["non-diabetic control"]},
        {"gse":"GSE104948","organism":"Human","tissue":"Kidney_biopsy",
         "method":"title",
         "disease_kw":["-dn"],
         "control_kw":["-ld_"]},
    ],
    "DR":[
        {"gse":"GSE94019","organism":"Mouse","tissue":"Retina",
         "method":"title",
         "disease_kw":["fibrovascular membrane"],
         "control_kw":["retinal endothelial cell"]},
        {"gse":"GSE60436","organism":"Human","tissue":"Retina",
         "method":"title",
         "disease_kw":["active fvms","fvm"],
         "control_kw":["retina_"]},
    ],
    "DPN":[
        {"gse":"GSE95849","organism":"Human","tissue":"Nerve",
         "method":"title",
         "disease_kw":["dpn"],
         "control_kw":["cn"],
         "exclude_kw":[]},
        {"gse":"GSE123853","organism":"Mouse","tissue":"Sciatic_Nerve",
         "method":"title",
         "disease_kw":["scn_dbdb"],
         "control_kw":["scn_cont"],
         "exclude_kw":["pio","drg","glom","cortex"]},
    ],
    "DAD":[
        {"gse":"GSE121487","organism":"Mouse","tissue":"Aorta",
         "method":"title",
         "disease_kw":["diabetic_aorta"],
         "control_kw":["healthy_aorta"],
         "exclude_kw":["muscle","shenqi","yangyinyiqi",
                       "huoxue","rosiglitazone","macroangiopathy"]},
        {"gse":"GSE57329","organism":"Mouse","tissue":"Aorta",
         "method":"title",
         "disease_kw":["wt_hfd_aorta"],
         "control_kw":["wt_chow_aorta"],
         "exclude_kw":["ko_","skm"]},
        {"gse":"GSE66280","organism":"Human","tissue":"VSMC",
         "method":"title",
         "disease_kw":["4.5g/l glucose"],
         "control_kw":["0.3g/l glucose"]},
    ]
}

def download_soft_https(gse_id, destdir):
    prefix    = gse_id[:-3] + "nnn"
    url       = (f"https://ftp.ncbi.nlm.nih.gov/geo/series/"
                 f"{prefix}/{gse_id}/soft/{gse_id}_family.soft.gz")
    local_gz  = os.path.join(destdir, f"{gse_id}_family.soft.gz")
    local_soft= os.path.join(destdir, f"{gse_id}_family.soft")
    if os.path.exists(local_soft):
        print(f"    Cached: {gse_id}")
        return local_soft
    print(f"    HTTPS: {url}")
    r = requests.get(url, stream=True, timeout=180)
    r.raise_for_status()
    with open(local_gz,'wb') as f:
        for chunk in r.iter_content(chunk_size=65536):
            f.write(chunk)
    with gzip.open(local_gz,'rb') as f_in:
        with open(local_soft,'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
    os.remove(local_gz)
    return local_soft

def plot_qc(expr_df, groups, gse_id, comp, save_dir):
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"{gse_id} | {comp} - QC",
                     fontsize=12, fontweight='bold')
        col_map = {"Disease":"#C00000",
                   "Control":"#2E75B6",
                   "Unknown":"#888888"}
        axes[0].boxplot(expr_df.T.values, showfliers=False)
        axes[0].set_title("Expression Distribution")
        axes[0].set_xticks([])
        axes[0].set_ylabel("log2 Expression")
        try:
            scaled = StandardScaler().fit_transform(expr_df.T)
            pca    = PCA(n_components=2)
            coords = pca.fit_transform(scaled)
            var    = pca.explained_variance_ratio_ * 100
            for i, (x,y) in enumerate(coords):
                g = groups[i] if i < len(groups) else "Unknown"
                axes[1].scatter(x, y,
                    c=col_map.get(g,"#888888"), s=60, alpha=0.8)
            axes[1].set_xlabel(f"PC1 ({var[0]:.1f}%)")
            axes[1].set_ylabel(f"PC2 ({var[1]:.1f}%)")
            axes[1].set_title("PCA")
        except Exception as e:
            axes[1].text(0.5,0.5,f"PCA failed:\n{e}",
                ha='center',va='center',transform=axes[1].transAxes)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir,f"{gse_id}_QC.pdf"),dpi=300)
        plt.close()
        print(f"    QC saved: {gse_id}_QC.pdf")
    except Exception as e:
        print(f"    QC failed: {e}")

def extract_transporters(expr_df):
    found = {}
    idx_upper = [str(g).upper() for g in expr_df.index]
    for gene in TRANSPORTERS:
        if gene in expr_df.index:
            found[gene] = expr_df.loc[gene]
        elif gene.upper() in idx_upper:
            i = idx_upper.index(gene.upper())
            found[gene] = expr_df.iloc[i]
    print(f"    Transporters: {len(found)}/{len(TRANSPORTERS)}")
    return found

print("\n" + "="*60)
print("  PHASE 1: DATA ACQUISITION & QC")
print("  16 GEO datasets | 5 Diabetic Complications")
print("  Download: HTTPS | Groups: title + characteristics")
print("="*60)

all_results  = {}
summary_rows = []

for comp_name, dataset_list in DATASETS.items():
    print(f"\n── {comp_name} {'─'*40}")
    for info in dataset_list:
        gse_id = info["gse"]
        print(f"\n📥  {gse_id} ({comp_name} - {info['tissue']})...")
        try:
            soft_file = download_soft_https(gse_id, DATA_DIR)
            gse = GEOparse.get_GEO(filepath=soft_file, silent=True)

            pivot = gse.pivot_samples("VALUE")
            if pivot is None or pivot.empty:
                raise ValueError("Empty expression matrix")

            expr_df = pivot.copy()
            if expr_df.max().max() > 100:
                expr_df = np.log2(expr_df + 1)

            groups, titles = assign_all_groups(gse, info)

            # Remove excluded samples
            keep = [i for i,g in enumerate(groups)
                    if g != "Exclude"]
            expr_df = expr_df.iloc[:, keep]
            groups  = [groups[i] for i in keep]
            titles  = [titles[i] for i in keep]

            nd = groups.count("Disease")
            nc = groups.count("Control")
            nu = groups.count("Unknown")
            print(f"    Disease:{nd}  Control:{nc}  Unknown:{nu}")

            if nd < 2 or nc < 2:
                print(f"    ⚠️  Insufficient samples — skipping")
                raise ValueError(
                    f"Insufficient: {nd} disease, {nc} control")

            plot_qc(expr_df, groups, gse_id, comp_name, OUTPUT_DIR)
            trans = extract_transporters(expr_df)

            key = f"{comp_name}_{gse_id}"
            all_results[key] = {
                "gse_id":    gse_id,
                "comp":      comp_name,
                "tissue":    info["tissue"],
                "organism":  info["organism"],
                "expr":      expr_df,
                "groups":    groups,
                "titles":    titles,
                "transporter_expr": trans,
                "n_disease": nd,
                "n_control": nc,
                "n_genes":   len(expr_df),
                "n_samples": len(expr_df.columns)
            }
            summary_rows.append({
                "GSE":gse_id,"Complication":comp_name,
                "Tissue":info["tissue"],"Organism":info["organism"],
                "N_Disease":nd,"N_Control":nc,
                "N_Genes":len(expr_df),"Status":"✅ OK"
            })

        except Exception as e:
            print(f"  ❌  {str(e)[:80]}")
            summary_rows.append({
                "GSE":gse_id,"Complication":comp_name,
                "Tissue":info["tissue"],"Organism":info["organism"],
                "N_Disease":0,"N_Control":0,
                "N_Genes":0,"Status":f"❌ {str(e)[:60]}"
            })

with open(os.path.join(DATA_DIR,"01_all_datasets.pkl"),"wb") as f:
    pickle.dump(all_results, f)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(
    os.path.join(OUTPUT_DIR,"dataset_summary.csv"),index=False)

print("\n" + "="*60)
print(f"✅  Phase 1 complete!")
print(f"    Processed: {len(all_results)}/{len(summary_rows)} datasets")
print(f"    Summary: outputs/01_QC/dataset_summary.csv")
print(f"    Next: python scripts/02_differential_expression.py")
print("="*60)
print(summary_df.to_string(index=False))
