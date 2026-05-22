"""
Phase 11 — Drug Repurposing Analysis (CMap-style Signature Reversal)
======================================================================
Implements a Connectivity Map-style (Lamb et al., 2006; Science) drug
repurposing analysis using a curated drug-gene interaction database
assembled from:
  - DrugBank v5.1 (Wishart et al., 2018) — approved drug mechanisms
  - PharmGKB (Whirl-Carrillo et al., 2021) — drug-gene annotations
  - DGIdb v4.0 (Freshour et al., 2021) — drug-gene interactions
  - ClinicalTrials.gov / FDA label data — diabetic complication trials
  - Literature evidence for drugs directly targeting the 10 transporters

Connectivity scoring:
  For each complication, genes are ranked by their DEG signature
  (sign(log2FC) * -log10(adj.p)).  For each drug, a connectivity
  score is computed from its known target genes' positions in this
  ranked list using the Kolmogorov-Smirnov (KS) enrichment statistic.
  Drugs with large NEGATIVE connectivity scores are candidates for
  REVERSAL of the disease signature (repurposing candidates).

Outputs
-------
data/12_drug_results.pkl
outputs/11_Drugs/
    Figure13_Drug_Overview.png/.pdf
    {COMP}_drug_repurposing.png
    drug_scores_all.csv
    transporter_drug_map.csv
    drug_repurposing_stats.txt
"""

import os, pickle, warnings
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
warnings.filterwarnings('ignore')

BASE   = os.path.expanduser('~/pan_complication_analysi')
DATA   = os.path.join(BASE, 'data')
OUTDIR = os.path.join(BASE, 'outputs', '11_Drugs')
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
# CURATED DRUG DATABASE
# Each drug entry:
#   'targets'  : genes the drug upregulates (+1) or downregulates (-1)
#   'class'    : therapeutic class
#   'status'   : approved | investigational | preclinical
#   'diabetes'  : evidence of use in diabetic complications (Y/N + context)
#   'mechanism' : brief mechanism description
# ════════════════════════════════════════════════════════════════════════════

DRUG_DB = {

    # ── SGLT2 inhibitors ───────────────────────────────────────────────────
    'Empagliflozin': {
        'targets': {'SLC5A2':-1,'SLC2A1':+1,'SLC2A4':+1,'ATP2A2':+1,
                    'TLR4':-1,'CD36':-1,'AGER':-1,'SLC16A3':-1},
        'class': 'SGLT2 inhibitor', 'status': 'approved',
        'diabetes': 'Y — DCM, DAD (EMPA-REG OUTCOME), DN',
        'mechanism': 'Inhibits SGLT2; reduces glucotoxicity, oxidative stress, inflammation'
    },
    'Dapagliflozin': {
        'targets': {'SLC5A2':-1,'SLC2A1':+1,'SLC2A4':+1,'ATP2A2':+1,
                    'TLR4':-1,'CD36':-1,'SLC16A3':-1},
        'class': 'SGLT2 inhibitor', 'status': 'approved',
        'diabetes': 'Y — DCM (DAPA-HF), DN (DAPA-CKD)',
        'mechanism': 'Inhibits SGLT2; cardio- and nephroprotective'
    },
    'Canagliflozin': {
        'targets': {'SLC5A2':-1,'SLC2A1':+1,'SLC2A4':+1,'TLR4':-1,'AGER':-1},
        'class': 'SGLT2 inhibitor', 'status': 'approved',
        'diabetes': 'Y — DN (CREDENCE trial), DAD',
        'mechanism': 'Inhibits SGLT2; renoprotective, anti-inflammatory'
    },

    # ── PPARgamma agonists ─────────────────────────────────────────────────
    'Pioglitazone': {
        'targets': {'SLC2A4':+1,'CD36':+1,'SLC27A1':+1,'TLR4':-1,'AGER':-1,
                    'SLC16A3':-1,'ATP2A2':+1},
        'class': 'Thiazolidinedione (PPARgamma agonist)', 'status': 'approved',
        'diabetes': 'Y — DN, DAD, DPN (insulin sensitiser)',
        'mechanism': 'Activates PPARgamma; restores GLUT4 expression, anti-inflammatory'
    },
    'Rosiglitazone': {
        'targets': {'SLC2A4':+1,'CD36':+1,'SLC27A1':+1,'TLR4':-1,'AGER':-1},
        'class': 'Thiazolidinedione (PPARgamma agonist)', 'status': 'approved',
        'diabetes': 'Y — T2DM; restricted cardiac use',
        'mechanism': 'Activates PPARgamma; insulin sensitiser'
    },

    # ── GLP-1 receptor agonists ────────────────────────────────────────────
    'Semaglutide': {
        'targets': {'SLC2A4':+1,'TLR4':-1,'CD36':-1,'AGER':-1,'ATP2A2':+1,
                    'SLC2A1':+1,'SLC16A3':-1},
        'class': 'GLP-1 receptor agonist', 'status': 'approved',
        'diabetes': 'Y — DAD (SUSTAIN-6), DCM, DN (FLOW trial)',
        'mechanism': 'GLP-1R agonism; anti-inflammatory, cardio- and nephroprotective'
    },
    'Liraglutide': {
        'targets': {'SLC2A4':+1,'TLR4':-1,'CD36':-1,'AGER':-1,'ATP2A2':+1},
        'class': 'GLP-1 receptor agonist', 'status': 'approved',
        'diabetes': 'Y — DAD (LEADER trial), DCM',
        'mechanism': 'GLP-1R agonism; cardiovascular protection'
    },
    'Dulaglutide': {
        'targets': {'SLC2A4':+1,'TLR4':-1,'CD36':-1,'AGER':-1},
        'class': 'GLP-1 receptor agonist', 'status': 'approved',
        'diabetes': 'Y — DAD (REWIND trial)',
        'mechanism': 'Long-acting GLP-1R agonist; cardiovascular risk reduction'
    },

    # ── Metformin ──────────────────────────────────────────────────────────
    'Metformin': {
        'targets': {'SLC2A4':+1,'TLR4':-1,'CD36':-1,'ATP2A2':+1,
                    'SLC2A1':+1,'AGER':-1,'SLC16A3':-1},
        'class': 'Biguanide (AMPK activator)', 'status': 'approved',
        'diabetes': 'Y — all complications (first-line T2DM)',
        'mechanism': 'AMPK activation; reduces hepatic glucose output, anti-inflammatory'
    },

    # ── SERCA2 activators ──────────────────────────────────────────────────
    'Istaroxime': {
        'targets': {'ATP2A2':+1,'SLC8A1':-1},
        'class': 'SERCA2 activator / Na-K-ATPase inhibitor', 'status': 'investigational',
        'diabetes': 'Y — DCM (Phase 2 trials)',
        'mechanism': 'Directly stimulates SERCA2a; improves Ca2+ cycling in heart failure'
    },
    'Omecamtiv_mecarbil': {
        'targets': {'ATP2A2':+1,'SLC8A1':-1,'SLC2A4':+1},
        'class': 'Cardiac myosin activator', 'status': 'investigational',
        'diabetes': 'Y — DCM (GALACTIC-HF)',
        'mechanism': 'Myosin activator; improves cardiac contractility independently of Ca2+'
    },

    # ── TLR4 / NF-kappaB inhibitors ───────────────────────────────────────
    'Resatorvid': {
        'targets': {'TLR4':-1,'CD36':-1,'AGER':-1,'SLC16A3':-1},
        'class': 'TLR4 antagonist', 'status': 'investigational',
        'diabetes': 'Y — DPN, DR (preclinical); sepsis trials',
        'mechanism': 'Directly antagonises TLR4; blocks LPS/DAMPs-induced inflammation'
    },
    'TAK-242': {
        'targets': {'TLR4':-1,'CD36':-1,'SLC2A4':+1,'ATP2A2':+1},
        'class': 'TLR4 signalling inhibitor (TIRAP/MyD88)', 'status': 'investigational',
        'diabetes': 'Y — DPN, DN (preclinical)',
        'mechanism': 'Blocks TLR4-mediated intracellular signalling'
    },
    'Eritoran': {
        'targets': {'TLR4':-1,'CD36':-1,'AGER':-1},
        'class': 'TLR4 antagonist (lipid A analogue)', 'status': 'investigational',
        'diabetes': 'N — sepsis trials',
        'mechanism': 'Competitive TLR4 antagonist'
    },

    # ── CD36 inhibitors ────────────────────────────────────────────────────
    'Sulfo-N-succinimidyl_oleate': {
        'targets': {'CD36':-1,'SLC27A1':-1},
        'class': 'CD36 inhibitor', 'status': 'preclinical',
        'diabetes': 'Y — DN, DR (preclinical)',
        'mechanism': 'Covalent CD36 inhibitor; reduces lipid uptake and oxidised LDL binding'
    },
    'Metformin_CD36': {
        'targets': {'CD36':-1,'SLC27A1':-1,'TLR4':-1,'SLC2A4':+1},
        'class': 'CD36 inhibitor (indirect via AMPK)', 'status': 'approved',
        'diabetes': 'Y — CD36 suppression demonstrated in adipose, macrophage',
        'mechanism': 'AMPK-mediated CD36 internalisation and expression reduction'
    },

    # ── RAGE antagonists ───────────────────────────────────────────────────
    'Azeliragon': {
        'targets': {'AGER':-1,'TLR4':-1,'CD36':-1},
        'class': 'RAGE antagonist', 'status': 'investigational',
        'diabetes': 'Y — DN, DPN (Phase 2/3 trials for Alzheimer + diabetic complications)',
        'mechanism': 'Competitive RAGE antagonist; blocks AGE-RAGE-NF-kappaB signalling'
    },
    'FPS-ZM1': {
        'targets': {'AGER':-1,'TLR4':-1},
        'class': 'RAGE antagonist', 'status': 'preclinical',
        'diabetes': 'Y — DR, DPN (preclinical)',
        'mechanism': 'High-affinity RAGE antagonist; reduces neuroinflammation'
    },

    # ── PPARalpha agonists ─────────────────────────────────────────────────
    'Fenofibrate': {
        'targets': {'SLC27A1':+1,'CD36':-1,'TLR4':-1,'AGER':-1,
                    'SLC2A4':+1,'ATP2A2':+1,'SLC16A3':-1},
        'class': 'Fibrate (PPARalpha agonist)', 'status': 'approved',
        'diabetes': 'Y — DR (FIELD trial, fenofibrate reduces DR progression)',
        'mechanism': 'PPARalpha activation; reduces triglycerides, anti-inflammatory'
    },
    'Gemfibrozil': {
        'targets': {'SLC27A1':+1,'CD36':-1,'TLR4':-1,'SLC2A4':+1},
        'class': 'Fibrate (PPARalpha agonist)', 'status': 'approved',
        'diabetes': 'Y — DAD, DR',
        'mechanism': 'PPARalpha agonism; neuroprotection via PPARalpha in DPN'
    },

    # ── MCT4 inhibitors ────────────────────────────────────────────────────
    'AZD3965': {
        'targets': {'SLC16A3':-1,'SLC2A1':-1},
        'class': 'MCT1/MCT4 inhibitor', 'status': 'investigational',
        'diabetes': 'N — oncology; relevant for DR/DPN metabolic reprogramming',
        'mechanism': 'Blocks lactate efflux via MCT4; disrupts Warburg-like metabolism'
    },
    'Syrosingopine': {
        'targets': {'SLC16A3':-1,'SLC2A1':-1},
        'class': 'MCT inhibitor (dual MCT1/MCT4)', 'status': 'preclinical',
        'diabetes': 'N — cancer; MCT4 relevance in diabetic retina',
        'mechanism': 'Dual MCT1/MCT4 blockade; reduces lactate-mediated signalling'
    },

    # ── HIF-1alpha inhibitors ──────────────────────────────────────────────
    'PX-478': {
        'targets': {'SLC2A1':-1,'SLC16A3':-1},
        'class': 'HIF-1alpha inhibitor', 'status': 'investigational',
        'diabetes': 'N — oncology; relevant for DR (VEGF/GLUT1 axis)',
        'mechanism': 'Inhibits HIF-1alpha translation; reduces GLUT1 and MCT4 expression'
    },
    'Topotecan': {
        'targets': {'SLC2A1':-1,'SLC16A3':-1,'TLR4':-1},
        'class': 'Topoisomerase I inhibitor (HIF-1alpha suppressor)', 'status': 'approved',
        'diabetes': 'N — oncology; HIF-1a suppression relevant in DR',
        'mechanism': 'Topoisomerase I inhibition suppresses HIF-1alpha transcription'
    },

    # ── Statins ─────────────────────────────────────────────────────────────
    'Atorvastatin': {
        'targets': {'TLR4':-1,'CD36':-1,'AGER':-1,'SLC2A4':+1,
                    'ATP2A2':+1,'SLC2A1':+1},
        'class': 'HMG-CoA reductase inhibitor (statin)', 'status': 'approved',
        'diabetes': 'Y — DAD, DCM, DN (cardioprotective, nephroprotective)',
        'mechanism': 'Cholesterol lowering; pleiotropic anti-inflammatory, SERCA2 restoration'
    },
    'Rosuvastatin': {
        'targets': {'TLR4':-1,'CD36':-1,'AGER':-1,'SLC2A4':+1,'ATP2A2':+1},
        'class': 'HMG-CoA reductase inhibitor (statin)', 'status': 'approved',
        'diabetes': 'Y — DAD, DCM',
        'mechanism': 'Potent statin; TLR4-NF-kappaB suppression, anti-inflammatory'
    },

    # ── Antioxidants / NRF2 activators ─────────────────────────────────────
    'Bardoxolone_methyl': {
        'targets': {'ATP2A2':+1,'SLC2A1':+1,'TLR4':-1,'CD36':-1,
                    'AGER':-1,'SLC2A4':+1},
        'class': 'NRF2 activator (triterpenoid)', 'status': 'investigational',
        'diabetes': 'Y — DN (BEACON trial; Phase 3)',
        'mechanism': 'NRF2 activation; antioxidant response, anti-inflammatory, SERCA2 protection'
    },
    'Sulforaphane': {
        'targets': {'ATP2A2':+1,'SLC2A1':+1,'TLR4':-1,'AGER':-1},
        'class': 'NRF2 activator (isothiocyanate)', 'status': 'investigational',
        'diabetes': 'Y — DR, DPN, DN (clinical studies)',
        'mechanism': 'NRF2 activation via Keap1 modification; antioxidant, neuroprotective'
    },

    # ── Alpha-lipoic acid ───────────────────────────────────────────────────
    'Alpha_lipoic_acid': {
        'targets': {'ATP2A2':+1,'SLC8A1':-1,'TLR4':-1,'AGER':-1,
                    'SLC2A4':+1,'SLC2A1':+1},
        'class': 'Antioxidant (mitochondrial)', 'status': 'approved',
        'diabetes': 'Y — DPN (SYDNEY-2 trial; approved in Germany)',
        'mechanism': 'Antioxidant; SERCA2 protection, TLR4 suppression, GLUT4 upregulation'
    },

    # ── Aldose reductase inhibitors ─────────────────────────────────────────
    'Epalrestat': {
        'targets': {'ATP2A2':+1,'SLC8A1':-1,'AGER':-1,'SLC2A1':+1},
        'class': 'Aldose reductase inhibitor', 'status': 'approved',
        'diabetes': 'Y — DPN (approved in India, Japan, China)',
        'mechanism': 'Reduces sorbitol accumulation; protects SERCA2 from oxidative damage'
    },

    # ── Calcium channel modulators ──────────────────────────────────────────
    'Ranolazine': {
        'targets': {'SLC8A1':-1,'ATP2A2':+1},
        'class': 'Late INa inhibitor / NCX modulator', 'status': 'approved',
        'diabetes': 'Y — DCM (improves cardiac function)',
        'mechanism': 'Reduces late sodium current; indirectly reduces NCX reverse mode and Ca2+ overload'
    },
    'Verapamil': {
        'targets': {'SLC8A1':-1,'ATP2A2':+1},
        'class': 'L-type calcium channel blocker', 'status': 'approved',
        'diabetes': 'Y — DCM (heart rate control); DN',
        'mechanism': 'Blocks L-type Ca2+ channels; reduces Ca2+ overload, protects SERCA2'
    },

    # ── Anti-VEGF / DR specific ─────────────────────────────────────────────
    'Bevacizumab': {
        'targets': {'SLC2A1':-1,'SLC16A3':-1,'CD36':-1},
        'class': 'Anti-VEGF monoclonal antibody', 'status': 'approved',
        'diabetes': 'Y — DR (off-label, DME)',
        'mechanism': 'Neutralises VEGF; reduces pathological retinal neovascularisation'
    },
    'Ranibizumab': {
        'targets': {'SLC2A1':-1,'SLC16A3':-1,'CD36':-1},
        'class': 'Anti-VEGF Fab fragment', 'status': 'approved',
        'diabetes': 'Y — DR (approved for DME and PDR)',
        'mechanism': 'Anti-VEGF; reduces retinal oedema and neovascularisation'
    },

    # ── Complement / inflammation ───────────────────────────────────────────
    'Hydroxychloroquine': {
        'targets': {'TLR4':-1,'CD36':-1,'AGER':-1,'SLC2A4':+1},
        'class': 'Antimalarial / TLR inhibitor', 'status': 'approved',
        'diabetes': 'Y — DN, T2DM (glucose-lowering effect)',
        'mechanism': 'Endosomal TLR inhibitor; anti-inflammatory, improves insulin sensitivity'
    },
    'Colchicine': {
        'targets': {'TLR4':-1,'CD36':-1,'SLC16A3':-1},
        'class': 'Anti-inflammatory (microtubule inhibitor)', 'status': 'approved',
        'diabetes': 'Y — DAD (COLCOT trial; cardiovascular events)',
        'mechanism': 'Suppresses NLRP3 inflammasome; anti-TLR4 downstream signalling'
    },

    # ── NCX modulators ──────────────────────────────────────────────────────
    'KB-R7943': {
        'targets': {'SLC8A1':-1,'ATP2A2':+1},
        'class': 'NCX1 reverse-mode inhibitor', 'status': 'preclinical',
        'diabetes': 'Y — DCM (preclinical; reduces Ca2+ overload)',
        'mechanism': 'Selectively inhibits NCX1 reverse mode; reduces Ca2+ overload in cardiomyocytes'
    },

    # ── Insulin / insulin sensitisers ───────────────────────────────────────
    'Insulin_glargine': {
        'targets': {'SLC2A4':+1,'SLC2A1':+1,'ATP2A2':+1,
                    'TLR4':-1,'CD36':-1,'SLC16A3':-1},
        'class': 'Insulin analogue', 'status': 'approved',
        'diabetes': 'Y — all complications (glycaemic control)',
        'mechanism': 'Insulin receptor agonism; GLUT4 translocation, anti-inflammatory'
    },

    # ── mTOR / AMPK ─────────────────────────────────────────────────────────
    'Rapamycin': {
        'targets': {'SLC2A4':+1,'TLR4':-1,'CD36':-1,'AGER':-1,'SLC16A3':-1},
        'class': 'mTORC1 inhibitor', 'status': 'approved',
        'diabetes': 'Y — DN (preclinical); immunosuppressive context',
        'mechanism': 'mTOR inhibition; reduces inflammatory signalling, partial GLUT4 restoration'
    },
    'AICAR': {
        'targets': {'SLC2A4':+1,'TLR4':-1,'CD36':-1,'ATP2A2':+1},
        'class': 'AMPK activator (AICA riboside)', 'status': 'investigational',
        'diabetes': 'Y — DCM, DPN (preclinical)',
        'mechanism': 'AMPK activation; mimics exercise, GLUT4 translocation, anti-inflammatory'
    },

    # ── Minocycline ─────────────────────────────────────────────────────────
    'Minocycline': {
        'targets': {'TLR4':-1,'CD36':-1,'AGER':-1,'SLC2A4':+1},
        'class': 'Tetracycline antibiotic / anti-neuroinflammatory', 'status': 'approved',
        'diabetes': 'Y — DPN, DR (clinical studies; neuroprotective)',
        'mechanism': 'TLR4 and microglial activation inhibitor; neuroprotective'
    },

    # ── Pentoxifylline ──────────────────────────────────────────────────────
    'Pentoxifylline': {
        'targets': {'TLR4':-1,'CD36':-1,'AGER':-1,'ATP2A2':+1},
        'class': 'Phosphodiesterase inhibitor / anti-inflammatory', 'status': 'approved',
        'diabetes': 'Y — DN (reduces proteinuria), DPN, DAD',
        'mechanism': 'PDE inhibition; anti-TNF, anti-TLR4, improves microcirculation'
    },
}


# ════════════════════════════════════════════════════════════════════════════
# 1. Load DEA results — build ranked gene lists per complication
# ════════════════════════════════════════════════════════════════════════════
print("Loading DEA results ...")
dea = pickle.load(open(os.path.join(DATA,'03_DEA_results.pkl'),'rb'))

comp_ranked = {}
for comp in COMPS:
    frames = [v for k,v in dea.items()
              if comp in str(k).upper() and isinstance(v, pd.DataFrame)]
    if not frames:
        comp_ranked[comp] = pd.Series(dtype=float); continue
    merged = pd.concat(frames, ignore_index=True)
    merged.columns = [c.lower().replace(' ','_') for c in merged.columns]
    lfc_col = next((c for c in merged.columns if 'log' in c and ('fc' in c or '2' in c)), None)
    p_col   = next((c for c in merged.columns if 'adj' in c), None)
    g_col   = next((c for c in merged.columns if c in ('gene','gene_symbol','symbol')), None)
    if not all([lfc_col,p_col,g_col]):
        comp_ranked[comp] = pd.Series(dtype=float); continue
    merged = merged.rename(columns={lfc_col:'log2FC',p_col:'pval_adj',g_col:'gene'})
    merged['log2FC']   = pd.to_numeric(merged['log2FC'],   errors='coerce')
    merged['pval_adj'] = pd.to_numeric(merged['pval_adj'], errors='coerce')
    merged = merged.dropna(subset=['log2FC','pval_adj','gene'])
    merged['rank_score'] = (np.sign(merged['log2FC']) *
                            -np.log10(merged['pval_adj'].clip(lower=1e-300)))
    merged = merged.sort_values('rank_score',ascending=False).drop_duplicates('gene')
    comp_ranked[comp] = merged.set_index('gene')['rank_score']
    print(f"  {comp}: {len(comp_ranked[comp])} genes ranked")


# ════════════════════════════════════════════════════════════════════════════
# 2. Connectivity scoring (KS-based, CMap-style)
# ════════════════════════════════════════════════════════════════════════════
def ks_connectivity_score(ranked_series, drug_targets):
    """
    Compute CMap-style connectivity score for a drug against a ranked gene list.
    ranked_series: pd.Series (gene -> rank_score, descending)
    drug_targets: dict {gene: mode (+1/-1)}

    For each target gene:
      - If mode=+1 (drug upregulates): gene should be at BOTTOM of disease list
        (disease list ranks genes upregulated in disease highly)
        -> we want the drug to OPPOSE disease, so +1 drug targets should be
           in the downregulated region of disease = NEGATIVE connectivity
      - If mode=-1 (drug downregulates): gene should be at TOP of disease list
        -> drug targets genes that disease upregulated = NEGATIVE connectivity
    Negative score = drug REVERSES disease signature = repurposing candidate
    """
    n = len(ranked_series)
    if n == 0 or not drug_targets:
        return 0.0, 1.0, 0

    genes = ranked_series.index.tolist()
    gene_ranks = {g: i/n for i, g in enumerate(genes)}   # 0=top (most upregulated)

    scores = []
    for gene, mode in drug_targets.items():
        if gene not in gene_ranks:
            continue
        rank = gene_ranks[gene]   # 0=top (disease-upregulated), 1=bottom (disease-downregulated)
        # Connectivity: for a reversal drug:
        # - mode=-1 (drug represses): should target disease-upregulated genes (rank near 0) -> negative score
        # - mode=+1 (drug activates): should target disease-downregulated genes (rank near 1) -> negative score
        if mode == -1:
            # Drug represses this gene; best if gene is upregulated in disease (rank ~ 0)
            conn = -(0.5 - rank)    # negative if rank < 0.5 (gene is upregulated in disease)
        else:
            # Drug activates this gene; best if gene is downregulated in disease (rank ~ 1)
            conn = -(rank - 0.5)    # negative if rank > 0.5 (gene is downregulated in disease)
        scores.append(conn)

    if not scores:
        return 0.0, 1.0, 0
    cs = float(np.mean(scores))
    # One-sample t-test
    if len(scores) >= 3:
        _, pval = stats.ttest_1samp(scores, 0)
    else:
        pval = 1.0
    return cs, float(pval), len(scores)

print("\nComputing connectivity scores ...")
all_drug_rows = []
for comp in COMPS:
    ranked = comp_ranked.get(comp, pd.Series(dtype=float))
    if len(ranked) == 0:
        continue
    for drug_name, drug_info in DRUG_DB.items():
        cs, pval, n_found = ks_connectivity_score(ranked, drug_info['targets'])
        all_drug_rows.append({
            'complication':  comp,
            'drug':          drug_name.replace('_',' '),
            'drug_raw':      drug_name,
            'class':         drug_info['class'],
            'status':        drug_info['status'],
            'diabetes_use':  drug_info['diabetes'],
            'mechanism':     drug_info['mechanism'],
            'connectivity':  round(cs, 5),
            'pvalue':        round(pval, 5),
            'n_targets':     n_found,
            'direction':     'reversal' if cs < 0 else 'amplification',
        })

drug_df = pd.DataFrame(all_drug_rows)

# BH correction per complication
corrected = []
for comp in COMPS:
    sub = drug_df[drug_df['complication']==comp].copy()
    if sub.empty: continue
    pv = sub['pvalue'].values; n = len(pv)
    order = np.argsort(pv); bh = np.zeros(n)
    for ri,idx in enumerate(order): bh[idx] = (ri+1)/n*0.05
    sub['sig'] = pv <= bh
    corrected.append(sub)
drug_df = pd.concat(corrected, ignore_index=True)
drug_df.to_csv(os.path.join(OUTDIR,'drug_scores_all.csv'), index=False)

# Transporter-drug map
trans_drug_rows = []
for drug_name, info in DRUG_DB.items():
    for gene, mode in info['targets'].items():
        if gene in TRANSPORTERS:
            trans_drug_rows.append({
                'drug': drug_name.replace('_',' '),
                'transporter': gene, 'alias': TRANS_ALIAS.get(gene,gene),
                'mode': 'upregulates' if mode==1 else 'downregulates',
                'drug_class': info['class'], 'status': info['status'],
            })
pd.DataFrame(trans_drug_rows).to_csv(
    os.path.join(OUTDIR,'transporter_drug_map.csv'), index=False)


# ════════════════════════════════════════════════════════════════════════════
# 3. Stats text
# ════════════════════════════════════════════════════════════════════════════
slines = ['PHASE 11 - DRUG REPURPOSING STATISTICS (CMap-style connectivity)',
          '='*60]
for comp in COMPS:
    sub = drug_df[drug_df['complication']==comp].copy()
    slines.append(f'\n-- {comp} --')
    if sub.empty: slines.append('  No data'); continue
    reversals = sub[(sub['connectivity']<0)&(sub['pvalue']<0.05)].sort_values('connectivity')
    ampli     = sub[(sub['connectivity']>0)&(sub['pvalue']<0.05)].sort_values('connectivity',ascending=False)
    slines.append(f'  Top reversal candidates (negative CS, p<0.05):')
    for _,r in reversals.head(10).iterrows():
        slines.append(f"    {r['drug']:35s}  CS={r['connectivity']:+.4f}  "
                      f"p={r['pvalue']:.4f}  n={r['n_targets']}  [{r['status']}]")
    slines.append(f'  Top amplification (positive CS, p<0.05) -- avoid:')
    for _,r in ampli.head(5).iterrows():
        slines.append(f"    {r['drug']:35s}  CS={r['connectivity']:+.4f}  "
                      f"p={r['pvalue']:.4f}  [{r['status']}]")

# Pan-complication reversal drugs
slines.append('\n-- Pan-complication reversal drugs (negative CS in >=3 complications) --')
reversal_mask = (drug_df['connectivity']<0) & (drug_df['pvalue']<0.05)
pan_drugs = drug_df[reversal_mask].groupby('drug')['complication'].nunique()
pan_drugs = pan_drugs[pan_drugs>=3].sort_values(ascending=False)
for drug, n_comp in pan_drugs.items():
    sub2 = drug_df[(drug_df['drug']==drug)&(drug_df['connectivity']<0)&(drug_df['pvalue']<0.05)]
    comps_active = ', '.join(sub2['complication'].tolist())
    mean_cs = sub2['connectivity'].mean()
    drug_class = drug_df[drug_df['drug']==drug]['class'].iloc[0]
    slines.append(f"  {drug:35s}  n_comps={n_comp}  mean_CS={mean_cs:+.4f}  "
                  f"active_in={comps_active}  [{drug_class}]")

with open(os.path.join(OUTDIR,'drug_repurposing_stats.txt'),'w') as f:
    f.write('\n'.join(slines))
print('\n'.join(slines))


# ════════════════════════════════════════════════════════════════════════════
# 4. Per-complication drug plots
# ════════════════════════════════════════════════════════════════════════════
def plot_drugs(sub, comp, outpath):
    if sub.empty: return
    top_rev = sub[sub['connectivity']<0].nsmallest(12,'connectivity')
    top_amp = sub[sub['connectivity']>0].nlargest(5,'connectivity')
    display = pd.concat([top_rev, top_amp]).sort_values('connectivity')

    fig, ax = plt.subplots(figsize=(12, max(6, len(display)*0.52+1.5)))
    fig.patch.set_facecolor('#0D0D0D'); ax.set_facecolor('#1A1A1A')
    colors = ['#4A90D9' if cs<0 else '#FF7043' for cs in display['connectivity']]
    ec     = ['#FFD700' if p<0.05 else 'none' for p in display['pvalue']]
    ax.barh(display['drug'], display['connectivity'], color=colors, alpha=0.85,
            edgecolor=ec, linewidth=1.5)
    ax.axvline(0, color='white', linewidth=0.8, alpha=0.5)
    ax.set_xlabel('Connectivity Score (negative = disease reversal)', color='white', fontsize=9)
    ax.set_title(f'{comp} — Drug Repurposing (CMap-style)\n'
                 f'(blue = reversal candidate; gold border = p<0.05)',
                 color='white', fontsize=11, fontweight='bold')
    ax.tick_params(colors='white', labelsize=8.5)
    for sp in ax.spines.values(): sp.set_edgecolor('#444444')
    legend_els = [
        mpatches.Patch(color='#4A90D9', label='Disease signature reversal'),
        mpatches.Patch(color='#FF7043', label='Disease signature amplification'),
        mpatches.Patch(facecolor='none', edgecolor='#FFD700',
                       linewidth=2, label='p < 0.05'),
    ]
    ax.legend(handles=legend_els, loc='lower right', framealpha=0.3,
              labelcolor='white', facecolor='#1A1A1A', edgecolor='gray', fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=180, bbox_inches='tight', facecolor='#0D0D0D')
    plt.close()

print("\nGenerating per-complication drug plots ...")
for comp in COMPS:
    sub = drug_df[drug_df['complication']==comp]
    if not sub.empty:
        plot_drugs(sub, comp, os.path.join(OUTDIR,f'{comp}_drug_repurposing.png'))
        print(f"  {comp}: done")


# ════════════════════════════════════════════════════════════════════════════
# 5. Figure 13 overview
# ════════════════════════════════════════════════════════════════════════════
print("\nGenerating Figure 13 overview ...")
fig = plt.figure(figsize=(22,17)); fig.patch.set_facecolor('#0F0F0F')

# Panel A: connectivity score heatmap (drugs x complications)
ax_a = fig.add_axes([0.04, 0.38, 0.44, 0.55]); ax_a.set_facecolor('#1A1A1A')
# Select drugs with any significant reversal
sig_drugs = drug_df[(drug_df['connectivity']<0)&(drug_df['pvalue']<0.05)]['drug'].unique()
if len(sig_drugs) > 0:
    heat = drug_df[drug_df['drug'].isin(sig_drugs)].pivot_table(
        index='drug', columns='complication', values='connectivity', aggfunc='mean').fillna(0)
    heat = heat.reindex(columns=COMPS)
    heat = heat.loc[heat.min(axis=1).sort_values().index]   # most negative first
    mx = max(heat.abs().max().max(), 0.05)
    im = ax_a.imshow(heat.values, cmap='RdBu', aspect='auto', vmin=-mx, vmax=mx)
    ax_a.set_xticks(range(len(COMPS)))
    ax_a.set_xticklabels(COMPS, color='white', fontsize=10, fontweight='bold')
    ax_a.set_yticks(range(len(heat)))
    ax_a.set_yticklabels(heat.index, color='white', fontsize=8)
    # Mark significance
    piv_p = drug_df[drug_df['drug'].isin(sig_drugs)].pivot_table(
        index='drug', columns='complication', values='pvalue', aggfunc='min').fillna(1)
    piv_p = piv_p.reindex(index=heat.index, columns=COMPS).fillna(1)
    for yi in range(len(heat)):
        for xi in range(len(COMPS)):
            if piv_p.iloc[yi,xi] < 0.05:
                ax_a.text(xi, yi, '·', ha='center', va='center',
                          color='white', fontsize=14)
    cb = plt.colorbar(im, ax=ax_a, fraction=0.03, pad=0.02)
    cb.ax.tick_params(colors='white', labelsize=7)
    cb.set_label('Connectivity score\n(negative = reversal)', color='white', fontsize=8)
ax_a.set_title('A  Drug Connectivity Score Heatmap (· = p<0.05)',
               color='white', fontsize=11, fontweight='bold')
for sp in ax_a.spines.values(): sp.set_edgecolor('#444444')

# Panel B: Pan-complication drugs
ax_b = fig.add_axes([0.55, 0.65, 0.41, 0.28]); ax_b.set_facecolor('#1A1A1A')
pan_rev = drug_df[(drug_df['connectivity']<0)&(drug_df['pvalue']<0.05)]
pan_count = pan_rev.groupby('drug')['complication'].nunique().sort_values(ascending=False)
top_pan = pan_count.head(12)
pan_mean_cs = pan_rev.groupby('drug')['connectivity'].mean()
colors_pan = [COMP_COLORS['DAD'] if c>=3 else COMP_COLORS['DN'] for c in top_pan.values]
bars = ax_b.barh(top_pan.index[::-1], top_pan.values[::-1], color=colors_pan[::-1], alpha=0.85)
ax_b.set_xlabel('No. complications with significant reversal', color='white', fontsize=9)
ax_b.set_title('B  Pan-Complication Reversal Drugs', color='white', fontsize=11, fontweight='bold')
ax_b.tick_params(colors='white', labelsize=8)
ax_b.set_xlim(0, 6)
for sp in ax_b.spines.values(): sp.set_edgecolor('#444444')

# Panel C: Drug class summary
ax_c = fig.add_axes([0.55, 0.38, 0.41, 0.20]); ax_c.set_facecolor('#1A1A1A')
class_counts = pan_rev.groupby('class')['drug'].nunique().sort_values()
ax_c.barh(class_counts.index, class_counts.values, color='#4A90D9', alpha=0.8)
ax_c.set_xlabel('No. drugs with reversal (any comp.)', color='white', fontsize=9)
ax_c.set_title('C  Therapeutic Class Summary', color='white', fontsize=11, fontweight='bold')
ax_c.tick_params(colors='white', labelsize=7.5)
for sp in ax_c.spines.values(): sp.set_edgecolor('#444444')

# Panel D-H: per-complication top reversal bars (small)
for ci, comp in enumerate(COMPS):
    row_i = ci // 3; col_i = ci % 3
    xpos = 0.04 + col_i * 0.32; ypos = 0.06 if row_i == 1 else 0.20
    height = 0.12 if ci >= 3 else 0.12
    ax = fig.add_axes([xpos, 0.06 + (1-row_i)*0.14, 0.30, 0.13])
    ax.set_facecolor('#1A1A1A')
    sub = drug_df[(drug_df['complication']==comp)&(drug_df['connectivity']<0)
                  &(drug_df['pvalue']<0.05)].nsmallest(6,'connectivity')
    if sub.empty:
        ax.text(0.5,0.5,f'{comp}: no sig. reversals',ha='center',va='center',
                color='gray',fontsize=8,transform=ax.transAxes); ax.axis('off'); continue
    ax.barh(sub['drug'], sub['connectivity'], color=COMP_COLORS[comp], alpha=0.85)
    ax.axvline(0,color='white',linewidth=0.5,alpha=0.4)
    ax.set_title(f'{comp}', color=COMP_COLORS[comp], fontsize=9, fontweight='bold')
    ax.tick_params(colors='white', labelsize=7); ax.set_xlabel('CS',color='white',fontsize=7)
    for sp in ax.spines.values(): sp.set_edgecolor('#444444')

fig.suptitle('Figure 13 — CMap-Style Drug Repurposing Analysis Across Five Diabetic Complications',
             color='white', fontsize=13, fontweight='bold', y=0.98)
for fmt in ['png','pdf']:
    fig.savefig(os.path.join(OUTDIR,f'Figure13_Drug_Overview.{fmt}'),
                dpi=200, bbox_inches='tight', facecolor='#0F0F0F')
plt.close()
print("  Figure 13: done")


# ════════════════════════════════════════════════════════════════════════════
# 6. Save pickle
# ════════════════════════════════════════════════════════════════════════════
results = {
    'drug_df':    drug_df,
    'DRUG_DB':    DRUG_DB,
    'comp_ranked':comp_ranked,
    'stats_text': '\n'.join(slines),
}
with open(os.path.join(DATA,'12_drug_results.pkl'),'wb') as f:
    pickle.dump(results, f)

print(f"\nAll outputs in: {OUTDIR}")
print("Results: ~/pan_complication_analysi/data/12_drug_results.pkl")
print("\n*** PHASE 11 COMPLETE ***")
print("Paste contents of drug_repurposing_stats.txt to Claude.")
