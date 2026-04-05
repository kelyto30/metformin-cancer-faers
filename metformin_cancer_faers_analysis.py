"""
================================================================================
TITLE:   Cancer-Associated Adverse Event Reporting with Metformin Versus Other
         Antidiabetic Agents: A Pharmacovigilance Analysis of the FDA FAERS

AUTHORS: [Author Name(s)]
DATE:    April 2026
DATA:    FDA Adverse Event Reporting System (FAERS), Q1 2023 – Q4 2024
         Download: https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html

DEPENDENCIES:
    Python 3.14+
    pandas, numpy, scipy, matplotlib, seaborn, glob, os

USAGE:
    1. Download FAERS quarterly ASCII files (Q1 2023 – Q4 2024)
    2. Unzip each quarter into a folder named faers_data/faers_ascii_YYYYQN/ASCII/
    3. Update DATA_PATH below to your local folder
    4. Run: python metformin_cancer_faers_analysis.py

OUTPUT:
    - Console output of all statistical results (Tables 1–4)
    - forest_plot.png       (Figure 1)
    - bubble_chart.png      (Figure 2)
    - trend_plot.png        (Figure 3)
    - drug_comparison.png   (Figure 4)

LICENSE: MIT License — free to use, modify, and distribute with attribution
================================================================================
"""

# ── IMPORTS ───────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import glob
import os

# ── CONFIGURATION — UPDATE THIS PATH ─────────────────────────────────────────

DATA_PATH = "/Users/kelechielechi/Documents/MANUSCRIPTS/metformin paper/faers_data"

# Cancer MedDRA Preferred Terms to analyze
CANCER_TERMS = [
    'PANCREATIC CARCINOMA',
    'COLORECTAL CANCER',
    'BREAST CANCER',
    'LUNG NEOPLASM MALIGNANT',
    'HEPATOCELLULAR CARCINOMA',
    'BLADDER CANCER',
    'PROSTATE CANCER',
    'THYROID NEOPLASM',
    'ENDOMETRIAL CANCER',
    'OVARIAN CANCER',
    'GASTRIC CANCER',
    'RENAL CELL CARCINOMA',
    'LYMPHOMA',
    'LEUKAEMIA',
    'MELANOMA'
]

# Comparator antidiabetic drug patterns
COMPARATOR_PATTERN = (
    'SITAGLIPTIN|EMPAGLIFLOZIN|GLIPIZIDE|GLIMEPIRIDE|INSULIN|'
    'GLARGINE|SEMAGLUTIDE|LIRAGLUTIDE|DAPAGLIFLOZIN|CANAGLIFLOZIN|'
    'SAXAGLIPTIN|PIOGLITAZONE'
)

# Individual drugs for drug-by-drug analysis
COMPARATOR_DRUGS = {
    'Semaglutide':   'SEMAGLUTIDE',
    'Liraglutide':   'LIRAGLUTIDE',
    'Empagliflozin': 'EMPAGLIFLOZIN',
    'Dapagliflozin': 'DAPAGLIFLOZIN',
    'Canagliflozin': 'CANAGLIFLOZIN',
    'Sitagliptin':   'SITAGLIPTIN',
    'Pioglitazone':  'PIOGLITAZONE',
    'Glipizide':     'GLIPIZIDE',
    'Glimepiride':   'GLIMEPIRIDE',
    'Insulin':       'INSULIN',
}


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1: DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def load_faers_data(data_path):
    """
    Load and concatenate all DRUG and REAC files from FAERS quarterly folders.
    Handles nested ASCII subfolder structure.

    Parameters:
        data_path (str): Path to root faers_data folder

    Returns:
        drugs (DataFrame): All drug records
        reacs (DataFrame): All reaction records
        demo  (DataFrame): All demographic records
    """
    drug_files = glob.glob(f"{data_path}/**/DRUG*.txt", recursive=True)
    reac_files = glob.glob(f"{data_path}/**/REAC*.txt", recursive=True)
    demo_files = glob.glob(f"{data_path}/**/DEMO*.txt", recursive=True)

    print(f"Found {len(drug_files)} DRUG files, {len(reac_files)} REAC files, {len(demo_files)} DEMO files")

    def load_files(file_list):
        return pd.concat([
            pd.read_csv(f, sep='$', encoding='latin1',
                        on_bad_lines='skip', low_memory=False)
            for f in file_list
        ], ignore_index=True)

    drugs = load_files(drug_files)
    reacs = load_files(reac_files)
    demo  = load_files(demo_files)

    # Standardize primaryid to string and drug names to uppercase
    for df in [drugs, reacs, demo]:
        df['primaryid'] = df['primaryid'].astype(str).str.strip()

    drugs['drugname'] = drugs['drugname'].str.upper().str.strip()

    print(f"Loaded: {len(drugs):,} drug records | {len(reacs):,} reaction records | {len(demo):,} demo records")
    return drugs, reacs, demo


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2: SIGNAL DETECTION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_disproportionality(a, b, c, d):
    """
    Compute pharmacovigilance signal detection metrics from a 2x2 table.

    2x2 Table:
                    Cancer      No Cancer
    Drug of Int.  |  a       |  b        |
    Comparator    |  c       |  d        |

    Returns dict with ROR, CI, PRR, IC, Chi2, p-value
    """
    if a < 1 or c < 1:
        return None

    # Reporting Odds Ratio (ROR)
    ROR     = (a / b) / (c / d)
    log_ROR = np.log(ROR)
    SE      = np.sqrt(1/a + 1/b + 1/c + 1/d)
    ROR_lo  = np.exp(log_ROR - 1.96 * SE)
    ROR_hi  = np.exp(log_ROR + 1.96 * SE)

    # Proportional Reporting Ratio (PRR)
    PRR = (a / (a + b)) / (c / (c + d))

    # Chi-squared test
    chi2, p_val, _, _ = stats.chi2_contingency([[a, b], [c, d]])

    # Information Component (Bayesian shrinkage)
    E  = ((a + b) * (a + c)) / (a + b + c + d)
    IC = np.log2((a + 0.5) / (E + 0.5))

    # Signal classification
    if ROR < 1 and ROR_hi < 1 and chi2 > 4:
        signal = "Protective"
    elif ROR > 1 and ROR_lo > 1 and chi2 > 4:
        signal = "Risk"
    else:
        signal = "None"

    return {
        'ROR':     round(ROR, 3),
        'CI_lo':   round(ROR_lo, 3),
        'CI_hi':   round(ROR_hi, 3),
        'PRR':     round(PRR, 3),
        'IC':      round(IC, 3),
        'Chi2':    round(chi2, 3),
        'p_value': round(p_val, 4),
        'Signal':  signal
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3: DEMOGRAPHICS TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def summarize_demographics(demo, drug_ids, label):
    """
    Summarize demographic characteristics for a given drug group.

    Parameters:
        demo     (DataFrame): DEMO file data
        drug_ids (set):       Set of primaryids for the drug group
        label    (str):       Label for printing

    Prints demographic summary table
    """
    df    = demo[demo['primaryid'].isin(drug_ids)]
    total = len(df)

    # Sex distribution
    sex    = df['sex'].str.upper().value_counts(normalize=True) * 100
    male   = round(sex.get('M', 0), 1)
    female = round(sex.get('F', 0), 1)

    # Age — filter to year-coded entries only
    if 'age_cod' in df.columns:
        age_df = df[df['age_cod'].str.upper().str.strip() == 'YR']['age']
    else:
        age_df = df['age']

    age      = pd.to_numeric(age_df, errors='coerce')
    age      = age[(age >= 1) & (age <= 110)]
    age_n    = len(age)
    missing  = round((total - age_n) / total * 100, 1)

    print(f"\n{'='*55}")
    print(f"{label} (n={total:,})")
    print(f"{'='*55}")
    print(f"SEX:  Male {male}%  |  Female {female}%")
    print(f"AGE (valid n={age_n:,}): Mean {round(age.mean(),1)} ± {round(age.std(),1)} | Median {round(age.median(),1)}")
    print(f"      <40yr: {round((age<40).sum()/age_n*100,1)}% | 40-60yr: {round(((age>=40)&(age<60)).sum()/age_n*100,1)}% | "
          f"60-75yr: {round(((age>=60)&(age<75)).sum()/age_n*100,1)}% | ≥75yr: {round((age>=75).sum()/age_n*100,1)}%")
    print(f"      Missing/non-year coded: {missing}%")
    if 'reporter_country' in df.columns:
        top = df['reporter_country'].value_counts().head(3)
        print(f"TOP COUNTRIES: {', '.join([f'{c} ({n:,})' for c, n in top.items()])}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4: PRIMARY ANALYSIS — PER-CANCER DISPROPORTIONALITY
# ═══════════════════════════════════════════════════════════════════════════════

def run_primary_analysis(drugs, reacs, metformin_ids, comparator_ids):
    """
    Run per-cancer disproportionality analysis comparing metformin vs all comparators.

    Returns:
        results_df (DataFrame): Results table for all cancer types
    """
    print("\n" + "═"*75)
    print("TABLE 2: PER-CANCER DISPROPORTIONALITY — METFORMIN vs. COMPARATORS")
    print("═"*75)

    results = []

    for cancer in CANCER_TERMS:
        cancer_ids = set(reacs[reacs['pt'].str.upper() == cancer]['primaryid'])

        a = len(metformin_ids & cancer_ids)
        b = len(metformin_ids - cancer_ids)
        c = len((comparator_ids & cancer_ids) - metformin_ids)
        d = len(comparator_ids - cancer_ids - metformin_ids)

        if a < 5 or c < 5:
            continue

        metrics = compute_disproportionality(a, b, c, d)
        if metrics:
            results.append({'Cancer Type': cancer, 'Met_cases': a,
                            'Comp_cases': c, **metrics})

    df = pd.DataFrame(results).sort_values('ROR', ascending=True)
    print(df[['Cancer Type','Met_cases','Comp_cases','ROR','CI_lo',
              'CI_hi','PRR','p_value','Signal']].to_string(index=False))
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5: DRUG-BY-DRUG ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def run_drug_analysis(drugs, reacs, metformin_ids):
    """
    Compare metformin against each individual antidiabetic drug.

    Returns:
        drug_df (DataFrame): Drug-level results table
    """
    print("\n" + "═"*75)
    print("TABLE 3: METFORMIN vs. INDIVIDUAL ANTIDIABETIC AGENTS")
    print("═"*75)

    all_cancer_ids = set(reacs[reacs['pt'].str.upper().isin(CANCER_TERMS)]['primaryid'])
    a = len(metformin_ids & all_cancer_ids)
    b = len(metformin_ids) - a

    drug_results = []

    for drug_name, pattern in COMPARATOR_DRUGS.items():
        comp_ids = set(drugs[drugs['drugname'].str.contains(
            pattern, na=False)]['primaryid'])

        c = len(comp_ids & all_cancer_ids)
        d = len(comp_ids) - c

        if len(comp_ids) < 100 or c < 5:
            continue

        metrics = compute_disproportionality(a, b, c, d)
        if metrics:
            drug_results.append({
                'Comparator': drug_name,
                'n_comp': len(comp_ids),
                'Cancer_comp': c, **metrics
            })

    df = pd.DataFrame(drug_results).sort_values('ROR')
    print(df[['Comparator','n_comp','Cancer_comp','ROR',
              'CI_lo','CI_hi','PRR','p_value','Signal']].to_string(index=False))
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6: QUARTERLY TREND ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def run_quarterly_analysis(data_path):
    """
    Run disproportionality analysis separately for each quarterly FAERS file.

    Returns:
        trend_df (DataFrame): Quarterly results table
    """
    print("\n" + "═"*75)
    print("TABLE 4: QUARTERLY TREND ANALYSIS")
    print("═"*75)

    quarter_results = []

    for folder in sorted(os.listdir(data_path)):
        if folder.startswith('.'):
            continue

        folder_path = os.path.join(data_path, folder, "ASCII")
        if not os.path.isdir(folder_path):
            continue

        drug_file = glob.glob(f"{folder_path}/DRUG*.txt")
        reac_file = glob.glob(f"{folder_path}/REAC*.txt")

        if not drug_file or not reac_file:
            continue

        try:
            q_drugs = pd.read_csv(drug_file[0], sep='$', encoding='latin1',
                                  on_bad_lines='skip', low_memory=False)
            q_reacs = pd.read_csv(reac_file[0], sep='$', encoding='latin1',
                                  on_bad_lines='skip', low_memory=False)

            q_drugs['primaryid'] = q_drugs['primaryid'].astype(str).str.strip()
            q_reacs['primaryid'] = q_reacs['primaryid'].astype(str).str.strip()
            q_drugs['drugname']  = q_drugs['drugname'].str.upper().str.strip()

            q_met  = set(q_drugs[q_drugs['drugname'].str.contains('METFORMIN', na=False)]['primaryid'])
            q_comp = set(q_drugs[q_drugs['drugname'].str.contains(COMPARATOR_PATTERN, na=False)]['primaryid'])
            q_canc = set(q_reacs[q_reacs['pt'].str.upper().isin(CANCER_TERMS)]['primaryid'])

            a = len(q_met & q_canc)
            b = len(q_met - q_canc)
            c = len((q_comp & q_canc) - q_met)
            d = len(q_comp - q_canc - q_met)

            label = folder.replace('faers_ascii_', '').upper()
            metrics = compute_disproportionality(a, b, c, d) if a >= 5 and c >= 5 else None

            quarter_results.append({
                'Quarter':    label,
                'Met_cases':  len(q_met),
                'Cancer_met': a,
                'Rate_met':   round(a / len(q_met) * 100, 2) if len(q_met) > 0 else None,
                'Comp_cases': len(q_comp),
                'Cancer_comp':c,
                'Rate_comp':  round(c / len(q_comp) * 100, 2) if len(q_comp) > 0 else None,
                'ROR':        metrics['ROR']    if metrics else None,
                'CI_lo':      metrics['CI_lo']  if metrics else None,
                'CI_hi':      metrics['CI_hi']  if metrics else None,
                'p_value':    metrics['p_value']if metrics else None,
            })

        except Exception as e:
            print(f"  Skipping {folder}: {e}")

    df = pd.DataFrame(quarter_results)
    # Sort chronologically
    order = ['2023Q1','2023Q2','2023Q3','2023Q4','2024Q1','2024Q2','2024Q3','2024Q4']
    df['Quarter'] = pd.Categorical(df['Quarter'], categories=order, ordered=True)
    df = df.sort_values('Quarter')
    print(df.to_string(index=False))
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7: FIGURES
# ═══════════════════════════════════════════════════════════════════════════════

def plot_forest(results_df, save_path):
    """Figure 1: Forest plot of per-cancer ROR with 95% CI."""
    fig, ax = plt.subplots(figsize=(10, 8))
    df = results_df.sort_values('ROR', ascending=True)

    colors = ['#2166ac' if s == 'Protective' else '#d6604d' if s == 'Risk' else '#999999'
              for s in df['Signal']]

    for i, (_, row) in enumerate(df.iterrows()):
        ax.plot([row['CI_lo'], row['CI_hi']], [i, i], color=colors[i], linewidth=2, alpha=0.8)
        ax.scatter(row['ROR'], i, color=colors[i], s=80, zorder=5)

    ax.axvline(x=1, color='black', linestyle='--', linewidth=1.2, alpha=0.7)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df['Cancer Type'].str.title(), fontsize=11)
    ax.set_xlabel('Reporting Odds Ratio (ROR) with 95% CI', fontsize=12)
    ax.set_title('Disproportionality Analysis: Metformin vs. Other Antidiabetic Agents\n'
                 'FDA FAERS Database (2023Q1–2024Q4)', fontsize=13, fontweight='bold')

    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(df['CI_hi'].max() + 0.1, i,
                f"ROR {row['ROR']} ({row['CI_lo']}–{row['CI_hi']})",
                va='center', fontsize=9, color=colors[i])

    ax.legend(handles=[
        mpatches.Patch(facecolor='#2166ac', label='Protective Signal'),
        mpatches.Patch(facecolor='#d6604d', label='Risk Signal'),
        mpatches.Patch(facecolor='#999999', label='No Signal')
    ], loc='lower right', fontsize=10)

    ax.set_xlim(0, df['CI_hi'].max() + 2.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Figure 1 saved: {save_path}")


def plot_bubble(results_df, save_path):
    """Figure 2: Bubble chart — ROR vs IC, bubble size = case count."""
    fig, ax = plt.subplots(figsize=(12, 7))
    df = results_df.copy()
    df['color'] = df['Signal'].map({'Protective':'#2166ac','Risk':'#d6604d'}).fillna('#aaaaaa')
    df['size']  = df['Met_cases'] * 10

    ax.scatter(df['ROR'], df['IC'], s=df['size'], c=df['color'], alpha=0.75,
               edgecolors='white', linewidth=1.5)

    for _, row in df.iterrows():
        ax.annotate(row['Cancer Type'].title(), (row['ROR'], row['IC']),
                    textcoords="offset points", xytext=(8, 4), fontsize=8.5, color='#333333')

    ax.axvline(x=1, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Reporting Odds Ratio (ROR)', fontsize=12)
    ax.set_ylabel('Information Component (IC)', fontsize=12)
    ax.set_title('Figure 2. Cancer Disproportionality Signal Map\n'
                 'Metformin vs. Other Antidiabetic Agents — FDA FAERS 2023–2024\n'
                 '(Bubble size proportional to metformin cancer reports)', fontsize=11, fontweight='bold')
    ax.legend(handles=[
        mpatches.Patch(facecolor='#2166ac', label='Protective Signal'),
        mpatches.Patch(facecolor='#d6604d', label='Risk Signal'),
        mpatches.Patch(facecolor='#aaaaaa', label='No Signal')
    ], loc='lower right', fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Figure 2 saved: {save_path}")


def plot_trend(trend_df, save_path):
    """Figure 3: Quarterly ROR trend + cancer reporting rate — two panels."""
    df = trend_df.dropna(subset=['ROR']).copy()
    if len(df) < 2:
        print("⚠️ Not enough quarterly data for trend plot")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = range(len(df))

    # Panel A: ROR over time
    ax1 = axes[0]
    ax1.plot(x, df['ROR'], 'o-', color='#d6604d', linewidth=2.5, markersize=8, label='ROR')
    ax1.fill_between(x, df['CI_lo'], df['CI_hi'], alpha=0.15, color='#d6604d', label='95% CI')
    ax1.axhline(y=1, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='ROR=1')
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(df['Quarter'].tolist(), rotation=30, ha='right', fontsize=9)
    ax1.set_ylabel('Reporting Odds Ratio (ROR)', fontsize=11)
    ax1.set_title('A. ROR Trend Over Time', fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Panel B: Cancer rates over time
    ax2 = axes[1]
    ax2.plot(x, df['Rate_met'],  's-', color='#2166ac', linewidth=2.5, markersize=8, label='Metformin')
    ax2.plot(x, df['Rate_comp'], 'o-', color='#f4a582', linewidth=2.5, markersize=8, label='Comparators')
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(df['Quarter'].tolist(), rotation=30, ha='right', fontsize=9)
    ax2.set_ylabel('Cancer Reporting Rate (%)', fontsize=11)
    ax2.set_title('B. Cancer Reporting Rate by Quarter', fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    plt.suptitle('Figure 3. Quarterly Trends — Metformin vs. Comparators | FDA FAERS 2023–2024',
                 fontsize=12, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Figure 3 saved: {save_path}")


def plot_drug_comparison(drug_df, save_path):
    """Figure 4: Horizontal bar chart — metformin vs individual drugs."""
    fig, ax = plt.subplots(figsize=(11, 6))
    df = drug_df.sort_values('ROR')
    colors = ['#2166ac' if r < 1 else '#d6604d' for r in df['ROR']]

    ax.barh(df['Comparator'], df['ROR'], color=colors, alpha=0.8, edgecolor='white', height=0.6)
    ax.errorbar(df['ROR'], range(len(df)),
                xerr=[df['ROR'] - df['CI_lo'], df['CI_hi'] - df['ROR']],
                fmt='none', color='#333333', capsize=4, linewidth=1.5)
    ax.axvline(x=1, color='black', linestyle='--', linewidth=1.5, alpha=0.7)

    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(row['CI_hi'] + 0.02, i,
                f"  ROR {row['ROR']} (p={row['p_value']})",
                va='center', fontsize=8.5, color='#333333')

    ax.set_xlabel('Reporting Odds Ratio (ROR) — Metformin vs. Comparator', fontsize=11)
    ax.set_title('Figure 4. Cancer Reporting Disproportionality:\n'
                 'Metformin vs. Individual Antidiabetic Agents — FDA FAERS 2023–2024',
                 fontsize=11, fontweight='bold')
    ax.legend(handles=[
        mpatches.Patch(facecolor='#2166ac', label='Metformin More Favorable (ROR<1)'),
        mpatches.Patch(facecolor='#d6604d', label='Metformin Less Favorable (ROR>1)')
    ], fontsize=9, loc='lower right')
    ax.set_xlim(0, df['CI_hi'].max() + 0.8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Figure 4 saved: {save_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("="*75)
    print("METFORMIN & CANCER — FAERS PHARMACOVIGILANCE ANALYSIS")
    print("="*75)

    # ── Step 1: Load data ─────────────────────────────────────────────────────
    drugs, reacs, demo = load_faers_data(DATA_PATH)

    # ── Step 2: Define drug groups ────────────────────────────────────────────
    metformin_ids  = set(drugs[drugs['drugname'].str.contains('METFORMIN', na=False)]['primaryid'])
    comparator_ids = set(drugs[drugs['drugname'].str.contains(COMPARATOR_PATTERN, na=False)]['primaryid'])
    all_ids        = set(drugs['primaryid'])

    print(f"\nMetformin cases:   {len(metformin_ids):,}")
    print(f"Comparator cases:  {len(comparator_ids):,}")
    print(f"Total cases:       {len(all_ids):,}")

    # ── Step 3: Demographics (Table 1) ───────────────────────────────────────
    print("\n" + "═"*75)
    print("TABLE 1: DEMOGRAPHICS")
    print("═"*75)
    summarize_demographics(demo, metformin_ids,  "METFORMIN GROUP")
    summarize_demographics(demo, comparator_ids, "COMPARATOR GROUP")

    # ── Step 4: Primary analysis (Table 2) ───────────────────────────────────
    results_df = run_primary_analysis(drugs, reacs, metformin_ids, comparator_ids)

    # ── Step 5: Drug-by-drug analysis (Table 3) ───────────────────────────────
    drug_df = run_drug_analysis(drugs, reacs, metformin_ids)

    # ── Step 6: Quarterly trend analysis (Table 4) ────────────────────────────
    trend_df = run_quarterly_analysis(DATA_PATH)

    # ── Step 7: Generate figures ──────────────────────────────────────────────
    out = os.path.dirname(DATA_PATH)
    plot_forest(results_df, os.path.join(out, 'forest_plot.png'))
    plot_bubble(results_df, os.path.join(out, 'bubble_chart.png'))
    plot_trend(trend_df,    os.path.join(out, 'trend_plot.png'))
    plot_drug_comparison(drug_df, os.path.join(out, 'drug_comparison.png'))

    print("\n" + "="*75)
    print("✅ ANALYSIS COMPLETE — All tables and figures generated")
    print("="*75)
