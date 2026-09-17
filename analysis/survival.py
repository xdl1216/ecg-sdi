import pandas as pd
import numpy as np
import os
import re
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")

# Survival analysis library
try:
    from lifelines import KaplanMeierFitter, CoxPHFitter
    from lifelines.statistics import logrank_test
    HAS_LIFELINES = True
except ImportError:
    print('Install the required survival package: pip install lifelines')
    HAS_LIFELINES = False
    exit(1)

# ==========================================
# 0. Plot style and configurable features
# ==========================================
PLOT_STYLE = {
    'normal_color': '#75AADB',      # Normal sleep group color
    'disturbed_color': '#F28E8C',   # Disturbed sleep group color
    'line_width': 2.5,              # Survival curve line width
    'alpha_fill': 0.2               # Opacity of the 95% confidence band
}

# Configurable SDI clustering features
sdi_cluster_features = [
    "AP", "RB", "CV", "SK", "APPe", "DETRf", "MDR", "PR"
]

# Paths: replace these examples for your environment.
BASE_PATH = "data/clinical"
SDI_FEATURES_PATH = "data/clinical/shhs_sdi_features.csv"
OUTPUT_DIR = "outputs/survival"

# ==========================================
# 1. Load and clean data.
# ==========================================
def load_shhs_data(base_path):
    df_baseline = pd.read_csv(os.path.join(base_path, "shhs1-dataset-0.20.0.csv"), low_memory=False)
    df_cvd = pd.read_csv(os.path.join(base_path, "shhs-cvd-summary-dataset-0.19.0.csv"), low_memory=False)

    if not os.path.exists(SDI_FEATURES_PATH):
        raise FileNotFoundError(f"SDI feature file not found: {SDI_FEATURES_PATH}")
    df_features = pd.read_csv(SDI_FEATURES_PATH)

    def extract_id_from_filename(filename):
        if pd.isna(filename): return None
        filename_str = str(filename).lower()
        if "shhs2" in filename_str: return None
        match = re.search(r"shhs1-(\d+)", filename_str)
        return match.group(1) if match else None

    if "npz_filename" in df_features.columns:
        df_features["nsrrid"] = df_features["npz_filename"].apply(extract_id_from_filename)
    elif "filename" in df_features.columns:
        df_features["nsrrid"] = df_features["filename"].apply(extract_id_from_filename)
    
    df_features = df_features.dropna(subset=["nsrrid"])

    df_baseline["nsrrid"] = df_baseline["nsrrid"].astype(str)
    df_cvd["nsrrid"] = df_cvd["nsrrid"].astype(str)
    df_features["nsrrid"] = df_features["nsrrid"].astype(str)

    df = pd.merge(df_baseline, df_cvd, on="nsrrid", how="inner")
    df = pd.merge(df, df_features, on="nsrrid", how="inner")

    def fix_col(df_in, name):
        if f"{name}_x" in df_in.columns: return df_in[f"{name}_x"].fillna(df_in.get(f"{name}_y"))
        if f"{name}_y" in df_in.columns: return df_in[f"{name}_y"]
        return df_in.get(name)

    df["age_clean"] = pd.to_numeric(fix_col(df, "age_s1"), errors="coerce")
    df["bmi_clean"] = pd.to_numeric(fix_col(df, "bmi_s1"), errors="coerce")

    if "gender" in df.columns: df["sex_clean"] = np.where(df["gender"] == 1, 1, 0)
    elif "gender_x" in df.columns: df["sex_clean"] = np.where(df["gender_x"] == 1, 1, 0)
    elif "gender_y" in df.columns: df["sex_clean"] = np.where(df["gender_y"] == 1, 1, 0)
    else: df["sex_clean"] = 1

    df["htn_binary"] = pd.to_numeric(df.get("htnderv_s1"), errors="coerce").fillna(0).astype(int)
    df["diabetes_binary"] = pd.to_numeric(df.get("parrptdiab"), errors="coerce").fillna(0).astype(int)

    if "ahi_a0h4" in df.columns: df["ahi_value"] = pd.to_numeric(df["ahi_a0h4"], errors="coerce").fillna(0)
    else: df["ahi_value"] = 0

    if "race" in df.columns: df["race_clean"] = pd.to_numeric(df["race"], errors="coerce").fillna(0).astype(int)
    else:
        try: df["race_clean"] = pd.to_numeric(fix_col(df, "race"), errors="coerce").fillna(0).astype(int)
        except: df["race_clean"] = 0

    smoking_cols = [col for col in df.columns if "smok" in col.lower() or "pack" in col.lower() or "cigar" in col.lower()]
    if smoking_cols: df["smoking_binary"] = pd.to_numeric(df[smoking_cols[0]], errors="coerce").fillna(0).astype(int)
    else: df["smoking_binary"] = 0

    sleep_stage_cols = ["timest1", "timest2", "timest34", "timerem"]
    available_sleep_stage_cols = [col for col in sleep_stage_cols if col in df.columns]

    if len(available_sleep_stage_cols) > 0:
        df["tst_value"] = df[available_sleep_stage_cols].sum(axis=1)
    else:
        df["tst_value"] = 0

    if df["tst_value"].isna().any():
        tst_median = df[df["tst_value"] > 0]["tst_value"].median() if not pd.isna(df["tst_value"].median()) else 0
        df["tst_value"] = df["tst_value"].fillna(tst_median if tst_median > 0 else 0)

    # Survival endpoints
    df["event_allcause"] = (df["vital"] == 0).astype(int)
    df["event_chd"] = pd.to_numeric(df.get("chd_death"), errors="coerce").fillna(0).astype(int)
    df["event_cvd"] = pd.to_numeric(df.get("cvd_death"), errors="coerce").fillna(0).astype(int)
    df["event_mace"] = ((df["event_chd"] == 1) | (df["event_cvd"] == 1)).astype(int)

    # Follow-up time
    if df["censdate"].max() > 1000: df["time_years"] = df["censdate"] / 365.25
    else: df["time_years"] = df["censdate"]

    if df["time_years"].min() < 0: df = df[df["time_years"] >= 0].copy()

    return df

# ==========================================
# 2. Clustering with configurable features
# ==========================================
def perform_clustering(df):
    valid_features = [f for f in sdi_cluster_features if f in df.columns]
    df_cluster = df.dropna(subset=valid_features).copy()

    X = StandardScaler().fit_transform(df_cluster[valid_features])
    gmm = GaussianMixture(n_components=2, random_state=42)
    df_cluster["subtype"] = gmm.fit_predict(X)

    if df_cluster.groupby("subtype")["ahi_value"].mean().idxmax() == 0:
        df_cluster["subtype"] = 1 - df_cluster["subtype"]

    return df_cluster

# ==========================================
# 3. Survival and statistical analysis
# ==========================================
def perform_survival_analysis(df_cluster, outcome_type="allcause", title_suffix="All-cause Mortality"):
    if outcome_type == "allcause": event_col = "event_allcause"
    elif outcome_type == "chd": event_col = "event_chd"
    elif outcome_type == "cvd": event_col = "event_cvd"
    elif outcome_type == "mace": event_col = "event_mace"
    time_col = "time_years"

    survival_cols = ["subtype", event_col, time_col, "age_clean", "sex_clean",
                     "bmi_clean", "htn_binary", "diabetes_binary", "ahi_value", "tst_value"]
    
    if "race_clean" in df_cluster.columns: survival_cols.append("race_clean")
    if "smoking_binary" in df_cluster.columns: survival_cols.append("smoking_binary")

    df_surv = df_cluster[survival_cols].copy()
    if df_surv.columns.duplicated().any():
        df_surv = df_surv.loc[:, ~df_surv.columns.duplicated()].copy()
        
    df_surv = df_surv.dropna(subset=[event_col, time_col])
    df_surv = df_surv[df_surv["subtype"].notna()].copy()

    group_normal = df_surv[df_surv["subtype"] == 0].copy()
    group_disturbed = df_surv[df_surv["subtype"] == 1].copy()

    kmf_normal = KaplanMeierFitter()
    kmf_disturbed = KaplanMeierFitter()
    kmf_normal.fit(group_normal[time_col], group_normal[event_col], label="Normal Sleep")
    kmf_disturbed.fit(group_disturbed[time_col], group_disturbed[event_col], label="Disturbed Sleep")

    results = logrank_test(group_normal[time_col], group_disturbed[time_col], group_normal[event_col], group_disturbed[event_col])
    p_value_lr = results.p_value

    def fit_cox(vars_list):
        # Remove constant covariates before fitting.
        valid_vars = [v for v in vars_list if df_surv[v].nunique() > 1]
        df_model = df_surv[valid_vars + [event_col, time_col]].dropna()
        
        # Use a small penalty to stabilize fits with sparse subgroup events.
        cph = CoxPHFitter(penalizer=1e-4)
        cph.fit(df_model, duration_col=time_col, event_col=event_col)
        return (cph.summary.loc["subtype", "exp(coef)"], 
                cph.summary.loc["subtype", "exp(coef) lower 95%"],
                cph.summary.loc["subtype", "exp(coef) upper 95%"],
                cph.summary.loc["subtype", "p"])

    m1_vars = ["subtype", "age_clean", "sex_clean"]
    if "race_clean" in df_surv.columns: m1_vars.append("race_clean")
    hr1, ci1_low, ci1_high, p1 = fit_cox(m1_vars)

    m2_vars = m1_vars + ["bmi_clean", "htn_binary", "diabetes_binary"]
    if "smoking_binary" in df_surv.columns: m2_vars.append("smoking_binary")
    hr2, ci2_low, ci2_high, p2 = fit_cox(m2_vars)

    m3_vars = m2_vars + ["ahi_value"]
    if df_surv["tst_value"].sum() > 0: m3_vars.append("tst_value")
    hr3, ci3_low, ci3_high, p3 = fit_cox(m3_vars)

    return {
        "kmf_normal": kmf_normal, "kmf_disturbed": kmf_disturbed, "p_value_lr": p_value_lr,
        "hr1": hr1, "ci1": (ci1_low, ci1_high), "p1": p1,
        "hr2": hr2, "ci2": (ci2_low, ci2_high), "p2": p2,
        "hr3": hr3, "ci3": (ci3_low, ci3_high), "p3": p3,
        "df_surv": df_surv
    }

# ==========================================
# 4. Survival plotting functions
# ==========================================
def format_pval(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"

def plot_single_km_curve(ax, results_dict, title_suffix="All-cause Mortality"):
    kmf_normal = results_dict["kmf_normal"]
    kmf_disturbed = results_dict["kmf_disturbed"]
    
    max_time_plot = 15

    def get_curve_data(kmf):
        timeline = kmf.survival_function_.index.values.copy()
        surv = kmf.survival_function_.iloc[:, 0].values.copy()
        if timeline[-1] < max_time_plot:
            timeline = np.append(timeline, max_time_plot)
            surv = np.append(surv, surv[-1])
        return timeline, surv

    t_norm, s_norm = get_curve_data(kmf_normal)
    t_dist, s_dist = get_curve_data(kmf_disturbed)

    ax.step(t_norm, s_norm, where="post", color=PLOT_STYLE['normal_color'], linewidth=PLOT_STYLE['line_width'], label="Normal Sleep")
    ax.step(t_dist, s_dist, where="post", color=PLOT_STYLE['disturbed_color'], linewidth=PLOT_STYLE['line_width'], label="Disturbed Sleep")

    def plot_ci(kmf, color):
        ci = kmf.confidence_interval_
        if ci is not None and len(ci) > 0:
            timeline = ci.index.values.copy()
            low = ci.iloc[:, 0].values.copy()
            high = ci.iloc[:, 1].values.copy()
            if timeline[-1] < max_time_plot:
                timeline = np.append(timeline, max_time_plot)
                low = np.append(low, low[-1])
                high = np.append(high, high[-1])
            ax.fill_between(timeline, low, high, step="post", alpha=PLOT_STYLE['alpha_fill'], color=color, linewidth=0)

    plot_ci(kmf_normal, PLOT_STYLE['normal_color'])
    plot_ci(kmf_disturbed, PLOT_STYLE['disturbed_color'])

    ax.set_xlabel("Time to Event (Years)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Survival Probability", fontsize=14, fontweight="bold")
    ax.set_title(title_suffix, fontsize=16, fontweight="bold", pad=10)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlim(0, max_time_plot)
    ax.set_xticks([0, 5, 10, 15])
    ax.tick_params(axis='both', labelsize=14)

    if "All-cause" in title_suffix:
        ax.set_ylim(0.60, 1.0)
    elif "Cardiovascular" in title_suffix:
        ax.set_ylim(0.88, 1.0)
    else:
        ax.set_ylim(0.90, 1.0)

    stats_text = (
        "Log-rank test results\n"
        f"Disturbed vs Normal Sleep: {format_pval(results_dict['p_value_lr'])}\n\n"
        "Cox model hazard ratios for sleep types:\n"
        f"Model 1: HR={results_dict['hr1']:.2f} (95% CI: {results_dict['ci1'][0]:.2f}-{results_dict['ci1'][1]:.2f}, {format_pval(results_dict['p1'])})\n"
        f"Model 2: HR={results_dict['hr2']:.2f} (95% CI: {results_dict['ci2'][0]:.2f}-{results_dict['ci2'][1]:.2f}, {format_pval(results_dict['p2'])})\n"
        f"Model 3: HR={results_dict['hr3']:.2f} (95% CI: {results_dict['ci3'][0]:.2f}-{results_dict['ci3'][1]:.2f}, {format_pval(results_dict['p3'])})"
    )
    ax.text(0.02, 0.05, stats_text, transform=ax.transAxes, fontsize=12,
            ha="left", va="bottom", linespacing=1.5)

    ax.legend(loc="upper right", fontsize=12, frameon=False)

    def get_at_risk(kmf, t):
        valid_times = kmf.event_table.index[kmf.event_table.index <= t]
        if len(valid_times) == 0: return kmf.event_table['at_risk'].iloc[0]
        return kmf.event_table.loc[valid_times[-1], 'at_risk']
    
    label_offset_x = -0.28 
    row1_y = -0.25
    row2_y = -0.32

    ax.text(label_offset_x, -0.18, "At risk (n (Surv %)):", transform=ax.transAxes, ha='left', fontsize=14, fontweight='bold')
    ax.text(label_offset_x, row1_y, "Normal Sleep:", transform=ax.transAxes, ha='left', fontsize=14, color=PLOT_STYLE['normal_color'])
    ax.text(label_offset_x, row2_y, "Disturbed Sleep:", transform=ax.transAxes, ha='left', fontsize=14, color=PLOT_STYLE['disturbed_color'])

    for t in [0, 5, 10, 15]:
        r_norm = get_at_risk(kmf_normal, t)
        r_dist = get_at_risk(kmf_disturbed, t)
        
        # Get survival percentages directly from the fitted curves.
        pct_norm = kmf_normal.predict(t) * 100 
        pct_dist = kmf_disturbed.predict(t) * 100 
        
        if t == 0: ha_align = 'left'
        elif t == 15: ha_align = 'right'
        else: ha_align = 'center'
            
        ax.text(t, row1_y, f"{int(r_norm)} ({int(pct_norm)}%)", transform=ax.get_xaxis_transform(), ha=ha_align, fontsize=14, color=PLOT_STYLE['normal_color'])
        ax.text(t, row2_y, f"{int(r_dist)} ({int(pct_dist)}%)", transform=ax.get_xaxis_transform(), ha=ha_align, fontsize=14, color=PLOT_STYLE['disturbed_color'])

def plot_km_curve_single(results_dict, title_suffix, save_path):
    fig, ax = plt.subplots(figsize=(10, 8))
    plot_single_km_curve(ax, results_dict, title_suffix=title_suffix)
    plt.subplots_adjust(bottom=0.28, left=0.22)
    plt.savefig(save_path, dpi=800, bbox_inches="tight")
    plt.close(fig)

# ==========================================
# 5. Main workflow
# ==========================================
if __name__ == "__main__":
    print("=" * 60)
    print('SHHS survival analysis with configurable SDI clustering features')
    print("=" * 60)

    df = load_shhs_data(BASE_PATH)
    df_cluster = perform_clustering(df)

    results_allcause = perform_survival_analysis(df_cluster, outcome_type="allcause", title_suffix="All-cause Mortality")
    results_chd = perform_survival_analysis(df_cluster, outcome_type="chd", title_suffix="Fatal Coronary Heart Disease")
    results_cvd = perform_survival_analysis(df_cluster, outcome_type="cvd", title_suffix="Cardiovascular Disease Death")
    results_mace = perform_survival_analysis(df_cluster, outcome_type="mace", title_suffix="Major Adverse Cardiovascular Events")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(22, 18))
    ax1, ax2, ax3, ax4 = axes.flatten()

    plot_single_km_curve(ax1, results_allcause, title_suffix="All-cause Mortality")
    ax1.text(-0.20, 1.05, "a", transform=ax1.transAxes, fontsize=20, fontweight="bold", va="bottom")

    plot_single_km_curve(ax2, results_chd, title_suffix="Fatal Coronary Heart Disease")
    ax2.text(-0.20, 1.05, "b", transform=ax2.transAxes, fontsize=20, fontweight="bold", va="bottom")

    plot_single_km_curve(ax3, results_cvd, title_suffix="Cardiovascular Disease Death")
    ax3.text(-0.20, 1.05, "c", transform=ax3.transAxes, fontsize=20, fontweight="bold", va="bottom")

    plot_single_km_curve(ax4, results_mace, title_suffix="Major Adverse Cardiovascular Events")
    ax4.text(-0.20, 1.05, "d", transform=ax4.transAxes, fontsize=20, fontweight="bold", va="bottom")

    plt.subplots_adjust(bottom=0.18, top=0.95, left=0.20, right=0.95, wspace=0.30, hspace=0.50)

    combined_path = os.path.join(OUTPUT_DIR, "shhs_km_curves_combined_4plots.png")
    plt.savefig(combined_path, dpi=800, bbox_inches="tight", facecolor="white")
    print(f"\nCombined KM curves (four panels with tables, 800 DPI) saved to: {combined_path}")

    # Save individual plots.
    plot_km_curve_single(results_allcause, "All-cause Mortality", os.path.join(OUTPUT_DIR, "shhs_km_curve_allcause.png"))
    plot_km_curve_single(results_chd, "Fatal Coronary Heart Disease", os.path.join(OUTPUT_DIR, "shhs_km_curve_chd.png"))
    plot_km_curve_single(results_cvd, "Cardiovascular Disease Death", os.path.join(OUTPUT_DIR, "shhs_km_curve_cvd.png"))
    plot_km_curve_single(results_mace, "Major Adverse Cardiovascular Events", os.path.join(OUTPUT_DIR, "shhs_km_curve_mace.png"))
