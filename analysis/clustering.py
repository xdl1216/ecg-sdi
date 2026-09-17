import pandas as pd
import numpy as np
import os
import re
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy import stats

# ==========================================
# 0. Plot style configuration
# ==========================================
PLOT_STYLE = {
    # Colors
    'or_color': '#F58C86',      # OR marker color for clinical outcomes (red/orange)
    'd_color': '#389AB3',       # Cohen's d marker color for continuous variables (blue)
    
    # Marker sizes for stars and circles
    'or_marker_size': 10,        # OR star marker size
    'd_marker_size': 10,         # Cohen's d circle marker size
    
    # Error-bar line widths
    'or_line_width': 1.8,       # OR error-bar width
    'd_line_width': 1.8,        # Cohen's d error-bar width
    'cap_size': 3.0             # Error-bar cap size
}

# ==========================================
# 1. Paths and configurable features
# ==========================================
# Shared base directory
BASE_DATA_DIR = "data/clinical"
OUTPUT_DIR = "outputs/clustering"

# Edit this list to select clustering features; statistics and plots follow the selection.
sdi_cluster_features = ['AP', 'RB', 'CV', 'SK', 'APPe', 'DETRf', 'MDR', 'PR']

# Plot label mapping
feature_mapping = {
    'age': 'Age', 'age_clean': 'Age', 'bmi': 'BMI', 'bmi_clean': 'BMI',
    'se': 'SE', 'sl': 'SL',
    'AP': 'AP', 'RB': 'RB', 'MDR': 'MDR', 'PR': 'PR', 'CV': 'CV', 'SK': 'SK',
    'APPe': 'APPe', 'DETRf': 'DETRf',
    'sex': 'Sex', 'sex_clean': 'Sex', 'ahi_binary': 'Sleep Apnea', 
    'htn_binary': 'Hypertension', 'diabetes_binary': 'Diabetes', 'cvd_binary': 'CVD',
    'poor_sleep': 'Poor Sleep Quality', 'insomnia': 'Insomnia'
}

# Generate the Y-axis order from the selected features.
# Keep the group structure consistent for different feature selections.
def generate_dynamic_y_order(selected_sdi_features):
    # 1. Keep clinical outcomes and sex at the bottom.
    order = ['Hypertension', 'CVD', 'Diabetes', 'Insomnia', 'Poor Sleep Quality', 'Sleep Apnea', 'Sex']
    order.append('Outcomes_Header') # First separator
    
    # 2. Insert selected SDI features in the predefined display order.
    # Preferred feature ordering
    ideal_sdi_order = ['DETRf', 'APPe', 'PR', 'MDR', 'SK', 'AP', 'CV', 'RB']
    # Keep only selected features.
    active_sdi_order = [f for f in ideal_sdi_order if f in selected_sdi_features]
    
    order.extend(active_sdi_order)
    
    # Add a heading and separator only when SDI features are selected.
    if len(active_sdi_order) > 0:
        order.append('SDI Features_Header') # Second separator
        
    # 3. Keep baseline characteristics at the top.
    order.extend(['SL', 'SE', 'BMI', 'Age'])
    
    return order

# Generate the final Y-axis order.
GLOBAL_Y_ORDER = generate_dynamic_y_order(sdi_cluster_features)

# ==========================================
# 2. Data loaders (SHHS, CFS, MrOS)
# ==========================================
def load_shhs_data():
    df_baseline = pd.read_csv(os.path.join(BASE_DATA_DIR, 'shhs1-dataset-0.20.0.csv'), low_memory=False)
    
    cvd_file_path = os.path.join(BASE_DATA_DIR, 'shhs-cvd-summary-dataset-0.19.0.csv')
    if not os.path.exists(cvd_file_path):
        cvd_file_path = os.path.join(BASE_DATA_DIR, 'shhs-cvd-summary-dataset-0.20.0.csv')
    df_cvd = pd.read_csv(cvd_file_path, low_memory=False)
    
    sdi_features_path = os.path.join(BASE_DATA_DIR, 'shhs_sdi_features.csv')
    df_features = pd.read_csv(sdi_features_path)
    
    def extract_id_from_filename(filename):
        if pd.isna(filename): return None
        filename_str = str(filename).lower()
        if 'shhs2' in filename_str: return None
        match = re.search(r'shhs1-(\d+)', filename_str)
        return match.group(1) if match else None
    
    df_features['nsrrid'] = df_features['filename'].apply(extract_id_from_filename)
    df_features = df_features.dropna(subset=['nsrrid'])
    
    df_baseline['nsrrid'] = df_baseline['nsrrid'].astype(str)
    df_cvd['nsrrid'] = df_cvd['nsrrid'].astype(str)
    df_features['nsrrid'] = df_features['nsrrid'].astype(str)
    
    df = pd.merge(df_baseline, df_cvd, on='nsrrid', how='inner')
    df = pd.merge(df, df_features, on='nsrrid', how='inner')
    
    for col, new_col in [('age_s1', 'age_clean'), ('bmi_s1', 'bmi_clean')]:
        if col in df.columns: df[new_col] = pd.to_numeric(df[col], errors='coerce')
        elif f"{col}_x" in df.columns: df[new_col] = pd.to_numeric(df[f"{col}_x"], errors='coerce')
    
    df['se'] = pd.to_numeric(df.get('slpeffp'), errors='coerce')
    df['sl'] = pd.to_numeric(df.get('slplatp'), errors='coerce')
    
    if 'gender' in df.columns: df['sex_clean'] = np.where(df['gender'] == 1, 1, 0)
    elif 'gender_x' in df.columns: df['sex_clean'] = np.where(df['gender_x'] == 1, 1, 0)
    
    df['cvd_binary'] = np.where(pd.to_numeric(df.get('any_cvd'), errors='coerce').fillna(0) == 1, 1, 0)
    df['htn_binary'] = np.where(pd.to_numeric(df.get('htnderv_s1'), errors='coerce').fillna(0) == 1, 1, 0)
    df['diabetes_binary'] = np.where(pd.to_numeric(df.get('parrptdiab'), errors='coerce').fillna(0) == 1, 1, 0)
    df['ahi_binary'] = np.where(pd.to_numeric(df.get('ahi_a0h4'), errors='coerce') >= 5, 1, 0)
    df['ahi_value'] = pd.to_numeric(df.get('ahi_a0h4'), errors='coerce').fillna(0)
    
    df['poor_sleep'] = ((pd.to_numeric(df.get('ltdp10'), errors='coerce') <= 2) & 
                        (pd.to_numeric(df.get('rest10'), errors='coerce') <= 2)).astype(int).fillna(0)
    df['insomnia'] = (pd.to_numeric(df.get('diffa10'), errors='coerce') >= 1).astype(int).fillna(0)
    return df

def load_cfs_data():
    df_baseline = pd.read_csv(os.path.join(BASE_DATA_DIR, 'cfs-visit5-dataset-0.7.0.csv'))
    sdi_features_path = os.path.join(BASE_DATA_DIR, 'cfs_sdi_features.csv')
    df_features = pd.read_csv(sdi_features_path)
    
    def extract_id_from_filename(filename):
        if pd.isna(filename): return None
        match = re.search(r'cfs-visit5-(\d+)', str(filename))
        return match.group(1) if match else None
        
    df_features['nsrrid'] = df_features['filename'].apply(extract_id_from_filename)
    df_features = df_features.dropna(subset=['nsrrid'])
    
    df_baseline['nsrrid'] = df_baseline['nsrrid'].astype(str)
    df_features['nsrrid'] = df_features['nsrrid'].astype(str)
    
    df = pd.merge(df_baseline, df_features, on='nsrrid', how='inner')
    
    df['age_clean'] = df.get('age')
    df['bmi_clean'] = df.get('bmi')
    df['se'] = pd.to_numeric(df.get('slpeffp'), errors='coerce')
    df['sl'] = pd.to_numeric(df.get('slplatp'), errors='coerce')
    df['sex_clean'] = np.where(df.get('sex') == 1, 1, 0)
    
    df['htn_binary'] = df.get('htn').fillna(0).astype(int)
    df['diabetes_binary'] = df.get('diadiag').fillna(0).astype(int)
    df['cvd_binary'] = df.get('cvd').fillna(0).astype(int)
    
    df['ahi_binary'] = np.where(df.get('ahi_a0h4', pd.Series([0]*len(df))) >= 5, 1, 0)
    df['ahi_value'] = df.get('ahi_a0h4', 0)
    
    df['poor_sleep'] = ((pd.to_numeric(df.get('slpqua'), errors='coerce') >= 5) & 
                        (pd.to_numeric(df.get('desslp'), errors='coerce') >= 4)).astype(int).fillna(0)
    df['insomnia'] = ((pd.to_numeric(df.get('easlp'), errors='coerce') > 4) & 
                      (pd.to_numeric(df.get('difbak'), errors='coerce') == 1)).astype(int).fillna(0)
    return df

def load_mros_data():
    df_baseline = pd.read_csv(os.path.join(BASE_DATA_DIR, 'mros-visit1-dataset-0.6.0.csv'), low_memory=False)
    sdi_features_path = os.path.join(BASE_DATA_DIR, 'mros_sdi_features.csv')
    df_features = pd.read_csv(sdi_features_path)
    
    def extract_id_from_filename(filename):
        if pd.isna(filename): return None
        match = re.search(r'mros-visit\d+-([a-z]{2}\d+)', str(filename).lower())
        return match.group(1) if match else None
        
    df_features['nsrrid'] = df_features['filename'].apply(extract_id_from_filename)
    df_features = df_features.dropna(subset=['nsrrid'])
    
    df_baseline['nsrrid'] = df_baseline['nsrrid'].astype(str).str.lower()
    df_features['nsrrid'] = df_features['nsrrid'].astype(str)
    
    df = pd.merge(df_baseline, df_features, on='nsrrid', how='inner')
    
    df['age_clean'] = pd.to_numeric(df.get('vsage1'), errors='coerce')
    df['bmi_clean'] = pd.to_numeric(df.get('hwbmi'), errors='coerce')
    df['se'] = pd.to_numeric(df.get('poslpeff'), errors='coerce')
    df['sl'] = pd.to_numeric(df.get('posllatp'), errors='coerce')
    
    if 'gender' in df.columns: df['sex_clean'] = np.where(df['gender'] == 2, 1, 0)
    
    df['htn_binary'] = np.where(pd.to_numeric(df.get('mhbp'), errors='coerce').fillna(0) == 1, 1, 0)
    df['diabetes_binary'] = np.where(pd.to_numeric(df.get('mhdiab'), errors='coerce').fillna(0) == 1, 1, 0)
    df['ahi_binary'] = np.where(pd.to_numeric(df.get('poahi3'), errors='coerce') >= 5, 1, 0)
    df['ahi_value'] = pd.to_numeric(df.get('poahi3'), errors='coerce').fillna(0)
    
    df['poor_sleep'] = ((pd.to_numeric(df.get('poxqual1'), errors='coerce') <= 2) & 
                        (pd.to_numeric(df.get('poxqual3'), errors='coerce') <= 2)).astype(int).fillna(0)
    df['insomnia'] = (pd.to_numeric(df.get('poxfall'), errors='coerce') > 40).astype(int).fillna(0)
    return df

# ==========================================
# 3. Statistics with configurable columns
# ==========================================
def run_unified_stats(df_c, dataset_name, n_boot=500):
    stats_list = []
    
    # Align groups using AHI or a composite score.
    if 'ahi_value' in df_c.columns and df_c['ahi_value'].sum() > 0:
        if df_c.groupby('subtype')['ahi_value'].mean().idxmax() == 0:
            df_c['subtype'] = 1 - df_c['subtype']
    else:
        align_features = [f for f in sdi_cluster_features if f in df_c.columns]
        if len(align_features) >= 2:
            scaled = StandardScaler().fit_transform(df_c[align_features].fillna(df_c[align_features].mean()))
            if len(align_features) >= 4:
                df_c['sqs'] = scaled[:, 0] + scaled[:, 1] + scaled[:, 2] - scaled[:, 3]
            else:
                df_c['sqs'] = np.sum(scaled, axis=1)
            if df_c.groupby('subtype')['sqs'].mean().idxmax() == 0:
                df_c['subtype'] = 1 - df_c['subtype']
                
    # Continuous variables: Cohen's d for available features
    possible_cont = ['age_clean', 'bmi_clean', 'se', 'sl'] + sdi_cluster_features
    cont_vars = [v for v in possible_cont if v in df_c.columns]
    
    for var in cont_vars:
        g1 = pd.to_numeric(df_c[df_c['subtype'] == 1][var], errors='coerce').dropna().values
        g0 = pd.to_numeric(df_c[df_c['subtype'] == 0][var], errors='coerce').dropna().values
        if len(g1) < 2 or len(g0) < 2: continue
        
        mean1, mean0 = np.mean(g1), np.mean(g0)
        var1, var0 = np.var(g1, ddof=1), np.var(g0, ddof=1)
        pstd = np.sqrt(((len(g1)-1)*var1 + (len(g0)-1)*var0) / (len(g1)+len(g0)-2))
        d_orig = (mean1 - mean0) / pstd if pstd != 0 else 0.0
        
        boot_ds = []
        np.random.seed(42)
        for _ in range(n_boot):
            b1 = np.random.choice(g1, len(g1), True)
            b0 = np.random.choice(g0, len(g0), True)
            pstd_b = np.sqrt(((len(b1)-1)*np.var(b1, ddof=1) + (len(b0)-1)*np.var(b0, ddof=1)) / (len(b1)+len(b0)-2))
            if pstd_b > 0: boot_ds.append((np.mean(b1) - np.mean(b0)) / pstd_b)
            
        d_low, d_high = np.percentile(boot_ds, [2.5, 97.5]) if len(boot_ds) > 0 else (d_orig, d_orig)
        stats_list.append({'Variable': feature_mapping.get(var, var), 'Type': 'd', 'Val': d_orig, 'Low': d_low, 'High': d_high})

    # Categorical variables: odds ratios
    possible_cat = [
        ('sex_clean', 'Sex'), ('ahi_binary', 'Sleep Apnea'), ('poor_sleep', 'Poor Sleep Quality'),
        ('insomnia', 'Insomnia'), ('diabetes_binary', 'Diabetes'), ('cvd_binary', 'CVD'), ('htn_binary', 'Hypertension')
    ]
    
    for col, label in possible_cat:
        if col not in df_c.columns: continue
        if dataset_name == 'MROS' and col == 'sex_clean': continue
        
        covar_cols = ['age_clean', 'bmi_clean', 'subtype']
        if 'sex_clean' in df_c.columns and col != 'sex_clean': covar_cols.append('sex_clean')
        
        temp = df_c[covar_cols + [col]].dropna()
        if len(temp) < 10 or len(np.unique(temp[col])) < 2: continue
        
        y = temp[col].values.ravel()
        X = temp[covar_cols].values
        
        try:
            lr = LogisticRegression(max_iter=1000, random_state=42).fit(X, y)
            subtype_idx = covar_cols.index('subtype')
            or_orig = np.exp(lr.coef_[0][subtype_idx])
            
            boot_ors = []
            np.random.seed(42)
            for _ in range(n_boot):
                temp_b = temp.sample(frac=1, replace=True)
                if len(np.unique(temp_b[col])) < 2: continue
                try:
                    lr_b = LogisticRegression(max_iter=1000).fit(temp_b[covar_cols].values, temp_b[col].values.ravel())
                    boot_ors.append(np.exp(lr_b.coef_[0][subtype_idx]))
                except: continue
                
            l, h = np.percentile(boot_ors, [2.5, 97.5]) if len(boot_ors) > 0 else (or_orig, or_orig)
            stats_list.append({'Variable': label, 'Type': 'OR', 'Val': or_orig, 'Low': l, 'High': h})
        except: pass

    return pd.DataFrame(stats_list)

# ==========================================
# 4. Combined forest plot
# ==========================================
def plot_combined_forest(stats_dict):
    fig, axes = plt.subplots(1, 3, figsize=(20, 10), sharey=True)
    datasets = ['SHHS', 'CFS', 'MROS']
    
    # Compute the Y-coordinate mapping.
    y_labels = []
    y_pos_map = {}
    
    for idx, var in enumerate(GLOBAL_Y_ORDER):
        y_pos_map[var] = idx
        if 'Header' in var:
            name = var.replace('_Header', '')
            y_labels.append(name)
        elif var in sdi_cluster_features or \
             var in ['Hypertension', 'CVD', 'Diabetes', 'Insomnia', 'Poor Sleep Quality', 'Sleep Apnea', 'Sex']:
            y_labels.append('    ' + var) # Indent entries within groups.
        else:
            y_labels.append(var)
            
    # Find Y coordinates of group separators.
    outcomes_separator_y = y_pos_map.get('Outcomes_Header', None)
    sdi_separator_y = y_pos_map.get('SDI Features_Header', None)

    for i, ds_name in enumerate(datasets):
        ax1 = axes[i]
        ax2 = ax1.twiny()
        df_stats = stats_dict[ds_name]
        
        for _, row in df_stats.iterrows():
            var_name = row['Variable']
            if var_name not in y_pos_map: continue
            
            y_idx = y_pos_map[var_name]
            val, low, high = row['Val'], row['Low'], row['High']
            err_low = val - low
            err_high = high - val
            
            if row['Type'] == 'OR':
                ax1.errorbar(val, y_idx, xerr=[[err_low], [err_high]],
                             fmt='*', color=PLOT_STYLE['or_color'], 
                             capsize=PLOT_STYLE['cap_size'], 
                             capthick=PLOT_STYLE['or_line_width'], 
                             linewidth=PLOT_STYLE['or_line_width'], 
                             markersize=PLOT_STYLE['or_marker_size'])
            else: # Cohen's d
                ax2.errorbar(val, y_idx, xerr=[[err_low], [err_high]],
                             fmt='o', color=PLOT_STYLE['d_color'], 
                             capsize=PLOT_STYLE['cap_size'], 
                             capthick=PLOT_STYLE['d_line_width'], 
                             linewidth=PLOT_STYLE['d_line_width'], 
                             markersize=PLOT_STYLE['d_marker_size'])
                
        # Shared axis limits
        ax1.set_xlim(0.5, 3.5)
        # Configurable Y axis
        # if "SHHS" in df_stats:
        # elif "CFS" in df_stats:
        # else:
        ax2.set_xlim(-2.0, 2.5)
        
        # Draw reference lines and group separators.
        y_min_plot, y_max_plot = -1, len(GLOBAL_Y_ORDER) 
        
        if outcomes_separator_y is not None:
            ax1.axhline(outcomes_separator_y, color='black', linestyle='-', linewidth=2, alpha=0.9)
            separator_ratio = (outcomes_separator_y - y_min_plot) / (y_max_plot - y_min_plot)
            ax1.axvline(1, color='gray', linestyle='--', linewidth=1.5, alpha=0.8, ymin=0, ymax=separator_ratio)
            ax2.axvline(0, color='gray', linestyle='--', linewidth=1.5, alpha=0.8, ymin=separator_ratio, ymax=1)
        else:
            # Handle a missing separator.
            ax1.axvline(1, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)
            ax2.axvline(0, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)

        if sdi_separator_y is not None:
            ax1.axhline(sdi_separator_y, color='black', linestyle='-', linewidth=2, alpha=0.9)
        
        # Axis labels
        ax1.set_xlabel("Odds Ratio", fontsize=14, fontweight='bold')
        ax2.set_xlabel("Cohen's d", fontsize=14, fontweight='bold')
        ax1.set_title(ds_name, fontsize=18, fontweight='bold', pad=25)
        
        # Arrow annotations below the plot
        ax1.annotate('', xy=(0.05, -0.06), xycoords='axes fraction', xytext=(0.30, -0.06),
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
        ax1.text(0.175, -0.09, 'Normal Sleep', transform=ax1.transAxes, ha='center', fontsize=12, fontweight='bold')
        
        ax1.annotate('', xy=(0.95, -0.06), xycoords='axes fraction', xytext=(0.70, -0.06),
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
        ax1.text(0.825, -0.09, 'Disturbed Sleep', transform=ax1.transAxes, ha='center', fontsize=12, fontweight='bold')

        # Style the plot borders.
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax1.grid(False)
        ax2.grid(False)
        
        # Show and format Y-axis labels only in the first column (SHHS).
        if i == 0:
            ax1.set_yticks(range(len(GLOBAL_Y_ORDER)))
            ax1.set_yticklabels(y_labels, fontsize=14)
            for label in ax1.get_yticklabels():
                if label.get_text().strip() in ['Outcomes', 'SDI Features']:
                    label.set_fontweight('bold')
        else:
            ax1.tick_params(axis='y', left=False)

    plt.subplots_adjust(wspace=0.1, bottom=0.15)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, 'combined_forest_plot.png')
    plt.savefig(out_path, dpi=800, bbox_inches='tight')
    print(f"\nCombined forest plot saved to: {out_path}")
    plt.close()

# ==========================================
# 5. Main workflow
# ==========================================
if __name__ == "__main__":
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    
    loaders = [
        ('SHHS', load_shhs_data),
        ('CFS', load_cfs_data),
        ('MROS', load_mros_data)
    ]
    
    final_stats_dict = {}
    
    for name, loader in loaders:
        print(f"\n[{name}] Loading and preprocessing data...")
        try:
            df = loader()
            
            # Select available features.
            avail_sdi = [f for f in sdi_cluster_features if f in df.columns]
            df_c = df.dropna(subset=avail_sdi).copy()
            
            # Gaussian mixture clustering
            X = StandardScaler().fit_transform(df_c[avail_sdi])
            df_c['subtype'] = GaussianMixture(n_components=2, random_state=42).fit_predict(X)
            
            print(f"[{name}] Calculating statistics (500 bootstrap samples)...")
            stats_df = run_unified_stats(df_c, name, n_boot=500)
            final_stats_dict[name] = stats_df
            print(f"[{name}] Statistics complete.")
        except Exception as e:
            print(f"[{name}] Processing failed: {e}")

    # Combine results after processing all three cohorts.
    print('Creating the combined forest plot...')
    plot_combined_forest(final_stats_dict)
