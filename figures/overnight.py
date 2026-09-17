#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Paths and parameters
INPUT_DIR = "outputs/predictions/cfs" 
OUTPUT_DIR = "outputs/figures/overnight"
LABEL_FILE = "data/clinical/cfs_plot_metadata.csv" 
NUM_SAMPLES = 709
DPI = 800
RANDOM_SEED = 42  

# Utility functions

def normalize_depth_per_night(depth_score, depth_label=None, q_low=5, q_high=95):
    s = np.asarray(depth_score, dtype=np.float64)
    if depth_label is not None:
        l = np.asarray(depth_label, dtype=np.int64)
        mask = (l < 4)
    else:
        mask = None
    if mask is not None and mask.any():
        lo = np.percentile(s[mask], q_low)
        hi = np.percentile(s[mask], q_high)
    else:
        lo = np.percentile(s, q_low)
        hi = np.percentile(s, q_high)
    if hi <= lo:
        return np.clip(s - lo, 0, 1)  
    return np.clip((s - lo) / (hi - lo), 0, 1)

def stage_to_label(stage_series):
    mapping = {"W":0, "N1":1, "N2":2, "N3":3, "REM":4}
    return stage_series.fillna("W").map(mapping).astype(int)

def load_columns(df):
    cols = set(df.columns)
    if "epoch" in cols:
        epoch = df["epoch"].to_numpy()
    else:
        epoch = np.arange(len(df), dtype=int)

    if "depth_label" in cols:
        depth_label = df["depth_label"].to_numpy(dtype=np.int64)
    elif "stage" in cols:
        depth_label = stage_to_label(df["stage"])
        depth_label = depth_label.to_numpy(dtype=np.int64)
    else:
        raise ValueError('Neither depth_label nor stage is available for plotting the hypnogram.')

    if "depth_score_norm" in cols:
        sdi = df["depth_score_norm"].to_numpy(dtype=np.float64)
    elif "depth_score_norm_smooth" in cols:
        sdi = df["depth_score_norm_smooth"].to_numpy(dtype=np.float64)
    elif "depth_score" in cols:
        raw = df["depth_score"].to_numpy(dtype=np.float64)
        sdi = normalize_depth_per_night(raw, depth_label)
    else:
        raise ValueError('No depth_score_norm, depth_score_norm_smooth, or depth_score column was found.')

    return epoch, depth_label, sdi

def plot_one(csv_path, out_path, df_labels, subject_filename):
    'Plot a hypnogram above the SDI trajectory.'
    
    # 1. Load and prepare data.
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.lower() 
    epoch, dlabel, sdi = load_columns(df)
    
    # 2. Get metadata (AHI, TST, SE, AP).
    subj_str = str(subject_filename).strip()
    label_row = None
    
    # Allow partial filename matches when prefixes differ between CSV files.
    if subj_str in df_labels.index:
        label_row = df_labels.loc[subj_str]
    else:
        # Search for a matching substring.
        for idx in df_labels.index:
            if subj_str in idx or idx in subj_str:
                label_row = df_labels.loc[idx]
                break

    if label_row is not None:
        # Use the first row if multiple rows match.
        if isinstance(label_row, pd.DataFrame):
            label_row = label_row.iloc[0]
            
        ahi = float(label_row.get('ahi', np.nan))
        osa_label = float(label_row.get('osa_label', 0))
        subtype = "OSA" if osa_label == 1 else "Healthy"
        ap_val = float(label_row.get('ap', np.nan))
    else:
        ahi = np.nan
        subtype = "Unknown"
        ap_val = np.nan
        
    total_epochs = len(dlabel)
    sleep_epochs = (dlabel > 0).sum()
    tst_min = (sleep_epochs * 30) / 60.0  
    se_pct = (sleep_epochs / total_epochs) * 100.0 if total_epochs > 0 else 0
    
    # AUC: geometric area under the sleep-depth curve
    # Trapezoidal integration; the commented alternative divides by N - 1.
    if len(sdi) > 1:
        # auc_val = np.trapz(sdi) / (len(sdi) - 1)
        auc_val = np.trapz(sdi)
    else:
        auc_val = np.nan

    # 3. Prepare SDI colors.
    sdi_rem = sdi.copy()
    sdi_rem[dlabel < 4] = np.nan

    # Define colors.
    color_nrem = '#3B5BA8' # Dark blue
    color_rem = '#F0686C'  # Orange-red
    
    # 4. Prepare the hypnogram Y-axis mapping.
    hypno_map = {0: 0, 4: 1, 1: 2, 2: 3, 3: 4}
    dlabel_mapped = np.vectorize(hypno_map.get)(dlabel)
    hypno_labels = ['W', 'R', 'N1', 'N2', 'N3']
    
    # 5. Create the figure.
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(2, 1, figsize=(16, 7), sharex=True, 
                             gridspec_kw={"hspace": 0.1}) 

    # Upper panel: sleep stages
    ax_hypno = axes[0]
    ax_hypno.step(epoch, dlabel_mapped, where="mid", color='0.3', linewidth=1.8)
    ax_hypno.set_ylabel("Sleep Staging", fontsize=14)
    ax_hypno.set_yticks(range(len(hypno_labels)))
    ax_hypno.set_yticklabels(hypno_labels)
    ax_hypno.set_ylim(-0.3, len(hypno_labels) - 0.2)
    ax_hypno.set_xlim(left=epoch.min(), right=epoch.max())
    
    # Disable the grid.
    ax_hypno.grid(False)

    # Lower panel: sleep depth
    ax_sdi = axes[1]
    ax_sdi.plot(epoch, sdi, color=color_nrem, label='NREM / Wake', linewidth=1.8)
    ax_sdi.plot(epoch, sdi_rem, color=color_rem, label='REM', linewidth=1.8)
    
    ax_sdi.set_ylabel("Sleep depth", fontsize=14)
    ax_sdi.set_ylim(-0.03, 1.03)
    ax_sdi.set_xlabel("Time (Epochs)", fontsize=14)
    
    # Disable the grid.
    ax_sdi.grid(False)

    # 6. Add the title, legend, and information box.
    title = f"cfs-visit5-{subject_filename} ({subtype} subtype)"
    fig.suptitle(title, fontsize=16, weight='bold', y=0.93)

    ax_sdi.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=12)
    
    text_str = (f"TST={tst_min:.1f} min\n"
                f"SE={se_pct:.0f}%\n"
                f"AHI={ahi:.2f} $h^{{-1}}$\n"
                f"AP={ap_val:.2f}\n"
                f"AUC={auc_val:.2f}")
                
    props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='0.7')
    ax_hypno.text(1.01, 0.5, text_str, 
                  transform=ax_hypno.transAxes, 
                  fontsize=12, 
                  verticalalignment='center', 
                  bbox=props)

    # 7. Save and close.
    plt.tight_layout(rect=[0, 0, 0.9, 0.96]) 
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)

# Main workflow
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    try:
        df_labels = pd.read_csv(LABEL_FILE)
        # Strip whitespace from column names and convert to lowercase.
        df_labels.columns = df_labels.columns.str.lower().str.strip()
        
        # Convert filenames to strings and strip whitespace.
        df_labels['filename'] = df_labels['filename'].astype(str).str.strip()
        df_labels.set_index('filename', inplace=True)
        print(f"Loaded metadata: {LABEL_FILE}")
    except Exception as e:
        print(f"[Error] Loading metadata {LABEL_FILE} failed: {e}")
        return

    files = glob.glob(os.path.join(INPUT_DIR, "*.csv"))
    files.sort()

    if len(files) == 0:
        print(f"[Error] No CSV files in: {INPUT_DIR}")
        return

    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)

    sample_n = min(NUM_SAMPLES, len(files))
    picked = random.sample(files, sample_n)

    print(f"Directory {INPUT_DIR}: found {len(files)} CSV files; randomly selected {sample_n}.")
    for i, csv_path in enumerate(picked, 1):
        fname = os.path.basename(csv_path)
        base_filename = os.path.splitext(fname)[0] 
        
        out_path = os.path.join(OUTPUT_DIR, f"{base_filename}.png")
        try:
            plot_one(csv_path, out_path, df_labels, base_filename)
            print(f"[{i}/{sample_n}] Saved -> {out_path}")
        except Exception as e:
            print(f"[{i}/{sample_n}] Skipped {csv_path}; reason: {e}")

    print('Done.')

if __name__ == "__main__":
    main()
