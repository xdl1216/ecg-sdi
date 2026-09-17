import os
import glob
import numpy as np
import pandas as pd
from scipy.stats import skew
import antropy as ant

# Configuration
INPUT_FOLDER = "outputs/predictions/shhs"  # Replace with the input directory.
OUTPUT_FILE = "outputs/biomarkers/shhs_sdi_features.csv"
SDI_COL = "depth_score_norm"
STAGE_COL = "depth_label" # Column containing stage labels

def calculate_single_file_features(file_path):
    'Extract SDI biomarkers from one CSV file.'
    try:
        df = pd.read_csv(file_path)
        
        # Check required columns.
        if SDI_COL not in df.columns:
            print(f"Skipping {file_path}: missing column {SDI_COL}")
            return None
        
        ts = df[SDI_COL]
        # REM metrics are NaN when stage labels are unavailable.
        staging = df[STAGE_COL] if STAGE_COL in df.columns else None

        # 1. Time-domain features (TIME)
        pos = np.arange(len(ts))
        area_trapz = np.trapz(ts, pos)
        auc_posit = area_trapz / len(ts) # AP

        cv = np.std(ts) / (np.mean(ts) + 1e-6) # Avoid division by zero.

        # Low-depth proportions at different thresholds
        # RB: threshold 0.2
        ratio_below_02 = (ts < 0.2).mean() 
        
        # RB03: threshold 0.3
        ratio_below_03 = (ts < 0.3).mean() 
        # ---------------------------------------

        depth_skewness = skew(ts) # SK

        # 2. Complexity features (COMPLEXITY)
        # Approximate entropy (APPe)
        app = ant.app_entropy(ts)
        # Detrended fluctuation analysis (DETRf)
        detrended = ant.detrended_fluctuation(ts)

        # 3. REM-specific metrics
        mean_rem_depth = np.nan
        rem_to_total_ratio = np.nan

        if staging is not None:
            # Stage 4 denotes REM.
            rem_mask = (staging == 4) | (staging == 'R') | (staging == 'REM')
            rem_epochs = ts[rem_mask]
            
            # Exclude Wake when calculating total sleep time (0, W, or Wake).
            wake_mask = (staging == 0) | (staging == 'W') | (staging == 'Wake')
            total_sleep_mask = ~wake_mask
            total_sleep_epochs = total_sleep_mask.sum()

            mean_rem_depth = rem_epochs.mean() if len(rem_epochs) > 0 else 0
            rem_to_total_ratio = len(rem_epochs) / total_sleep_epochs if total_sleep_epochs > 0 else 0

        # Return the feature dictionary.
        return {
            'filename': os.path.basename(file_path),
            'AP': auc_posit,
            'CV': cv,
            'RB': ratio_below_02,      # Threshold 0.2
            'RB03': ratio_below_03,    # Additional threshold 0.3
            'SK': depth_skewness,
            'APPe': app,
            'DETRf': detrended,
            'MDR': mean_rem_depth,
            'PR': rem_to_total_ratio
        }

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def main():
    csv_files = glob.glob(os.path.join(INPUT_FOLDER, "*.csv"))
    print(f"Found {len(csv_files)} CSV files; extracting biomarkers...")

    all_results = []
    
    for i, file in enumerate(csv_files):
        print(f"[{i+1}/{len(csv_files)}] Processing: {os.path.basename(file)}")
        feat = calculate_single_file_features(file)
        if feat:
            all_results.append(feat)

    if all_results:
        # Aggregate and save.
        final_df = pd.DataFrame(all_results)
        final_df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
        print("-" * 30)
        print(f"Extracted biomarkers from {len(all_results)} files.")
        print(f"Results saved to: {OUTPUT_FILE}")
    else:
        print('No features were extracted.')

if __name__ == "__main__":
    main()
