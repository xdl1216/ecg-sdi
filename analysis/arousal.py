import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression

# 1. Configure paths.
# Set this path for your environment.
INPUT_FOLDER = "outputs/arousal_aligned/mros"  
SDI_COL = "depth_score_norm"
AROUSAL_COL = "arousal_p"

def analyze_fixed_width_with_ci():
    # Find CSV files.
    csv_files = glob.glob(os.path.join(INPUT_FOLDER, "*.csv"))
    print(f">>> Found {len(csv_files)} files; processing...")
    
    all_data_list = []

    for file in csv_files:
        try:
            df = pd.read_csv(file)
            if SDI_COL not in df.columns or AROUSAL_COL not in df.columns:
                continue
            
            # Calculate each participant's SDI decrease: previous epoch minus current epoch.
            df['delta_sdi'] = df[SDI_COL].shift(1) - df[SDI_COL]
            valid_df = df.dropna(subset=['delta_sdi', AROUSAL_COL]).copy()
            
            # Clip decreases to [0, 1].
            valid_df['delta_sdi'] = valid_df['delta_sdi'].clip(0, 1) 
            all_data_list.append(valid_df[['delta_sdi', AROUSAL_COL]])
        except Exception as e:
            print(f"Error processing {os.path.basename(file)}: {e}")

    if not all_data_list:
        print('No valid data were found.')
        return

    full_df = pd.concat(all_data_list).reset_index(drop=True)
    print(f">>> Total pooled sample count: {len(full_df)}")

    # 2. Equal-width binning
    # Ten equal-width intervals from 0 to 1, with width 0.1
    bins = np.linspace(0, 1, 11)
    full_df['fixed_bin'] = pd.cut(full_df['delta_sdi'], bins=bins, include_lowest=True)

    # Calculate a 95% confidence interval.
    # 95% CI = 1.96 * standard deviation / sqrt(sample count)
    def get_ci95(x):
        if len(x) < 2: return 0
        return 1.96 * (np.std(x, ddof=1) / np.sqrt(len(x)))

    # Aggregate mean X, mean Y, confidence intervals, and sample counts.
    fixed_stats = full_df.groupby('fixed_bin', observed=True).agg(
        mean_x=('delta_sdi', 'mean'),
        mean_y=(AROUSAL_COL, 'mean'),
        y_ci=(AROUSAL_COL, get_ci95),
        sample_count=('delta_sdi', 'count')
    ).reset_index()

    # Drop empty bins.
    fixed_stats = fixed_stats.dropna(subset=['mean_x', 'mean_y'])

    # 3. Linear regression
    X_reg = fixed_stats['mean_x'].values.reshape(-1, 1)
    y_reg = fixed_stats['mean_y'].values
    model = LinearRegression().fit(X_reg, y_reg)
    r_val, _ = pearsonr(fixed_stats['mean_x'], fixed_stats['mean_y'])

    # 4. Plotting
    plt.figure(figsize=(10, 7))
    
    # Plot bin means and 95% confidence intervals.
    plt.errorbar(fixed_stats['mean_x'], fixed_stats['mean_y'], 
                 yerr=fixed_stats['y_ci'], 
                 fmt='o', 
                 color='#F8766D', 
                 markersize=10,      # Red marker diameter
                 ecolor='#82C0E9', 
                 elinewidth=8,       # Vertical error-bar line width
                 capsize=6,          # Error-bar cap width
                 capthick=4,         # Error-bar cap thickness
                 label='Binned Mean (95% CI)')
    
    # Draw the fitted line as a gray dashed line.
    x_range = np.linspace(0, 1, 100).reshape(-1, 1)
    plt.plot(x_range, model.predict(x_range), color='#BBBBBB', linestyle='--', label='Linear Fit')

    plt.xlabel("Decrease in sleep depth", fontsize=16)
    plt.ylabel("Duration of arousal", fontsize=16)
    plt.title(f"Arousal Relationship", fontsize=16)
    plt.xlim(-0.05, 1.05)
    plt.ylim(-0.05, 0.6)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    # Annotate the regression equation.
    stats_text = f"y = {model.coef_[0]:.2f}x + {model.intercept_:.2f}\nPearson r = {r_val:.4f}"
    plt.text(0.70, 0.05, stats_text, transform=plt.gca().transAxes, 
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='#CCCCCC'), fontsize=16)

    plt.legend()
    plt.tight_layout()
    plt.savefig("mros1_fixed_width_ci_plot.png", dpi=800)
    plt.show()

    print(f">>> Analysis complete. Correlation r: {r_val:.4f}")
    print(fixed_stats[['fixed_bin', 'sample_count', 'mean_y']])

if __name__ == "__main__":
    analyze_fixed_width_with_ci()
