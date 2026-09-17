import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
# Directories containing CSV files
INPUT_DIRS = [
    "outputs/predictions/cfs",
    "outputs/predictions/internal"
]

# Output figure path
OUTPUT_IMAGE_PATH = "./sleep_depth_boxplots.png"

# Sleep-stage order on the X axis
# Display REM as R to match the figure.
STAGE_ORDER = ['W', 'N1', 'N2', 'N3', 'R']

# Hex colors for W, N1, N2, N3, and R, from left to right
# Approximate colors from the reference figure
COLORS = {
    'W': '#A6A6A6',   # Gray
    'N1': '#F6E1D3',  # Pale orange
    'N2': '#E5B89C',  # Medium orange
    'N3': '#B46A58',  # Dark rust red
    'R': '#DDE4F5'    # Pale blue
}

# Load and preprocess data.
def load_and_group_data():
    'Read CSV files from the configured directories and group by SHHS, CFS, MESA, or MROS.'
    cohort_data = {
        'SHHS': [],
        'CFS': [],
        'MESA': [],
        'MROS': []
    }
    
    for d in INPUT_DIRS:
        if not os.path.exists(d):
            print(f"Warning: Directory does not exist -> {d}")
            continue
            
        for file in os.listdir(d):
            if not file.endswith('.csv'):
                continue
                
            fname = file.lower()
            # Identify the cohort, including the alternative CFS spelling.
            cohort_name = None
            if 'shhs' in fname:
                cohort_name = 'SHHS'
            elif 'cfs' in fname or 'csf' in fname:
                cohort_name = 'CFS'
            elif 'mesa' in fname:
                cohort_name = 'MESA'
            elif 'mros' in fname:
                cohort_name = 'MROS'
                
            if cohort_name:
                filepath = os.path.join(d, file)
                try:
                    # Read only required columns to reduce memory use.
                    df = pd.read_csv(filepath, usecols=['stage', 'depth_score_norm'])
                    # Replace REM with R for display.
                    df['stage'] = df['stage'].replace({'REM': 'R'})
                    cohort_data[cohort_name].append(df)
                except Exception as e:
                    print(f"Error reading {filepath}: {e}")

    # Concatenate data frames within each cohort.
    for cohort in cohort_data.keys():
        if len(cohort_data[cohort]) > 0:
            cohort_data[cohort] = pd.concat(cohort_data[cohort], ignore_index=True)
            print(f"Loaded {len(cohort_data[cohort])} rows for {cohort}")
        else:
            cohort_data[cohort] = pd.DataFrame(columns=['stage', 'depth_score_norm'])
            print(f"No data found for {cohort}")
            
    return cohort_data

# Plotting
def plot_boxplots(cohort_data):
    # Set the base font and style.
    sns.set_theme(style="ticks")
    plt.rcParams['font.family'] = 'sans-serif'
    
    # Create a 2-by-2 figure with a shared Y axis.
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(10, 7), sharey=True)
    axes = axes.flatten() # Flatten axes for iteration.
    
    # Use the reference figure's cohort order.
    plot_order = ['SHHS', 'CFS', 'MESA', 'MROS']
    
    for i, cohort in enumerate(plot_order):
        ax = axes[i]
        df = cohort_data[cohort]
        
        if not df.empty:
            # Draw the boxplot.
            # Hide outliers with showfliers=False.
            sns.boxplot(
                data=df, 
                x='stage', 
                y='depth_score_norm', 
                order=STAGE_ORDER,
                palette=COLORS,
                ax=ax,
                showfliers=False, 
                linewidth=1.2,        # Border line width
                linecolor='#505050',  # Dark gray border
            )
            
        # Bold panel title
        ax.set_title(cohort, fontweight='bold', fontsize=12)
        
        # Show axis labels only on the left and bottom panels.
        if i % 2 == 0:
            ax.set_ylabel('Sleep Depth', fontsize=11)
        else:
            ax.set_ylabel('')
            
        if i >= 2:
            ax.set_xlabel('Sleep Stage', fontsize=11)
        else:
            ax.set_xlabel('')
            
        # Remove the top and right borders.
        sns.despine(ax=ax)
        
    # Adjust subplot spacing.
    plt.tight_layout()
    
    # Save the figure at 800 DPI.
    plt.savefig(OUTPUT_IMAGE_PATH, dpi=800, bbox_inches='tight')
    print(f"\nPlot saved successfully to: {OUTPUT_IMAGE_PATH}")
    

# Main entry point
if __name__ == "__main__":
    print("Loading data...")
    data = load_and_group_data()
    print("Generating boxplots...")
    plot_boxplots(data)
