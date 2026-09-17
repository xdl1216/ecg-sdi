import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from matplotlib.ticker import MultipleLocator

# Paths and configuration
FS = 100               # Sampling frequency: 100 Hz
WINDOW_SIZE = 15
OFFSET = WINDOW_SIZE // 2  # The first CSV epoch corresponds to NPZ epoch 7 (15 // 2).

# Path configuration
CSV_DIR = "outputs/predictions/cfs"
NPZ_DIR = "data/epochs/cfs"
OUT_DIR = "outputs/figures/intra_stage"

# Stage mapping
STAGE_MAP = {0: 'W', 1: 'N1', 2: 'N2', 3: 'N3', 4: 'REM'}

os.makedirs(OUT_DIR, exist_ok=True)

# Custom plot parameters

TARGET_PATIENT_ID = "000001"        # Numeric participant ID for the desired recording
TARGET_STAGE = 2                    # Stage to plot: 0 = W, 1 = N1, 2 = N2, 3 = N3, 4 = REM
TARGET_EPOCHS = [10, 20, 30]    # Three epoch indices, displayed from left to right
EPOCH_LABELS = ["Shallow", "Medium", "Deep"] # Labels for the three selected epochs

# ===================================================================

def load_data(patient_id):
    'Load the CSV predictions and NPZ waveform data.'
    csv_path = os.path.join(CSV_DIR, f"cfs-visit5-{patient_id}_features.csv")
    npz_path = os.path.join(NPZ_DIR, f"cfs-visit5-{patient_id}.npz")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"NPZ file not found: {npz_path}")
        
    df = pd.read_csv(csv_path)
    npz_data = np.load(npz_path)
    signals = npz_data['x']
    return df, signals

def get_raw_signal(signals, csv_epoch_idx):
    'Get the waveform aligned to the prediction epoch.'
    true_idx = csv_epoch_idx + OFFSET
    return signals[true_idx, 0, :]

def calculate_hr(ecg_signal, fs=100):
    'Estimate heart rate.'
    distance = int(fs * 0.4)
    prominence = np.std(ecg_signal) * 1.2 
    peaks, _ = find_peaks(ecg_signal, distance=distance, prominence=prominence)
    if len(peaks) < 2: return "--"
    mean_rr = np.mean(np.diff(peaks) / fs)
    return int(np.round(60 / mean_rr))

def setup_axis_style(ax, is_bottom=False, is_left=False):
    'Apply the red ECG grid style.'
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(is_bottom)
    ax.spines['left'].set_visible(is_left)
    
    # Grid spacing: 5 s major, 1 s minor; amplitude ticks configured below
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(0.3))
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))

    # Draw the red ECG grid.
    ax.grid(which='major', color='#ff0000', linewidth=0.6, linestyle='-') 
    ax.grid(which='minor', color='#fedfdb', linewidth=1.0, linestyle='-') 

    if is_left:
        ax.set_ylabel("ECG (mV)", fontsize=10)
        ax.tick_params(labelleft=True)
    else:
        ax.tick_params(labelleft=False, left=False)

    if is_bottom:
        ax.set_xlabel("Time (s)", fontsize=10)
        ax.tick_params(labelbottom=True)
    else:
        ax.tick_params(labelbottom=False, bottom=False) 
    
    ax.set_xlim(0, 30)
    ax.set_ylim(-0.5, 0.6) 

def plot_custom_intra_stage(df, signals, patient_id, target_stage, epoch_list, labels):
    'Plot within-stage variation for three manually selected epochs.'
    stg_name = STAGE_MAP[target_stage]
    
    # Select the three requested rows.
    rows = []
    for ep in epoch_list:
        row = df[df['epoch'] == ep]
        if len(row) == 0:
            print(f"⚠️ Warning: no data for epoch {ep}.")
            return
        rows.append(row.iloc[0])
        
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5), dpi=800)
    plt.subplots_adjust(wspace=0.1, top=0.85) 
    
    for i, (ax, row) in enumerate(zip(axes, rows)):
        epoch_idx = int(row['epoch'])
        sdi = row['depth_score_norm']
        # Show the actual stage even if a selected epoch differs from target_stage.
        actual_stg_name = STAGE_MAP[int(row['depth_label'])] 
        
        sig = get_raw_signal(signals, epoch_idx)
        hr = calculate_hr(sig, FS)
        time = np.arange(len(sig)) / FS
        
        # Draw all waveforms in black.
        ax.plot(time, sig, color='black', linewidth=0.5)
        
        # Include epoch details in the title.
        title_text = f"Epoch {epoch_idx} | {actual_stg_name} ({labels[i]}) | SDI: {sdi:.2f} | HR: {hr}"
        ax.set_title(title_text, fontsize=10, fontweight='bold', pad=10)
        setup_axis_style(ax, is_bottom=True, is_left=(i==0))
        
    fig.suptitle(f"cfs-visit5-{patient_id}: Intra-{stg_name} Stage Variability", fontsize=14, fontweight='bold', y=1.04)
    
    # Add custom to distinguish these figures from batch output.
    save_path = os.path.join(OUT_DIR, f"{patient_id}_custom_intra_{stg_name.lower()}.png")
    plt.savefig(save_path, bbox_inches='tight', facecolor='white')
    plt.show()
    plt.close(fig)
    print(f"✅ Saved custom figure: {save_path}")

# Main workflow
if __name__ == "__main__":
    print(f"🚀 Creating custom figure...")
    print(f"   Participant: {TARGET_PATIENT_ID}")
    print(f"   Target stage: {STAGE_MAP[TARGET_STAGE]}")
    print(f"   Selected epochs: {TARGET_EPOCHS}")
    
    try:
        df, signals = load_data(TARGET_PATIENT_ID)
        plot_custom_intra_stage(df, signals, TARGET_PATIENT_ID, TARGET_STAGE, TARGET_EPOCHS, EPOCH_LABELS)
    except Exception as e:
        print(f"❌ Error: {e}")
