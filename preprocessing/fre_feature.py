import numpy as np
from scipy.signal import welch
from scipy.stats import entropy
import pywt
import os
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# Preserve the feature calculations.
def compute_freq_features(signal, fs=100):
    freqs, psd = welch(signal, fs, nperseg=len(signal))
    delta_power = np.trapz(psd[(freqs >= 0.5) & (freqs < 4)], freqs[(freqs >= 0.5) & (freqs < 4)])
    theta_power = np.trapz(psd[(freqs >= 4) & (freqs < 8)], freqs[(freqs >= 4) & (freqs < 8)])
    alpha_power = np.trapz(psd[(freqs >= 8) & (freqs < 13)], freqs[(freqs >= 8) & (freqs < 13)])
    total_power = np.sum(psd)
    peak_freq = freqs[np.argmax(psd)]
    spectral_centroid = np.sum(freqs * psd) / np.sum(psd)
    spectral_bandwidth = np.sqrt(np.sum(((freqs - spectral_centroid) **2) * psd) / np.sum(psd))
    spectral_flatness = np.exp(np.mean(np.log(psd))) / np.mean(psd)
    psd_norm = psd / np.sum(psd)
    spectral_entropy = entropy(psd_norm)
    return [delta_power, theta_power, alpha_power, total_power, peak_freq, spectral_centroid,
            spectral_bandwidth, spectral_flatness, spectral_entropy]

def compute_wavelet_features(signal, wavelet='db4', level=4):
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    wavelet_features = []
    for coeff in coeffs:
        wavelet_features.append(np.sum(np.square(coeff)))
    for coeff in coeffs:
        wavelet_features.extend([
            np.mean(coeff),
            np.std(coeff),
            np.var(coeff),
            np.max(coeff),
            np.min(coeff)
        ])
    return wavelet_features

# Process one file in a worker function.
def process_single_file(args):
    input_directory, filename = args  # Arguments contain the directory and filename.
    file_path = os.path.join(input_directory, filename)
    try:
        # Skip files that already contain freq_features.
        with np.load(file_path, allow_pickle=True) as data:
            if 'freq_features' in data:
                return f"{filename} already contains freq_features; skipped"
            
            # Load arrays before closing the NPZ context manager.
            x = data['x']
            y = data['y']
            arousal = data['arousal']
            respiratory = data['respiratory']
            hypopnea = data['hypopnea']
            osa = data['osa']

        n_samples = x.shape[0]
        fs = 100
        freq_features = []
        for i in range(n_samples):
            signal = x[i, 0, :]
            freq_feat = compute_freq_features(signal, fs)
            wavelet_feat = compute_wavelet_features(signal)
            combined_feat = freq_feat + wavelet_feat
            freq_features.append(combined_feat)

        freq_features = np.array(freq_features)
        freq_features = freq_features[:, np.newaxis, :]

        # Overwrite the processed NPZ file in place.
        np.savez_compressed(file_path,
                            x=x,
                            y=y,
                            arousal=arousal,
                            respiratory=respiratory,
                            hypopnea=hypopnea,
                            osa=osa,
                            freq_features=freq_features)
        return f"{filename} processed successfully"
    except Exception as e:
        return f"{filename}: Processing failed - {e}"

# Process files in parallel.
def process_files_parallel(input_directory, max_workers=None):
    file_list = [f for f in os.listdir(input_directory) if f.endswith('.npz')]
    # Create directory-filename tuples for worker tasks.
    task_args = [(input_directory, filename) for filename in file_list]

    # Use a process pool.
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit tasks and collect futures.
        futures = [executor.submit(process_single_file, args) for args in task_args]
        # Display progress with tqdm.
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Processing in parallel {input_directory}"):
            result = future.result()
            # Optionally print per-file results; disable for large batches.
            # Optional filtering of failed or skipped files

if __name__ == '__main__':
    input_directories = [
        'data/epochs/fre_feature',
    ]

    # Set max_workers explicitly, or use all available cores by default.
    for input_dir in input_directories:
        print(f"Processing directory in parallel: {input_dir}")
        process_files_parallel(input_dir, max_workers=None)  # None selects the available CPU count.

    print('All files have been updated with freq_features.')
