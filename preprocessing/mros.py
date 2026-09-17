import os
import numpy as np
from tqdm import tqdm
import mne
import xmltodict

# Count extracted channels.
extracted_channels = {}

def preprocess_signal(signal, sfreq):
    # Band-pass filter: 0.5-40 Hz
    signal = mne.filter.filter_data(signal, sfreq, l_freq=0.5, h_freq=40, verbose=False)
    
    # Remove linear baseline drift.
    signal = signal - np.polyval(np.polyfit(np.arange(len(signal)), signal, 1), np.arange(len(signal)))

    # Z-score using the central 95% of signal values.
    lower_bound = np.percentile(signal, 2.5)
    upper_bound = np.percentile(signal, 97.5)
    trimmed_signal = signal[(signal >= lower_bound) & (signal <= upper_bound)]
    mean = np.mean(trimmed_signal)
    std = np.std(trimmed_signal)
    signal = (signal - mean) / std
    
    # Normalize amplitude to [-1, 1].
    min_val = np.min(signal)
    max_val = np.max(signal)
    signal = 2 * (signal - min_val) / (max_val - min_val) - 1
    
    return signal

def extract(data_file, anno_file):
    # Start channel fallback handling.
    
    # Define channel priority.
    channel_priorities = ['ECGR', 'ECG R', 'ECG']
    raw_data = None # Initialize raw_data to None.

    # Try channels in priority order.
    for ch_name in channel_priorities:
        try:
            # Load the EDF with the requested channel.
            # Catch ValueError when MNE cannot find the requested channel.
            raw_data = mne.io.read_raw_edf(data_file, preload=True, verbose=False, include=[ch_name])
            
            # Stop searching after a successful read.
            print(f"Found channel in {os.path.basename(data_file)}: '{ch_name}'")
            break
        except ValueError:
            # Continue to the next channel after ValueError.
            print(f"File {os.path.basename(data_file)}: channel '{ch_name}' not found; trying the next channel...")
            continue
        except Exception as e:
            # Catch other errors, such as a damaged file.
            with open("error_mros.txt", 'a+') as f:
                f.write(f"Fatal error reading {data_file}: {e}\n")
            return [], [], [], [] # Return immediately after a fatal read error.

    # Check that a channel was loaded after trying the candidates.
    if raw_data is None or len(raw_data.ch_names) == 0:
        # None indicates that no preferred channel was found.
        with open("error_mros.txt", 'a+') as f:
            f.write(f"File {data_file}: no preferred ECG channel found among {channel_priorities}\n")
        return [], [], [], []
    
    # End channel fallback handling.
    
    # Record the extracted channel.
    channel_name = raw_data.ch_names[0]
    if channel_name not in extracted_channels:
        extracted_channels[channel_name] = 0
    extracted_channels[channel_name] += 1

    raw_data.resample(sfreq=100)
    sf = raw_data.info["sfreq"]
    
    # Convert the signal to microvolts.
    signal_uV = raw_data.get_data(picks=[raw_data.ch_names[0]], units='uV').flatten()
    
    # Preprocess the signal.
    preprocessed_signal = preprocess_signal(signal_uV, sf)
    raw_data._data = preprocessed_signal.reshape(1, -1)

    try:
        with open(anno_file, 'r') as f:
            xml_text = f.read()
        json_text = xmltodict.parse(xml_text)
        events_list = dict(json_text)['PSGAnnotation']["ScoredEvents"]['ScoredEvent']
    except Exception as e:
        with open("error_mros.txt", 'a+') as f:
            f.write(f"Error reading annotation file: {anno_file} - {str(e)}\n")
        return [], [], [], []

    sleep_stages = []
    arousal_events = []
    respiratory_events = []

    for event in events_list:
        event_type = event["EventType"]
        event_concept = event["EventConcept"]
        event_start = float(event["Start"])
        event_duration = float(event["Duration"])
        
        # Extract sleep-stage annotations.
        if event_type == "Stages|Stages":
            sleep_stages.append((event_start, event_duration, event_concept))
        
        # Extract arousal events.
        if 'Arousal' in event_concept:
            arousal_events.append((event_start, event_duration))
        
        # Extract respiratory events.
        if event_concept in [
            "SpO2 desaturation|SpO2 desaturation", "SpO2 artifact|SpO2 artifact",
            "Obstructive apnea|Obstructive Apnea", "Central apnea|Central Apnea",
            "Hypopnea|Hypopnea", "Mixed apnea|Mixed Apnea"
        ]:
            if event_concept == "SpO2 artifact|SpO2 artifact":
                label = 1
            elif event_concept == "SpO2 desaturation|SpO2 desaturation":
                label = 2
            elif event_concept == "Hypopnea|Hypopnea":
                label = 3
            elif event_concept == "Obstructive apnea|Obstructive Apnea":
                label = 4
            elif event_concept == "Central apnea|Central Apnea":
                label = 5
            elif event_concept == "Mixed apnea|Mixed Apnea":
                label = 6
            respiratory_events.append((event_start, event_duration, label))
    
    # Check for sleep-stage annotations before indexing.
    if not sleep_stages:
        with open("error_mros.txt", 'a+') as f:
            f.write(f"No sleep-stage events found in {anno_file}\n")
        return [], [], [], []

    # Ensure we cover the entire duration of the sleep study
    start_time = sleep_stages[0][0]
    end_time = sleep_stages[-1][0] + sleep_stages[-1][1]
    
    epochs_count = int(np.ceil((end_time - start_time) / 30))
    
    sleep_stage_labels = np.full(epochs_count, -1)  # Initialize with -1 to indicate missing data
    
    for start, duration, concept in sleep_stages:
        label_start_epoch = int((start - start_time) / 30)
        label_end_epoch = int((start + duration - start_time) / 30)
        for epoch in range(label_start_epoch, min(label_end_epoch, epochs_count)): # Keep the range within array bounds.
            if concept == 'Wake|0':
                label = 0
            elif concept == 'Stage 1 sleep|1':
                label = 1
            elif concept == 'Stage 2 sleep|2':
                label = 2
            elif concept == 'Stage 3 sleep|3':
                label = 3
            elif concept == 'Stage 4 sleep|4':
                label = 3  # Combine Stage 3 and Stage 4
            elif concept == 'REM sleep|5':
                label = 4
            else:
                label = -1 # Unknown stage
            if epoch < len(sleep_stage_labels):
                sleep_stage_labels[epoch] = label

    # Initialize arousal labels.
    arousal_labels = np.zeros(epochs_count, dtype=int)
    
    # Generate arousal labels.
    for start, duration in arousal_events:
        arousal_start_epoch = int((start - start_time) / 30)
        arousal_end_epoch = int((start + duration - start_time) / 30)
        for epoch in range(arousal_start_epoch, min(arousal_end_epoch, epochs_count)): # Corrected epoch boundary
            if epoch < len(arousal_labels):
                arousal_labels[epoch] = 1

    # Initialize respiratory labels.
    respiratory_labels = np.zeros(epochs_count, dtype=int)

    # Generate respiratory labels.
    for start, duration, label in respiratory_events:
        respiratory_start_epoch = int((start - start_time) / 30)
        respiratory_end_epoch = int((start + duration - start_time) / 30)
        for epoch in range(respiratory_start_epoch, min(respiratory_end_epoch, epochs_count)): # Corrected epoch boundary
            if epoch < len(respiratory_labels):
                respiratory_labels[epoch] = label

    # Mark segments without valid sleep stage data
    valid_indices = sleep_stage_labels != -1
    
    # Remove the first and last 60 epochs.
    if len(valid_indices) > 120:
        valid_indices[:60] = False
        valid_indices[-60:] = False

    try:
        uV_data = raw_data._data[0].reshape(1, -1)
        # Use complete epochs when reshaping.
        total_epochs = len(uV_data[0]) // (30 * int(sf))
        x_data = uV_data[:, :total_epochs * 30 * int(sf)].reshape(total_epochs, 1, 30 * int(sf))
        
        # Align labels and signal lengths.
        min_len = min(len(x_data), len(sleep_stage_labels))
        x_data = x_data[:min_len]
        valid_indices = valid_indices[:min_len]

        y_data = sleep_stage_labels[:min_len][valid_indices]
        arousal_labels = arousal_labels[:min_len][valid_indices]
        respiratory_labels = respiratory_labels[:min_len][valid_indices]

        return x_data[valid_indices], y_data, arousal_labels, respiratory_labels
    except Exception as e:
        with open("error_mros.txt", 'a+') as f:
            f.write(f"Error processing signal: {data_file} - {str(e)} - Channels: {str(raw_data.info.ch_names)}\n")
        return [], [], [], []

if __name__ == '__main__':
    data_base_path = 'data/raw/mros/edf'
    label_base_path = 'data/raw/mros/annotations'
    save_path = 'data/epochs/mros'
    os.makedirs(save_path, exist_ok=True)
    
    # Clear the previous error log.
    if os.path.exists("error_mros.txt"):
        os.remove("error_mros.txt")

    cohort_list = ['visit1', 'visit2']
    for cohort in cohort_list:
        data_path = os.path.join(data_base_path, cohort)
        label_path = os.path.join(label_base_path, cohort)
        
        records = [f for f in os.listdir(data_path) if f.endswith('.edf')]
        annos = [x.split('.')[0]+'-nsrr.xml' for x in records]

        for i in tqdm(range(len(records)), desc=f"Processing {cohort}"):
            if os.path.exists(os.path.join(label_path, annos[i])):
                x_data, y_data, arousal_labels, respiratory_labels = extract(os.path.join(data_path, records[i]), os.path.join(label_path, annos[i]))
                if x_data is not None and len(x_data) > 0:
                    np.savez(os.path.join(save_path, records[i].split('.')[0]), x=x_data, y=y_data, arousal=arousal_labels, respiratory=respiratory_labels)

    # Print channel statistics.
    print('Channel extraction statistics')
    for channel, count in extracted_channels.items():
        print(f"Channel '{channel}': extracted {count} times")
    print("--------------------")
