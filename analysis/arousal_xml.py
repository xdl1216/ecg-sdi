import os
import glob
import pandas as pd
import numpy as np
import xmltodict

import os
import glob
import pandas as pd
import numpy as np
import xmltodict

def process_arousal_batch_v2(input_folder, output_folder):
    'Process XML files into arousal fractions per 30-second epoch, matching the supported NSRR arousal annotation labels.'
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    xml_files = glob.glob(os.path.join(input_folder, "*.xml"))
    print(f">>> Found {len(xml_files)} XML files; processing...")

    EPOCH_LENGTH = 30.0  # 
    epsilon = 1e-6

    # Match the supported arousal annotation labels.
    TARGET_CONCEPTS = [
        'ASDA arousal|Arousal (ASDA)', 
        'Arousal|Arousal ()',
        'Arousals|Arousals', 
        'Arousal (ASDA)'
    ]

    for xml_path in xml_files:
        try:
            with open(xml_path, 'r', encoding='utf-8') as f:
                xml_text = f.read()
            
            data_dict = xmltodict.parse(xml_text)
            events = data_dict['PSGAnnotation']['ScoredEvents']['ScoredEvent']
            
            if not isinstance(events, list):
                events = [events]

            # 1. Determine the duration of the recording.
            max_time = 0
            for ev in events:
                end_t = float(ev.get("Start", 0)) + float(ev.get("Duration", 0))
                if end_t > max_time:
                    max_time = end_t
            
            total_epochs = int(max_time // EPOCH_LENGTH) + 1
            arousal_proportions = [0.0] * total_epochs

            # 2. Iterate over events and calculate overlap proportions.
            found_count = 0
            for ev in events:
                concept = ev.get("EventConcept", "")
                
                # Check whether the event matches a target label.
                if concept in TARGET_CONCEPTS:
                    found_count += 1
                    start_t = float(ev["Start"])
                    dur_t = float(ev["Duration"])
                    end_t = start_t + dur_t
                    
                    # Determine the epoch range spanned by the event.
                    start_epoch = int(start_t // EPOCH_LENGTH)
                    end_epoch = int((start_t + dur_t - epsilon) // EPOCH_LENGTH)

                    for epoch in range(start_epoch, min(end_epoch + 1, total_epochs)):
                        epoch_start = epoch * EPOCH_LENGTH
                        epoch_end = (epoch + 1) * EPOCH_LENGTH
                        
                        # Calculate overlap with the 30-second epoch.
                        overlap_s = max(0, min(end_t, epoch_end) - max(start_t, epoch_start))
                        fraction = overlap_s / EPOCH_LENGTH  # Convert overlap duration to a proportion.
                        
                        # Keep the maximum event overlap within each epoch.
                        arousal_proportions[epoch] = max(arousal_proportions[epoch], fraction)

            # 3. Write the CSV file.
            file_id = os.path.basename(xml_path).replace('.xml', '')
            df_out = pd.DataFrame({
                'epoch_index': range(total_epochs),
                'arousal': arousal_proportions
            })
            
            save_path = os.path.join(output_folder, f"{file_id}_arousal.csv")
            df_out.to_csv(save_path, index=False)
            
            print(f"Done: {file_id} ({found_count} matching arousal events)")

        except Exception as e:
            print(f"Processing failed {os.path.basename(xml_path)}: {e}")

# Usage example
if __name__ == "__main__":
    process_arousal_batch_v2("data/raw/mesa/annotations", "outputs/arousal/mesa")

