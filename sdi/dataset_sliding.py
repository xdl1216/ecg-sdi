import os
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

class SleepWindowDataset(Dataset):
    def __init__(self, file_list, window_size=15, stride=1, cache_size=10):
        self.file_list = file_list
        self.window_size = window_size
        self.stride = stride
        self.cache_size = cache_size
        self.cache = {}

    def _load_file(self, file_path):
        if file_path in self.cache:
            return self.cache[file_path]

        data = np.load(file_path)
        features = data["features"]  # (T, F)
        labels = data["labels"]      # (T,) 0..4 (W,N1,N2,N3,REM)

        w = self.window_size
        half = w // 2

        windows = []
        # i is the window center.
        for i in range(half, len(features) - half, self.stride):
            win = features[i - half: i + half + 1]        # (w, F)
            # Keep (w, F) here; the model flattens it to (w * F).
            label = int(labels[i])                        # Five-class depth label
            nrem_label = 0 if label < 4 else 1            # Binary label: non-REM = 0, REM = 1
            windows.append((
                torch.tensor(win, dtype=torch.float32),        # (w, F)
                torch.tensor(label, dtype=torch.long),         # ()
                torch.tensor(nrem_label, dtype=torch.long),    # ()
            ))

        if len(self.cache) < self.cache_size:
            self.cache[file_path] = windows

        return windows

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        windows = self._load_file(file_path)
        feats = [w[0] for w in windows]           # [(w, F)] * L
        depth_labels = [w[1] for w in windows]    # [()] * L
        nrem_labels = [w[2] for w in windows]     # [()] * L
        return torch.stack(feats), torch.stack(depth_labels), torch.stack(nrem_labels)

def collate_fn_window(batch):
    'Batch: tuples (features, labels, nrem) for each recording. Input shapes: (L, w, F), (L,), (L,). Returns padded features (B, L_max, w, F) and labels (B, L_max), with label padding -100.'
    features, labels, nrem_labels = zip(*batch)
    padded_features = pad_sequence(features, batch_first=True)  # (B, L_max, w, F)
    padded_labels = pad_sequence(labels, batch_first=True, padding_value=-100)  # (B, L_max)
    padded_nrem = pad_sequence(nrem_labels, batch_first=True, padding_value=-100)  # (B, L_max)
    return padded_features, padded_labels, padded_nrem
