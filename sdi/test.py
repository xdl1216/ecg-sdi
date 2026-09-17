import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import traceback
import sys

# Import the original dataset and model.
# The dataset and model modules are in the same directory.
from dataset_sliding import SleepWindowDataset
from model_transformer import TransformerSleepModel, TwoHeadSleepModel

# Configuration
CONFIG = {
    "checkpoint": "checkpoints/sdi/best.pth",
    "test_list": "splits/features/test_paths.txt",
    "window_size": 15,
    "hidden_dim": 512,
    "n_heads": 8,
    "num_layers": 3,
    "dropout": 0.1,
    "num_classes": 5,
    "device": "cuda",
    "out_dir": "outputs/predictions",
    "smooth_win": 5,
    "n_workers": 2  # Use 0 for debugging; use 2 or 4 workers in production.
}

# Dataset wrapper with error handling
class SafeSleepWindowDataset(SleepWindowDataset):
    'Wrap the original dataset with error handling; return None for unreadable or too-short recordings.'
    def __getitem__(self, idx):
        try:
            batch_data = super().__getitem__(idx)
            return batch_data, self.file_list[idx]
        except Exception as e:
            print(f"Dataset warning: Skipping index {idx} ({self.file_list[idx]}) due to error: {e}")
            return None, self.file_list[idx]

def collate_fn_safe(batch):
    valid_batch = []
    valid_files = []
    
    for item, filename in batch:
        if item is not None:
            valid_batch.append(item)
            valid_files.append(filename)
    
    if len(valid_batch) == 0:
        return None, None
        
    from torch.nn.utils.rnn import pad_sequence
    
    features = [b[0] for b in valid_batch]
    labels = [b[1] for b in valid_batch]
    nrem = [b[2] for b in valid_batch]
    
    padded_features = pad_sequence(features, batch_first=True)
    padded_labels = pad_sequence(labels, batch_first=True, padding_value=-100)
    padded_nrem = pad_sequence(nrem, batch_first=True, padding_value=-100)
    
    return (padded_features, padded_labels, padded_nrem), valid_files

# Metric functions
def bin_metrics_from_counts(tp, fp, fn, tn):
    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
    return acc, prec, rec, f1

def roc_auc_from_probs(probs, labels):
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if len(np.unique(labels)) < 2: return float("nan")
    
    pos = probs[labels == 1]
    neg = probs[labels == 0]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0: return float("nan")
    
    scores = np.concatenate([pos, neg])
    order = scores.argsort()
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    
    i = 0
    while i < len(scores) - 1:
        j = i
        while j + 1 < len(scores) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        if j > i:
            avg_rank = (ranks[order[i]] + ranks[order[j]]) / 2.0
            for k in range(i, j + 1): ranks[order[k]] = avg_rank
        i = j + 1
        
    sum_pos_ranks = ranks[:n_pos].sum()
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)

def spearman_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if len(x) < 2 or len(y) < 2: return float("nan")
    
    def rankdata(v):
        order = v.argsort()
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(v) + 1)
        i = 0
        while i < len(v) - 1:
            j = i
            while j + 1 < len(v) and v[order[j+1]] == v[order[i]]: j += 1
            if j > i:
                avg = (ranks[order[i]] + ranks[order[j]]) / 2.0
                for k in range(i, j+1): ranks[order[k]] = avg
            i = j + 1
        return ranks
        
    rx = rankdata(x)
    ry = rankdata(y)
    std_x = rx.std()
    std_y = ry.std()
    if std_x == 0 or std_y == 0: return float("nan")
    
    rx = (rx - rx.mean()) / std_x
    ry = (ry - ry.mean()) / std_y
    return float(np.mean(rx * ry))

def pairwise_concordance(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    mask = labels < 4
    s = scores[mask]; l = labels[mask]
    n = len(s)
    if n < 2: return float("nan")
    
    MAX_PAIRS = 50000
    total_pairs = n * (n - 1) // 2
    
    if total_pairs <= MAX_PAIRS:
        conc = 0
        if n < 5000:
            l_diff = l[:, None] - l[None, :]
            s_diff = s[:, None] - s[None, :]
            triu_idx = np.triu_indices(n, k=1)
            l_diff = l_diff[triu_idx]
            s_diff = s_diff[triu_idx]
            
            sign_l = np.sign(l_diff)
            sign_s = np.sign(s_diff)
            
            conc = np.sum(sign_l * sign_s > 0) + np.sum((sign_l == 0) & (sign_s == 0))
            return conc / max(len(l_diff), 1)
        else:
            conc = 0
            for i in range(n):
                diff_l = l[i+1:] - l[i]
                diff_s = s[i+1:] - s[i]
                sign_l = np.sign(diff_l)
                sign_s = np.sign(diff_s)
                conc += np.sum(sign_l * sign_s > 0)
                conc += np.sum((sign_l == 0) & (sign_s == 0))
            return conc / max(total_pairs, 1)
    else:
        rng = np.random.default_rng(42)
        conc = 0
        for _ in range(MAX_PAIRS):
            i = rng.integers(0, n - 1)
            j = rng.integers(i + 1, n)
            dl = np.sign(l[j] - l[i])
            ds = np.sign(s[j] - s[i])
            conc += 1 if (dl * ds > 0 or (dl == 0 and ds == 0)) else 0
        return conc / MAX_PAIRS

def normalize_depth_per_night(depth_score, depth_label, q_low=5, q_high=95):
    s = np.asarray(depth_score, dtype=np.float64)
    l = np.asarray(depth_label, dtype=np.int64)
    mask = (l < 4)
    if mask.any():
        lo = np.percentile(s[mask], q_low)
        hi = np.percentile(s[mask], q_high)
    else:
        lo = np.percentile(s, q_low)
        hi = np.percentile(s, q_high)
    if hi <= lo: return np.clip(s - lo, 0, 1)
    return np.clip((s - lo) / (hi - lo), 0, 1)

def moving_average(x, win):
    if win <= 1: return x
    ker = np.ones(win, dtype=np.float64) / float(win)
    return np.convolve(x, ker, mode="same")

# Bootstrap calculation of 95% confidence intervals
def compute_ci(func, x, y, n_bootstraps=200, ci=95):
    n = len(x)
    if n < 2: 
        return float("nan"), float("nan")
    
    values = []
    rng = np.random.default_rng(42)
    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, n)
        try:
            val = func(x[idx], y[idx])
            if not np.isnan(val):
                values.append(val)
        except:
            pass
            
    if not values:
        return float("nan"), float("nan")
        
    lower = np.percentile(values, (100 - ci) / 2)
    upper = np.percentile(values, 100 - (100 - ci) / 2)
    return float(lower), float(upper)

def _acc_func(probs, labels):
    preds = (probs >= 0.5).astype(np.int64)
    return float(np.mean(preds == labels))

def _f1_func(probs, labels):
    preds = (probs >= 0.5).astype(np.int64)
    tp = np.sum((preds == 1) & (labels == 1))
    fp = np.sum((preds == 1) & (labels == 0))
    fn = np.sum((preds == 0) & (labels == 1))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    if prec + rec == 0: return 0.0
    return float(2 * prec * rec / (prec + rec))

def build_model(device):
    input_dim = CONFIG["window_size"] * 1152
    feat = TransformerSleepModel(
        input_dim=input_dim,
        hidden_dim=CONFIG["hidden_dim"],
        n_heads=CONFIG["n_heads"],
        num_layers=CONFIG["num_layers"],
        num_classes=CONFIG["num_classes"],
        dropout=CONFIG["dropout"]
    )
    model = TwoHeadSleepModel(
        feature_extractor=feat,
        nrem_classes=2,
        depth=1,
        hidden_dim=CONFIG["hidden_dim"]
    )
    state = torch.load(CONFIG["checkpoint"], map_location="cpu")
    new_state = {}
    for k, v in state.items():
        if k.startswith("module."):
            new_state[k[7:]] = v
        else:
            new_state[k] = v
            
    missing, unexpected = model.load_state_dict(new_state, strict=False)
    print(f"Loaded checkpoint. missing: {missing}, unexpected: {unexpected}")
    model.to(device)
    model.eval()
    return model

def compute_metrics_for_cohort(probs_list, binlab_list, depth_list, depth_lab_list, cohort_name):
    'Compute and format metrics for a cohort.'
    if len(probs_list) == 0:
        return f"\n===== {cohort_name} (No data) =====\n\n"

    probs = np.concatenate(probs_list)
    binlab = np.concatenate(binlab_list)
    
    if len(depth_list) > 0:
        depth = np.concatenate(depth_list)
        depth_lab = np.concatenate(depth_lab_list)
    else:
        depth = np.array([])
        depth_lab = np.array([])

    tp = int(((probs >= 0.5) & (binlab == 1)).sum())
    fp = int(((probs >= 0.5) & (binlab == 0)).sum())
    fn = int(((probs < 0.5) & (binlab == 1)).sum())
    tn = int(((probs < 0.5) & (binlab == 0)).sum())
    acc, prec, rec, f1 = bin_metrics_from_counts(tp, fp, fn, tn)
    auc = roc_auc_from_probs(probs, binlab)

    print(f"[{cohort_name}] Calculating 95% CIs via Bootstrapping...")
    acc_ci = compute_ci(_acc_func, probs, binlab)
    f1_ci  = compute_ci(_f1_func, probs, binlab)
    auc_ci = compute_ci(roc_auc_from_probs, probs, binlab)

    if len(depth) > 1:
        spear = spearman_corr(depth, depth_lab)
        concord = pairwise_concordance(depth, depth_lab)
        spear_ci = compute_ci(spearman_corr, depth, depth_lab)
        concord_ci = compute_ci(pairwise_concordance, depth, depth_lab)
    else:
        spear, concord = float("nan"), float("nan")
        spear_ci, concord_ci = (float("nan"), float("nan")), (float("nan"), float("nan"))

    # Preserve the original output format.
    res = f"\n===== {cohort_name}: REM Metrics =====\n"
    res += f"Samples: {len(binlab)}\n"
    res += f"ACC : {acc:.4f} (95% CI: {acc_ci[0]:.4f}-{acc_ci[1]:.4f})\n"
    res += f"F1  : {f1:.4f} (95% CI: {f1_ci[0]:.4f}-{f1_ci[1]:.4f})\n"
    res += f"AUC : {auc:.4f} (95% CI: {auc_ci[0]:.4f}-{auc_ci[1]:.4f})\n\n"
    
    res += f"===== {cohort_name}: Depth Metrics =====\n"
    res += f"Samples: {len(depth_lab)}\n"
    res += f"Spearman: {spear:.4f} (95% CI: {spear_ci[0]:.4f}-{spear_ci[1]:.4f})\n"
    res += f"Concord : {concord:.4f} (95% CI: {concord_ci[0]:.4f}-{concord_ci[1]:.4f})\n"
    
    return res

def main():
    os.makedirs(CONFIG["out_dir"], exist_ok=True)
    device = torch.device(CONFIG["device"] if torch.cuda.is_available() else "cpu")

    with open(CONFIG["test_list"], "r") as f:
        test_files = f.read().splitlines()
    print(f"Found {len(test_files)} files in test list.")

    test_set = SafeSleepWindowDataset(test_files, window_size=CONFIG["window_size"], stride=1)
    test_loader = DataLoader(
        test_set, 
        batch_size=1, 
        shuffle=False,
        collate_fn=collate_fn_safe, 
        num_workers=CONFIG["n_workers"], 
        pin_memory=True
    )

    model = build_model(device)
    softmax = nn.Softmax(dim=-1)

    # Store metrics for each cohort in a dictionary.
    results_data = {
        "ALL": {"probs": [], "binlab": [], "depth": [], "depth_lab": []},
        "MROS": {"probs": [], "binlab": [], "depth": [], "depth_lab": []},
        "MESA": {"probs": [], "binlab": [], "depth": [], "depth_lab": []},
        "SHHS": {"probs": [], "binlab": [], "depth": [], "depth_lab": []}
    }

    error_log_path = os.path.join(CONFIG["out_dir"], "error_log.txt")
    if os.path.exists(error_log_path):
        os.remove(error_log_path)
        
    success_count = 0
    fail_count = 0
    stage_map = np.array(['W', 'N1', 'N2', 'N3', 'REM'])

    print("Start inference...")
    
    for idx, batch_data in enumerate(test_loader):
        data_tuple, file_paths = batch_data
        if data_tuple is None:
            fail_count += 1
            continue

        x_batch, depth_batch, nrem_batch = data_tuple
        
        try:
            x_batch = x_batch.to(device, non_blocking=True)
            with torch.no_grad():
                logits, rank_pred = model(x_batch)

            for i in range(len(file_paths)):
                current_file = file_paths[i]
                
                curr_logits = logits[i].cpu().numpy()
                curr_rank = rank_pred[i].squeeze(-1).cpu().numpy()
                curr_dlab = depth_batch[i].cpu().numpy()
                curr_nlab = nrem_batch[i].cpu().numpy()
                
                valid_mask = (curr_dlab != -100)
                if not valid_mask.any():
                    print(f"Skipping {current_file}: No valid labels found (all padding?).")
                    with open(error_log_path, "a") as ef:
                        ef.write(f"{current_file}: No valid labels (all -100)\n")
                    fail_count += 1
                    continue
                
                curr_logits = curr_logits[valid_mask]
                curr_rank = curr_rank[valid_mask]
                curr_dlab = curr_dlab[valid_mask]
                curr_nlab = curr_nlab[valid_mask]

                probs = softmax(torch.from_numpy(curr_logits)).numpy()[:, 1]
                preds = (probs >= 0.5).astype(np.int64)

                depth_norm = normalize_depth_per_night(curr_rank, curr_dlab)
                depth_norm_smooth = moving_average(depth_norm, CONFIG["smooth_win"])

                original_basename = os.path.basename(current_file)
                filename_no_ext = os.path.splitext(original_basename)[0]
                out_csv = os.path.join(CONFIG["out_dir"], f"{filename_no_ext}.csv")

                df = pd.DataFrame({
                    "epoch": np.arange(len(probs)),
                    "p_rem": probs,
                    "rem_pred": preds,
                    "depth_score": curr_rank,
                    "depth_score_norm": depth_norm,
                    "depth_score_norm_smooth": depth_norm_smooth,
                    "depth_label": curr_dlab,
                    "stage": stage_map[curr_dlab],
                    "nrem_label": curr_nlab
                })
                df.to_csv(out_csv, index=False)
                
                success_count += 1
                if success_count % 10 == 0:
                    print(f"[{success_count}] Saved -> {filename_no_ext}.csv")

                # Collect results by cohort.
                nrem_mask = (curr_dlab < 4)
                
                # 1. Add results to ALL.
                results_data["ALL"]["probs"].append(probs)
                results_data["ALL"]["binlab"].append(curr_nlab)
                if nrem_mask.any():
                    results_data["ALL"]["depth"].append(curr_rank[nrem_mask])
                    results_data["ALL"]["depth_lab"].append(curr_dlab[nrem_mask])
                    
                # 2. Identify the cohort and store its results.
                filename_lower = current_file.lower()
                cohort_key = None
                if "mros" in filename_lower:
                    cohort_key = "MROS"
                elif "mesa" in filename_lower:
                    cohort_key = "MESA"
                elif "shhs" in filename_lower:
                    cohort_key = "SHHS"
                    
                if cohort_key:
                    results_data[cohort_key]["probs"].append(probs)
                    results_data[cohort_key]["binlab"].append(curr_nlab)
                    if nrem_mask.any():
                        results_data[cohort_key]["depth"].append(curr_rank[nrem_mask])
                        results_data[cohort_key]["depth_lab"].append(curr_dlab[nrem_mask])

        except Exception as e:
            err_msg = f"Error processing {file_paths}: {str(e)}\n{traceback.format_exc()}\n"
            print(err_msg)
            with open(error_log_path, "a") as ef:
                ef.write(err_msg)
            fail_count += 1

    # Write the summary.
    summary_txt = os.path.join(CONFIG["out_dir"], "summary.txt")
    with open(summary_txt, "w") as f:
        f.write("===== Summary =====\n")
        f.write(f"Total Files: {len(test_files)}\n")
        f.write(f"Success: {success_count}\n")
        f.write(f"Failed: {fail_count}\n")
        f.write(f"Error Log: {error_log_path}\n")

        # Calculate and write metrics for ALL, MROS, MESA, and SHHS.
        for cohort in ["ALL", "MROS", "MESA", "SHHS"]:
            cohort_text = compute_metrics_for_cohort(
                results_data[cohort]["probs"],
                results_data[cohort]["binlab"],
                results_data[cohort]["depth"],
                results_data[cohort]["depth_lab"],
                cohort
            )
            f.write(cohort_text)

    print("\n" + "="*50)
    print(f"Finished. Success: {success_count}, Failed: {fail_count}")
    print(f"Report: {summary_txt}")
    print("="*50)

if __name__ == "__main__":
    main()
