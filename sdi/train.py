'''
donglin xie 2025-11-07
train.py
train the model
'''
import os
import random
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

from dataset_sliding import SleepWindowDataset, collate_fn_window
from model_transformer import TransformerSleepModel, TwoHeadSleepModel
from loss import PairMarginRankLoss

# Optionally suppress unrelated third-party warnings.
warnings.filterwarnings("ignore", message=".*_register_pytree_node is deprecated.*")

# Configuration
CONFIG = {
    "pretrained_model_path": "checkpoints/backbone_transformer.pth",
    "train_list": "splits/features/train_paths.txt",
    "val_list": "splits/features/val_paths.txt",
    "save_path": "checkpoints/sdi",  # Directory
    "batch_size": 1,
    "epochs": 100,
    "lr": 1e-3,
    "window_size": 15,
    "stride": 1,
    "seed": 42,
    "hidden_dim": 512,
    "n_heads": 8,
    "num_layers": 3,
    "dropout": 0.1,
    "early_stop_patience": 5,
    "num_classes": 5,
    "num_classes1": 1
}

def load_feature_extractor(pretrained_path, device):
    input_dim = CONFIG["window_size"] * 1152  # Match the pretrained model.
    feature_extractor = TransformerSleepModel(
        input_dim=input_dim,
        hidden_dim=CONFIG["hidden_dim"],
        n_heads=CONFIG["n_heads"],
        num_layers=CONFIG["num_layers"],
        num_classes=CONFIG["num_classes"],
        dropout=CONFIG["dropout"]
    )

    checkpoint = torch.load(pretrained_path, map_location="cpu")
    new_state_dict = {k.replace("module.", ""): v for k, v in checkpoint.items()}
    missing, unexpected = feature_extractor.load_state_dict(new_state_dict, strict=False)
    # Print from the main process.
    print(f"Loaded (CPU). missing: {missing} unexpected: {unexpected}")

    feature_extractor.to(device)
    for p in feature_extractor.parameters():
        p.requires_grad = False
    return feature_extractor

def build_two_head_model(pretrained_path, device, local_rank, use_ddp):
    feature_extractor = load_feature_extractor(pretrained_path, device)
    model = TwoHeadSleepModel(
        feature_extractor=feature_extractor,
        nrem_classes=2,
        depth=1,
        hidden_dim=CONFIG["hidden_dim"]
    ).to(device)

    if use_ddp:
        # Disable find_unused_parameters when every parameter is used.
        model = DDP(
            model,
            device_ids=[local_rank],
            find_unused_parameters=False,
            broadcast_buffers=False
        )

        # Optimize trainable parameters only (the two new heads).
        trainable_params = [p for p in model.module.parameters() if p.requires_grad]
    else:
        trainable_params = [p for p in model.parameters() if p.requires_grad]

    if (not use_ddp) or dist.get_rank() == 0:
        print(f"✅ Trainable parameters count: {sum(p.numel() for p in trainable_params):,}")

    return model, trainable_params

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Keep execution deterministic.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_paths_from_txt(txt_file):
    with open(txt_file, "r") as f:
        return f.read().splitlines()

def train_one_epoch(model, loader, optimizer, nrem_loss, rank_loss, device, alpha=0.5, is_main=True):
    model.train()
    total_loss = total_nrem = total_rank = 0.0

    pbar = tqdm(loader, desc="Training", leave=False, disable=not is_main)
    for x, depth_labels, nerm_labels in pbar:
        x = x.to(device, non_blocking=True)                  # (B, L, w, F)
        depth_labels = depth_labels.to(device, non_blocking=True)  # (B, L)
        nerm_labels = nerm_labels.to(device, non_blocking=True)    # (B, L)

        optimizer.zero_grad()
        logits, rank_pred = model(x)  # logits:(B,L,2), rank_pred:(B,L,1) or (B,L)

        loss_nrem = nrem_loss(logits.view(-1, logits.size(-1)), nerm_labels.view(-1))

        if rank_pred.dim() == 2:
            rank_pred = rank_pred.unsqueeze(-1)
        elif rank_pred.dim() > 3:
            rank_pred = rank_pred.squeeze(-1)

        mask = (depth_labels != -100)  # (B, L)
        if mask.sum() < 2:
            loss_rank = torch.tensor(0.0, device=device, requires_grad=True)
        else:
            pred_flat = rank_pred.squeeze(-1)[mask].unsqueeze(1)  # (N,1)
            labels_flat = depth_labels[mask]                      # (N,)
            loss_rank = rank_loss(pred_flat, labels_flat)

        loss = loss_nrem + alpha * loss_rank
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_nrem += loss_nrem.item()
        total_rank += loss_rank.detach().item() if isinstance(loss_rank, torch.Tensor) else float(loss_rank)

        if is_main:
            pbar.set_postfix(loss=f"{total_loss/(pbar.n+1e-9):.4f}")

    avg_loss = total_loss / len(loader)
    avg_nrem = total_nrem / len(loader)
    avg_rank = total_rank / len(loader)

    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"Train Loss: {avg_loss:.4f} (NREM: {avg_nrem:.4f}, Rank: {avg_rank:.4f})")
    return avg_loss

def validate(model, loader, nrem_loss, rank_loss, device, alpha=0.5, is_main=True):
    model.eval()
    total_loss = total_nrem = total_rank = 0.0

    with torch.no_grad():
        pbar = tqdm(loader, desc="Validating", leave=False, disable=not is_main)
        for x, depth_labels, nerm_labels in pbar:
            x = x.to(device, non_blocking=True)
            depth_labels = depth_labels.to(device, non_blocking=True)
            nerm_labels = nerm_labels.to(device, non_blocking=True)

            logits, rank_pred = model(x)
            loss_nrem = nrem_loss(logits.view(-1, logits.size(-1)), nerm_labels.view(-1))

            if rank_pred.dim() == 2:
                rank_pred = rank_pred.unsqueeze(-1)
            elif rank_pred.dim() > 3:
                rank_pred = rank_pred.squeeze(-1)

            mask = (depth_labels != -100)
            if mask.sum() < 2:
                loss_rank = torch.tensor(0.0, device=device)
            else:
                pred_flat = rank_pred.squeeze(-1)[mask].unsqueeze(1)
                labels_flat = depth_labels[mask]
                loss_rank = rank_loss(pred_flat, labels_flat)

            loss = loss_nrem + alpha * loss_rank

            total_loss += loss.item()
            total_nrem += loss_nrem.item()
            total_rank += loss_rank.item() if isinstance(loss_rank, torch.Tensor) else float(loss_rank)

    avg_loss = total_loss / len(loader)
    avg_nrem = total_nrem / len(loader)
    avg_rank = total_rank / len(loader)

    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"Val   Loss: {avg_loss:.4f} (NREM: {avg_nrem:.4f}, Rank: {avg_rank:.4f})")
    return avg_loss

def main():
    set_seed(CONFIG["seed"])

    # Check whether distributed execution is enabled.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world_size > 1

    if use_ddp:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
        is_main = (dist.get_rank() == 0)
    else:
        local_rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_main = True

    # Data
    train_files = load_paths_from_txt(CONFIG["train_list"])
    val_files = load_paths_from_txt(CONFIG["val_list"])

    train_set = SleepWindowDataset(train_files, CONFIG["window_size"], CONFIG["stride"])
    val_set = SleepWindowDataset(val_files, CONFIG["window_size"], CONFIG["stride"])

    if use_ddp:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_set, drop_last=False)
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_set, drop_last=False)
    else:
        train_sampler = None
        val_sampler = None

    train_loader = DataLoader(
        train_set,
        batch_size=CONFIG["batch_size"],
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        collate_fn=collate_fn_window,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_set,
        batch_size=CONFIG["batch_size"],
        sampler=val_sampler,
        shuffle=False,
        collate_fn=collate_fn_window,
        num_workers=4,
        pin_memory=True
    )

    # Model
    model, trainable_params = build_two_head_model(CONFIG["pretrained_model_path"], device, local_rank, use_ddp)
    optimizer = optim.Adam(trainable_params, lr=CONFIG["lr"])
    nrem_loss = nn.CrossEntropyLoss(ignore_index=-100)
    rank_loss = PairMarginRankLoss()

    # Checkpoint directory and filename
    os.makedirs(CONFIG["save_path"], exist_ok=True)
    best_ckpt_path = os.path.join(CONFIG["save_path"], "best.pth")

    # Training
    best_loss = float("inf")
    patience_counter = 0
    best_epoch = 0

    for epoch in range(CONFIG["epochs"]):
        if use_ddp:
            train_loader.sampler.set_epoch(epoch)

        if is_main:
            print(f"\n==== Epoch {epoch+1}/{CONFIG['epochs']} ====")

        train_one_epoch(model, train_loader, optimizer, nrem_loss, rank_loss, device, is_main=is_main)
        val_loss = validate(model, val_loader, nrem_loss, rank_loss, device, is_main=is_main)

        # Early stopping and saving on the main process only
        if is_main:
            if val_loss < best_loss:
                best_loss = val_loss
                patience_counter = 0
                best_epoch = epoch + 1
                state_dict = model.module.state_dict() if use_ddp else model.state_dict()
                torch.save(state_dict, best_ckpt_path)
                print(f"✅ Best model saved at epoch {epoch+1} -> {best_ckpt_path} (val {val_loss:.4f})")
            else:
                patience_counter += 1
                print(f"⚠️ No improvement. Patience {patience_counter}/{CONFIG['early_stop_patience']}")

        # Synchronize the early-stopping flag.
        stop_tensor = torch.tensor(
            [1 if patience_counter >= CONFIG["early_stop_patience"] else 0],
            device=device
        )
        if use_ddp:
            dist.all_reduce(stop_tensor, op=dist.ReduceOp.MAX)

        if stop_tensor.item() == 1:
            if is_main:
                print(f"🛑 Early stopping at epoch {epoch+1}. Best epoch {best_epoch}, best val {best_loss:.4f}")
            break

    if is_main:
        print(f"🏁 Training finished. Best epoch={best_epoch}, best val={best_loss:.4f}")

    if use_ddp:
        dist.barrier()
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
