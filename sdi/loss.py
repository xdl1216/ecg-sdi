import torch
import torch.nn as nn
import torch.nn.functional as F

class PairMarginRankLoss(nn.Module):
    def __init__(self, pair_margins=None):
        super().__init__()
        # Symmetric margins for pairs of sleep stages
        if pair_margins is None:
            pair_margins = {
                (0, 1): 1,   (1, 0): 1,
                (0, 2): 1.5, (2, 0): 1.5,
                (0, 3): 3,   (3, 0): 3,
                (0, 4): 1.2, (4, 0): 1.2,
                (1, 2): 0.5, (2, 1): 0.5,
                (1, 3): 2,   (3, 1): 2,
                (2, 3): 1.5, (3, 2): 1.5,
            }
        self.pair_margins = pair_margins

    def forward(self, pred_depth, label):
        'pred_depth: (N, 1), flattened and masked predictions. label: (N,), stage labels 0..4. Construct all pairs in O(N^2) and exclude pairs containing REM (4).'
        # Generate every pair.
        pred_pairs = torch.combinations(pred_depth.squeeze(-1))  # (C(N,2), 2)
        label_pairs = torch.combinations(label)                  # (C(N,2), 2)

        # Margin tensor
        margins = torch.tensor(
            [self.pair_margins.get(tuple(p.tolist()), 1.0) for p in label_pairs],
            device=pred_depth.device, dtype=pred_depth.dtype
        )

        # Skip pairs containing REM.
        is_uncertain = (label_pairs == 4).any(dim=1)  # True if either label is 4
        # Larger labels should have larger predicted depths.
        left_bigger = (label_pairs[:, 0] > label_pairs[:, 1])
        right_bigger = (label_pairs[:, 0] < label_pairs[:, 1])

        # Hinge objective: pred_left >= pred_right + margin
        pen_left = F.relu(margins + (pred_pairs[:, 1] - pred_pairs[:, 0])) * left_bigger
        pen_right = F.relu(margins + (pred_pairs[:, 0] - pred_pairs[:, 1])) * right_bigger
        penalties = pen_left + pen_right

        # Mask pairs involving REM.
        penalties = penalties * (~is_uncertain)
        if penalties.numel() == 0:
            return pred_depth.new_tensor(0., requires_grad=True)
        return penalties.mean()
