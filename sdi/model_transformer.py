import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        self.pos_embedding = nn.Embedding(max_len, d_model)

    def forward(self, x):
        # x: (B, L, D)
        if x.dim() != 3:
            raise ValueError(f"Expected 3D input (B,L,D), got {x.shape}")
        B, L, D = x.shape
        positions = torch.arange(0, L, device=x.device).unsqueeze(0).expand(B, L)
        pos = self.pos_embedding(positions)
        return x + pos

class TransformerSleepModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, n_heads=8, num_layers=3, num_classes=5, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoder = PositionalEncoding(hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        # x: (B, L, w, F) -> (B, L, w*F)
        x = x.view(x.size(0), x.size(1), -1)
        x = self.input_proj(x)        # (B, L, H)
        x = self.pos_encoder(x)       # (B, L, H)
        x = self.transformer_encoder(x)
        return x                      # (B, L, H)

class TwoHeadSleepModel(nn.Module):
    def __init__(self, feature_extractor, nrem_classes=2, depth=1, hidden_dim=512):
        super().__init__()
        self.feature_extractor = feature_extractor  # Frozen backbone

        self.nerm_ff = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 2048),
            nn.GELU(),
            nn.Linear(2048, hidden_dim),
        )
        self.nerm_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, nrem_classes)
        )

        self.depth_ff = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 2048),
            nn.GELU(),
            nn.Linear(2048, hidden_dim),
        )
        self.depth_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, depth),
        )

    def forward(self, x):
        features = self.feature_extractor(x)             # (B, L, H)
        nerm_feat = self.nerm_ff(features) + features    # Residual connection
        depth_feat = self.depth_ff(features) + features  # Residual connection
        return self.nerm_head(nerm_feat), self.depth_head(depth_feat)  # (B,L,2), (B,L,1)
