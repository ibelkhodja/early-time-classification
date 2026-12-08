from .config import *
from .features import SEQ_DIM


class GRUClassifier(nn.Module):
    """GRU over the epoch sequence; static (host/z) features join the final hidden state (late fusion)."""
    def __init__(self, static_dim, hidden, layers, dropout, static):
        super().__init__()
        self.rnn = nn.GRU(SEQ_DIM, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.static = nn.Sequential(nn.Linear(static_dim, static), nn.LayerNorm(static), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden + static, N_CLASSES))

    def forward(self, seq, stat):
        _, h = self.rnn(seq)
        return self.head(torch.cat([h[-1], self.static(stat)], dim=1))


class HorizonGRU(nn.Module):
    """Packed GRU over horizon sequences with late fusion of static host/redshift features."""
    def __init__(self, static_dim, hp):
        super().__init__()
        layers = hp['layers']
        dropout = hp['dropout']
        hidden = hp['hidden']
        fusion_dim = hp.get('static', 64)
        self.rnn = nn.GRU(
            13,
            hidden,
            layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        if static_dim > 0:
            self.static_proj = nn.Sequential(
                nn.Linear(static_dim, fusion_dim),
                nn.LayerNorm(fusion_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            in_head = hidden + fusion_dim
        else:
            self.static_proj = None
            in_head = hidden
        self.head = nn.Sequential(
            nn.Linear(in_head, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, N_CLASSES),
        )

    def forward(self, x, static, length):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, length.cpu().long().flatten(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.rnn(packed)
        h_last = hidden[-1]
        if self.static_proj is not None and static is not None and static.shape[1] > 0:
            fused = torch.cat([h_last, self.static_proj(static)], dim=1)
        else:
            fused = h_last
        return self.head(fused)