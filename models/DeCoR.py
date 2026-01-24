import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Embed import DataEmbedding_inverted
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.norm_denorm import Normalize


class ImportanceScorer(nn.Module):
    def __init__(self, d_route, hidden, kernel):
        super().__init__()
        pad = kernel // 2
        h = min(hidden, d_route)
        
        self.encoder = nn.Sequential(
            nn.Conv1d(d_route, h, kernel_size=kernel, padding=pad),
            nn.GELU(),
            nn.Conv1d(h, h, kernel_size=kernel, padding=pad),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(h, h, kernel_size=kernel, padding=pad),
            nn.GELU(),
            nn.Conv1d(h, 1, kernel_size=kernel, padding=pad),
        )

    def forward(self, z):
        h = self.encoder(z)
        logits = self.decoder(h)
        return logits.squeeze(1)


class ChannelRoutingBlock(nn.Module):
    def __init__(self, d_model, d_route, hidden, kernel, dropout):
        super().__init__()
        self.d_route = d_route
        
        self.route_proj = nn.Linear(d_model, d_route)
        self.router_scorer = ImportanceScorer(d_route, hidden=hidden, kernel=kernel)
        
        self.core_transform = nn.Sequential(
            nn.Linear(d_route, d_route * 2),
            nn.GELU(),
            nn.Linear(d_route * 2, d_route),
        )
        
        self.fusion_gate = nn.Linear(d_model + d_route, d_model)
        self.fusion_transform = nn.Linear(d_route, d_model)
        
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, *args, **kwargs):
        B, N, d = x.shape
        residual = x
        
        z = F.gelu(self.route_proj(x))
        
        z_t = z.permute(0, 2, 1)
        logits = self.router_scorer(z_t)
        alpha = F.softmax(logits, dim=1)
        
        if self.training:
            idx = torch.multinomial(alpha + 1e-8, 1)
            idx = idx.view(B, 1, 1).expand(-1, -1, self.d_route)
            router = torch.gather(z, 1, idx)
        else:
            router = torch.sum(z * alpha.unsqueeze(-1), dim=1, keepdim=True)
        
        core = self.core_transform(router)
        core_broadcast = core.expand(-1, N, -1)
        
        gate_input = torch.cat([x, core_broadcast], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(gate_input))
        transform = self.fusion_transform(core_broadcast)
        
        out = residual + gate * self.dropout(transform)
        out = self.norm(out)
        
        return out, None


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.use_norm = configs.use_norm
        
        self.normalize = Normalize(configs.enc_in, non_norm=not configs.use_norm)
        
        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len, 
            configs.d_model, 
            dropout=configs.dropout
        )
        
        self.encoder = Encoder(
            [
                EncoderLayer(
                    ChannelRoutingBlock(
                        configs.d_model, 
                        configs.d_route, 
                        hidden=configs.hidden,
                        kernel=configs.kernel,
                        dropout=configs.dropout
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                ) for _ in range(configs.e_layers)
            ],
        )
        
        self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x_enc = self.normalize(x_enc, 'norm')

        _, _, N = x_enc.shape
        
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]

        dec_out = self.normalize(dec_out, 'denorm')
            
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]
