import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from numba import jit, prange

class PhonemeBERT(nn.Module):
    def __init__(self, n_vocab=150, h_channels=512, n_layers=6, n_heads=8):
        super().__init__()
        self.embedding = nn.Embedding(n_vocab, h_channels, padding_idx=0)
        self.pos_emb = nn.Embedding(1024, h_channels)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=h_channels, nhead=n_heads, 
            dim_feedforward=h_channels * 4, dropout=0.1, 
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(self, x, text_lens=None):
        B, T = x.shape
        positions = torch.arange(T, device=x.device).clamp(max=self.pos_emb.num_embeddings - 1).unsqueeze(0)
        h = self.embedding(x) + self.pos_emb(positions)
        
        if text_lens is not None:
            padding_mask = torch.arange(T, device=x.device)[None, :] >= text_lens[:, None]
            h = self.transformer(h, src_key_padding_mask=padding_mask)
        else:
            h = self.transformer(h)
            
        return h.transpose(1, 2)
    
class ConvNeXtBlock1D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.pwconv1 = nn.Linear(dim, dim * 4)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(dim * 4, dim)
        self.gamma = nn.Parameter(torch.ones(dim) * 1e-6)

    def forward(self, x):
        res = x
        x_norm = self.norm(x.transpose(1, 2)).transpose(1, 2)
        x_conv = self.dwconv(x_norm).transpose(1, 2)
        x_out = self.pwconv2(self.act(self.pwconv1(x_conv))).transpose(1, 2)
        return x_out * self.gamma.unsqueeze(0).unsqueeze(-1) + res

class TextAcousticAdapter(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.blocks = nn.Sequential(
            ConvNeXtBlock1D(channels),
            ConvNeXtBlock1D(channels),
            ConvNeXtBlock1D(channels)
        )
    def forward(self, x):
        return self.blocks(x)

@jit(nopython=True, cache=True)
def mas_numba_core(neg_dist, path, band_width):
    """Monotonic Alignment Search (MAS) core algorithm"""
    B, T_text, T_audio = neg_dist.shape
    for b in prange(B):
        Q = np.full((T_text, T_audio), -1e4, dtype=np.float32) 
        Q[0, 0] = neg_dist[b, 0, 0]
        
        for j in range(1, T_audio):
            for i in range(min(j + 1, T_text)):
                if abs(i / T_text - j / T_audio) > band_width:
                    continue
                if i == 0:
                    Q[i, j] = Q[i, j-1] + neg_dist[b, i, j]
                else:
                    Q[i, j] = max(Q[i-1, j-1], Q[i, j-1]) + neg_dist[b, i, j]
                    
        curr_i = T_text - 1
        curr_j = T_audio - 1
        while curr_j > 0 or curr_i > 0:
            path[b, curr_i, curr_j] = 1.0
            if curr_i == 0:
                curr_j -= 1
            elif curr_j == 0:
                curr_i -= 1
            else:
                if Q[curr_i-1, curr_j-1] > Q[curr_i, curr_j-1]:
                    curr_i -= 1
                    curr_j -= 1
                else:
                    curr_j -= 1
        path[b, 0, 0] = 1.0

def mas_from_distance(neg_dist, band_width=1.0):
    with torch.no_grad():
        neg_dist_np = neg_dist.to(torch.float32).cpu().numpy()
        path_np = np.zeros_like(neg_dist_np, dtype=np.float32)
        mas_numba_core(neg_dist_np, path_np, band_width)
        path = torch.from_numpy(path_np).to(neg_dist.device)
    return path.unsqueeze(1).transpose(2, 3)

class CWAMTrainer(nn.Module):
    def __init__(self, vocab_size=150, bert_dim=512, k_dim=1024, bert_path=None):
        super().__init__()
        
        self.text_encoder = PhonemeBERT(n_vocab=vocab_size, h_channels=bert_dim)
        if bert_path and os.path.exists(bert_path):
            print(f"🔄 Loading Pre-trained BERT weights: {bert_path}")
            self.text_encoder.load_state_dict(torch.load(bert_path, map_location='cpu', weights_only=True), strict=False)
        for p in self.text_encoder.parameters():
            p.requires_grad = False

        self.acoustic_adapter = TextAcousticAdapter(channels=bert_dim)
        
        self.mas_proj = nn.Sequential(
            nn.Conv1d(bert_dim, 512, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(512, k_dim, kernel_size=1)
        )
        self.ctc_head = nn.Conv1d(k_dim, vocab_size, kernel_size=1) 

    def get_ctc_prior(self, logits_audio, text):
        probs_audio = F.softmax(logits_audio, dim=1)
        T_audio = probs_audio.size(2)
        text_expanded = text.unsqueeze(-1).expand(-1, -1, T_audio)
        return probs_audio.gather(1, text_expanded)

    def forward_ctc(self, hubert_seq):
        return self.ctc_head(hubert_seq)

    def forward_align(self, text, text_lens, hubert_seq):
        with torch.no_grad():
            logits_audio = self.ctc_head(hubert_seq)
            ctc_prior = self.get_ctc_prior(logits_audio, text)
            
        z_text = self.text_encoder(text, text_lens=text_lens)
        z_text_adapted = self.acoustic_adapter(z_text)
        z_text_proj = self.mas_proj(z_text_adapted)
        
        return z_text_proj, ctc_prior