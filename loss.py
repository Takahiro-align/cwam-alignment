import torch
import torch.nn.functional as F
import torch.nn as nn
from model import mas_from_distance 

def compute_ctc_loss(logits_audio, phonemes, audio_lens, phoneme_lens, blank_id):
    """Stage 1: CTC Loss (音声と純粋な音素系列の初期アライメント)"""
    log_probs = F.log_softmax(logits_audio, dim=1).permute(2, 0, 1)
    ctc_loss_fn = nn.CTCLoss(blank=blank_id, zero_infinity=True)
    return ctc_loss_fn(log_probs, phonemes, audio_lens, phoneme_lens)

def compute_alignment_loss(z_text_proj, z_audio, ctc_prior, text_lens, audio_lens, alpha_hard, softmax_scale):
    """Stage 2: CTC Wedge Maskを用いたInfoNCEとアライメントロス"""
    
    # 1. CTC確率からの絶対パス抽出
    neg_dist_ctc = torch.log(ctc_prior + 1e-8)
    ctc_path_raw = mas_from_distance(neg_dist_ctc, band_width=1.0)
    ctc_path = ctc_path_raw.squeeze(1).transpose(1, 2) # [B, T_text, T_audio]

    # 2. Wedge(楔)マスクの作成 (カーネルサイズ3で経路を太らせる)
    ctc_path_t = ctc_path.transpose(1, 2)
    ctc_wedge_mask_t = F.max_pool1d(ctc_path_t, kernel_size=3, stride=1, padding=1)
    ctc_wedge_mask = ctc_wedge_mask_t.transpose(1, 2).bool() # [B, T_text, T_audio]

    # 3. 潜在空間のコサイン類似度とマスキング
    z_t = F.normalize(z_text_proj.float(), dim=1)
    z_a = F.normalize(z_audio.float(), dim=1)
    B, C, T_text = z_t.shape
    _, _, T_audio = z_a.shape

    sim = torch.bmm(z_t.transpose(1, 2), z_a) * softmax_scale
    
    mask_t = (torch.arange(T_text, device=z_t.device)[None, :] < text_lens[:, None]).unsqueeze(2)
    mask_a = (torch.arange(T_audio, device=z_a.device)[None, :] < audio_lens[:, None]).unsqueeze(1)

    # 楔の外側とパディングを完全に排除 (-1e4)
    sim = sim.masked_fill(~ctc_wedge_mask, -1e4)
    sim = sim.masked_fill(~mask_a, -1e4)
    sim = sim.masked_fill(~mask_t, -1e4)

    # 4. 音響アライメント(MAS)の抽出
    attn_map_hard_raw = mas_from_distance(sim, band_width=1.0)
    attn_map_hard_reshaped = attn_map_hard_raw.squeeze(1).transpose(1, 2)

    # 5. InfoNCE Loss (Audio->Text / Text->Audio)
    prob_a2t = F.softmax(sim, dim=1)
    denom_a = prob_a2t.sum(dim=1, keepdim=True)
    prob_a2t_guided = torch.where(denom_a > 1e-6, prob_a2t / (denom_a + 1e-8), prob_a2t)
    
    target_a2t = alpha_hard * attn_map_hard_reshaped + (1.0 - alpha_hard) * prob_a2t_guided.detach()
    target_a2t = target_a2t / (target_a2t.sum(dim=1, keepdim=True) + 1e-8)
    loss_a2t = -torch.sum(target_a2t * torch.log(prob_a2t_guided + 1e-8), dim=1)
    loss_a2t = (loss_a2t * mask_a.squeeze(1).float()).sum() / (mask_a.sum() + 1e-8)

    prob_t2a = F.softmax(sim, dim=2)
    denom_t = prob_t2a.sum(dim=2, keepdim=True)
    prob_t2a_guided = torch.where(denom_t > 1e-6, prob_t2a / (denom_t + 1e-8), prob_t2a)
    
    target_t2a = alpha_hard * attn_map_hard_reshaped + (1.0 - alpha_hard) * prob_t2a_guided.detach()
    target_t2a = target_t2a / (target_t2a.sum(dim=2, keepdim=True) + 1e-8)
    loss_t2a = -torch.sum(target_t2a * torch.log(prob_t2a_guided + 1e-8), dim=2)
    loss_t2a = (loss_t2a * mask_t.squeeze(2).float()).sum() / (mask_t.sum() + 1e-8)

    loss_infoNCE = (loss_a2t + loss_t2a) / 2.0

    # 6. Duration 制約 (平均と分散)
    duration = prob_a2t_guided.sum(dim=2) 
    expected_duration = (audio_lens.float() / text_lens.float()).unsqueeze(1)
    loss_dur_mean = ((duration - expected_duration) ** 2) * mask_t.squeeze(2).float()
    loss_dur_mean = loss_dur_mean.sum() / (mask_t.sum() + 1e-8)
    
    mask_float = mask_t.squeeze(2).float()
    dur_mean_per_batch = (duration * mask_float).sum(dim=1) / (mask_float.sum(dim=1) + 1e-8)
    dur_var_per_batch = (((duration - dur_mean_per_batch.unsqueeze(1)) ** 2) * mask_float).sum(dim=1) / (mask_float.sum(dim=1) + 1e-8)
    loss_dur_var = dur_var_per_batch.mean()

    total_loss = loss_infoNCE + 0.05 * loss_dur_mean + 0.005 * loss_dur_var

    return total_loss, loss_infoNCE, prob_a2t_guided, attn_map_hard_raw