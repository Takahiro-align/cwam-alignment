import torch
import math
import os
import argparse
import warnings
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

from data_loader import get_dataloaders, SimpleVocab
from alignment_loss_test import compute_ctc_loss, compute_alignment_loss
from model import CWAMTrainer

# パフォーマンス最適化設定
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

def log_alignment(writer, attn_map_hard, attn_map_soft, epoch):
    """アライメントマップをTensorBoardに記録する"""
    hard_img = attn_map_hard[0].squeeze(0).cpu().float().numpy().T  
    soft_img = attn_map_soft[0].cpu().float().numpy()  

    fig, axes = plt.subplots(1, 2, figsize=(16, 4))
    axes[0].imshow(soft_img, aspect='auto', origin='lower', interpolation='none')
    axes[0].set_title(f"Soft Alignment (Prob) Epoch {epoch}")
    
    axes[1].imshow(hard_img, aspect='auto', origin='lower', interpolation='none')
    axes[1].set_title(f"Hard Alignment (MAS) Epoch {epoch}")
    
    plt.tight_layout()
    writer.add_figure("Alignment/Map", fig, global_step=epoch)
    plt.close(fig)

def train_align(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 [GT Extraction] 2-Stage Training w/ Wedge Mask ({device})")

    vocab = SimpleVocab(args.vocab_path)
    model = CWAMTrainer(
        vocab_size=150, 
        bert_dim=512, 
        bert_path=args.bert_path
    ).to(device)
    
    # オプティマイザは最初 CTC Head 専用で初期化
    optimizer = torch.optim.AdamW(model.ctc_head.parameters(), lr=args.learning_rate, betas=(0.8, 0.99), weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda')

    # Workerの警告を抑制
    warnings.filterwarnings("ignore")
    train_loader, val_loader = get_dataloaders(
        filelist_path=args.filelist,
        vocab_path=args.vocab_path,
        batch_size=args.batch_size, 
        num_workers=args.num_workers
    )
    
    writer = SummaryWriter(log_dir=args.log_dir)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    global_step = 0
    current_stage = 1

    for epoch in range(1, args.epochs + 1):
        # --- フェーズ切り替え処理 ---
        if epoch == args.stage2_start_epoch:
            print(f"\n🔥 [Stage 2] Epoch {epoch}: CTC Wedge を用いたInfoNCE学習を開始します...")
            current_stage = 2
            
            for p in model.ctc_head.parameters():
                p.requires_grad = False
                
            trainable_params = list(model.acoustic_adapter.parameters()) + list(model.mas_proj.parameters())
            optimizer = torch.optim.AdamW(trainable_params, lr=1e-3, betas=(0.8, 0.99), weight_decay=0.01)

        model.train()
        model.text_encoder.eval() # BERTは全編通して凍結

        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Stage {current_stage}]")
        for batch in pbar:
            global_step += 1
            optimizer.zero_grad()
            
            hubert_seq = batch["hubert_seq"].to(device)
            audio_lens = batch["audio_lengths"].to(device)
            
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                if current_stage == 1:
                    phonemes = batch["phonemes"].to(device)
                    phoneme_lens = batch["phoneme_lengths"].to(device)
                    logits_audio = model.forward_ctc(hubert_seq)
                    loss = compute_ctc_loss(logits_audio, phonemes, audio_lens, phoneme_lens, blank_id=vocab.blank_id)
                else:
                    text = batch["text"].to(device)
                    text_lens = batch["text_lengths"].to(device)
                    z_text_proj, ctc_prior = model.forward_align(text, text_lens, hubert_seq)
                    loss, loss_infoNCE, prob_a2t_guided, attn_map_hard = compute_alignment_loss(
                        z_text_proj, hubert_seq, ctc_prior, 
                        text_lens, audio_lens, 
                        alpha_hard=0.05,       
                        softmax_scale=2.0      
                    )
                
            scaler.scale(loss).backward()
            
            all_trainable_params = [p for g in optimizer.param_groups for p in g['params']]
            torch.nn.utils.clip_grad_norm_(all_trainable_params, max_norm=1.0)
            
            scaler.step(optimizer)
            scaler.update()
            
            # --- ロギング ---
            if current_stage == 1:
                pbar.set_postfix({"CTC Loss": f"{loss.item():.3f}"})
                if global_step % 10 == 0:
                    writer.add_scalar("Loss/CTC", loss.item(), global_step)
            else:
                pbar.set_postfix({"NCE Loss": f"{loss_infoNCE.item():.3f}"})
                if global_step % 10 == 0:
                    writer.add_scalar("Loss/InfoNCE", loss_infoNCE.item(), global_step)

        # --- Validation ---
        if current_stage == 2:
            with torch.no_grad():
                batch = next(iter(val_loader))
                text = batch["text"].to(device)
                text_lens = batch["text_lengths"].to(device)
                hubert_seq = batch["hubert_seq"].to(device)
                audio_lens = batch["audio_lengths"].to(device)
                
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    z_text_proj, ctc_prior = model.forward_align(text, text_lens, hubert_seq)
                    _, _, prob_a2t_guided, attn_map_hard = compute_alignment_loss(
                        z_text_proj, hubert_seq, ctc_prior, 
                        text_lens, audio_lens, alpha_hard=1.0, softmax_scale=15.0
                    )
            log_alignment(writer, attn_map_hard, prob_a2t_guided, epoch)

        if epoch % args.save_interval == 0: 
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, f"align_gt_ep{epoch}.pth"))

    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CWAM Alignment Model")
    parser.add_argument("--filelist", type=str, default="filelists/align_train.txt", help="Path to training filelist")
    parser.add_argument("--vocab_path", type=str, default="vocab.json", help="Path to vocabulary JSON")
    parser.add_argument("--bert_path", type=str, default="phoneme_bert.pth", help="Path to pre-trained PhonemeBERT weights")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints_align", help="Directory to save checkpoints")
    parser.add_argument("--log_dir", type=str, default="logs/align_gt_extraction", help="Directory for TensorBoard logs")
    parser.add_argument("--batch_size", type=int, default=64, help="Training batch size")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of DataLoader workers")
    parser.add_argument("--epochs", type=int, default=50, help="Total number of epochs")
    parser.add_argument("--stage2_start_epoch", type=int, default=3, help="Epoch to start InfoNCE training (Stage 2)")
    parser.add_argument("--learning_rate", type=float, default=2e-3, help="Initial learning rate")
    parser.add_argument("--save_interval", type=int, default=10, help="Epoch interval to save model checkpoints")
    
    args = parser.parse_args()
    
    import multiprocessing
    multiprocessing.freeze_support()
    train_align(args)