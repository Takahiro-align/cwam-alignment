import torch
from torch.utils.data import Dataset, DataLoader
import json
import random

class SimpleVocab:
    def __init__(self, vocab_path):
        with open(vocab_path, 'r', encoding='utf-8') as f:
            self.token2id = json.load(f)
        self.unk_id = self.token2id.get("[UNK]", 0)
        self.cls_id = self.token2id.get("[CLS]")
        self.sep_id = self.token2id.get("[SEP]")
        self.blank_id = self.token2id.get("[BLANK]")
        
    def get_id(self, token):
        return self.token2id.get(token, self.unk_id)

class AlignmentDataset(Dataset):
    def __init__(self, filelist_path, vocab):
        with open(filelist_path, 'r', encoding='utf-8') as f:
            self.data = [line.strip().split('|') for line in f if line.strip()]
        self.vocab = vocab
        random.seed(1234)
        random.shuffle(self.data)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        hubert_path, text = self.data[idx]

        text_ids = [self.vocab.cls_id, self.vocab.blank_id]
        phoneme_ids = []
        for p in text.split():
            p_id = self.vocab.get_id(p)
            text_ids.extend([p_id, self.vocab.blank_id])
            phoneme_ids.append(p_id) 
        text_ids.append(self.vocab.sep_id)
        
        text_tensor = torch.LongTensor(text_ids)
        phoneme_tensor = torch.LongTensor(phoneme_ids)

        hubert_tensor = torch.load(hubert_path, weights_only=True)
        if hubert_tensor.size(1) == 1024: 
            hubert_tensor = hubert_tensor.transpose(0, 1)

        return text_tensor, hubert_tensor, phoneme_tensor

class AlignmentCollate:
    def __call__(self, batch):
        _, ids_sorted_decreasing = torch.sort(
            torch.LongTensor([x[1].size(1) for x in batch]), dim=0, descending=True
        )

        max_text_len = max([x[0].size(0) for x in batch])
        max_audio_len = max([x[1].size(1) for x in batch])
        max_phoneme_len = max([x[2].size(0) for x in batch])
        C = batch[0][1].size(0) 

        text_padded = torch.zeros(len(batch), max_text_len, dtype=torch.long)
        hubert_padded = torch.zeros(len(batch), C, max_audio_len, dtype=torch.float)
        phoneme_padded = torch.zeros(len(batch), max_phoneme_len, dtype=torch.long)

        text_lengths = torch.LongTensor(len(batch))
        audio_lengths = torch.LongTensor(len(batch))
        phoneme_lengths = torch.LongTensor(len(batch))

        for i, idx in enumerate(ids_sorted_decreasing):
            text, hubert, phoneme = batch[idx]
            text_padded[i, :text.size(0)] = text
            text_lengths[i] = text.size(0)
            hubert_padded[i, :, :hubert.size(1)] = hubert
            audio_lengths[i] = hubert.size(1)
            phoneme_padded[i, :phoneme.size(0)] = phoneme
            phoneme_lengths[i] = phoneme.size(0)

        return {
            "text": text_padded,
            "text_lengths": text_lengths,
            "phonemes": phoneme_padded,
            "phoneme_lengths": phoneme_lengths,
            "hubert_seq": hubert_padded, 
            "audio_lengths": audio_lengths
        }

def get_dataloaders(filelist_path, vocab_path, batch_size=16, num_workers=4, worker_init_fn=None):
    vocab = SimpleVocab(vocab_path)
    dataset = AlignmentDataset(filelist_path, vocab)
    
    val_size = max(1, len(dataset) // 100)
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [len(dataset) - val_size, val_size], generator=torch.Generator().manual_seed(1234)
    )

    collate_fn = AlignmentCollate()
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, collate_fn=collate_fn, 
        worker_init_fn=worker_init_fn, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, collate_fn=collate_fn, pin_memory=True
    )

    return train_loader, val_loader