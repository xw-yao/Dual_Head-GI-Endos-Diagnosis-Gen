# src/dataloader.py

import torch
from torch.utils.data import DataLoader

def collate_fn(batch):
    """Pads & stacks EndoDataset samples into a batch tensor dict."""
    input_ids      = torch.stack([b["input_ids"] for b in batch], dim=0)
    attention_mask = torch.stack([b["attention_mask"] for b in batch], dim=0)
    labels_text    = torch.stack([b["labels_text"] for b in batch], dim=0)
    labels_struct  = torch.stack([b["labels_struct"] for b in batch], dim=0)
    labels_eos     = torch.stack([b["labels_eos"] for b in batch], dim=0)
    exam_types     = [b["exam_type"] for b in batch]
    
    input_len = torch.tensor([int(b.get("input_len", 0)) for b in batch], dtype=torch.long)

    return {
        "exam_types": exam_types,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels_text": labels_text,
        "labels_struct": labels_struct,
        "labels_eos": labels_eos,
        "input_len": input_len,
    }

def make_dataloader(dataset, batch_size=4, shuffle=True, num_workers=0):
    """Convenience wrapper so train/eval scripts can import this directly."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
