# src/models.py

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

class DualHeadLM(nn.Module):
    def __init__(self, model_name: str = None, struct_spec=None, hidden_dim: int = 1024, dropout: float = 0.1, **kwargs):
        """
        Shared decoder backbone with two prediction heads:
            - Head-A: language modeling (free-text generation)
            - Head-B: structured slot prediction
            - EOS-cls: slot presence classification
        """
        super().__init__()
        if model_name is None and "model_name" in kwargs:
            model_name = kwargs["model_name"]

        # trust_remote_code for Qwen
        self.backbone = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            dtype=(torch.float16 if torch.cuda.is_available() else torch.float32),
        )
        self.struct_spec = struct_spec

         # ---- sanity check for struct_spec ----
        assert struct_spec is not None and hasattr(struct_spec, "total_dim"), \
            "[DualHeadLM] struct_spec must be a StructSpec with .total_dim and .slots"

        # backbone shape/device/dtype
        d_model = self.backbone.get_input_embeddings().weight.shape[1]
        bb_param = next(self.backbone.parameters())
        bb_device = bb_param.device
        bb_dtype  = bb_param.dtype

        # Heads created on SAME device/dtype as backbone
        self.pool = nn.Linear(d_model, hidden_dim, device=bb_device, dtype=bb_dtype)
        self.dropout = nn.Dropout(dropout)

        self.struct_head_fc1 = nn.Linear(hidden_dim, hidden_dim, device=bb_device, dtype=bb_dtype)
        self.struct_head_fc2 = nn.Linear(hidden_dim, struct_spec.total_dim, device=bb_device, dtype=bb_dtype)

        self.eos_fc1 = nn.Linear(hidden_dim, hidden_dim // 2, device=bb_device, dtype=bb_dtype)
        self.eos_fc2 = nn.Linear(hidden_dim // 2, len(struct_spec.slots), device=bb_device, dtype=bb_dtype)
        
        # ---- shape sanity checks ----
        assert self.struct_head_fc2.out_features == struct_spec.total_dim, \
            f"[DualHeadLM] struct_head_fc2.out_features={self.struct_head_fc2.out_features} vs spec.total_dim={struct_spec.total_dim}"
        assert self.eos_fc2.out_features == len(struct_spec.slots), \
            f"[DualHeadLM] eos_fc2.out_features={self.eos_fc2.out_features} vs num_slots={len(struct_spec.slots)}"
        
        print(f"[init] struct_dim={self.struct_head_fc2.out_features}  num_slots={len(struct_spec.slots)}")

        self.act = nn.GELU()
        # LM head is inside backbone; expose a handle if you want
        self.lm_head = self.backbone.lm_head

    def forward(self, input_ids, attention_mask, labels_text=None):
        out = self.backbone.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False)
        last = out.last_hidden_state  # [B, T, d_model], dtype typically fp16 on GPU

        # ----- Head-B / EOS path uses SAME dtype as our head layers -----
        head_dtype  = self.pool.weight.dtype
        head_device = self.pool.weight.device

        # Cast attention mask to head dtype for math
        am_head = attention_mask.to(device=head_device)
        last_head = last.to(dtype=head_dtype, device=head_device)

        # mean-pool
        denom = am_head.sum(1, keepdim=True).clamp_min(1)
        pooled = (last_head * am_head.unsqueeze(-1)).sum(1) / denom
        pooled = self.dropout(self.pool(pooled))  # (B, hidden_dim), same dtype as heads

        # struct head
        h = self.act(self.struct_head_fc1(pooled))
        h = self.act(h)
        struct_logits = self.struct_head_fc2(h)  # (B, total_dim)

        # eos head
        e = self.act(self.eos_fc1(pooled))
        eos_logits = self.eos_fc2(self.act(e))   # (B, num_slots)

        # ----- LM logits stay on backbone dtype/device -----
        lm_logits = self.lm_head(last)           # (B, T, vocab)

        return lm_logits, struct_logits, eos_logits
