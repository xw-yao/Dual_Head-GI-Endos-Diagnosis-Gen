# src/models.py

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

class DualHeadLM(nn.Module):
    def __init__(self, model_name: str = None, struct_spec=None, hidden_dim: int = 1024, dropout: float = 0.1, torch_dtype=torch.float32, **kwargs):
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
            torch_dtype=torch_dtype,
        )
        # ensure we can access hidden states from the LM forward
        self.backbone.config.output_hidden_states = True
        self.backbone.config.use_cache = False  # avoids shape surprises in training
        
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

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
            **kwargs,
        )
        lm_logits = out.logits  # [B, T, V]

        if out.hidden_states is None:
            raise RuntimeError("[DualHeadLM] hidden_states is None; ensure output_hidden_states=True")
        seq = out.hidden_states[-1]  # [B, T, d_model]

        # Masked mean-pool (structured head)
        if attention_mask is None:
            pooled = seq.mean(dim=1)
        else:
            m = attention_mask.unsqueeze(-1).type_as(seq)  # [B, T, 1]
            pooled = (seq * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

        # Match head dtype/device (useful under AMP/LoRA)
        head_dtype  = self.pool.weight.dtype
        head_device = self.pool.weight.device
        pooled = pooled.to(dtype=head_dtype, device=head_device)

        h = self.dropout(self.act(self.pool(pooled)))

        # Structured head
        h_s = self.act(self.struct_head_fc1(h))
        struct_logits = self.struct_head_fc2(h_s)  # [B, total_dim]

        # EOS head: reads the hidden state of the last non-pad token. In training,
        # EndoDataset ends every sequence with EOS, so this is the EOS state.
        # (With prompt-only input there is no EOS; eos_logits are not used there.)
        B, T = seq.shape[:2]
        if attention_mask is None:
            last_pos = torch.full((B,), T - 1, dtype=torch.long, device=seq.device)
        else:
            positions = torch.arange(T, device=seq.device)
            last_pos = (attention_mask.to(seq.device).long() * positions).argmax(dim=1)
        eos_state = seq[torch.arange(B, device=seq.device), last_pos]  # [B, d_model]
        eos_state = eos_state.to(dtype=head_dtype, device=head_device)

        h_eos = self.dropout(self.act(self.pool(eos_state)))
        h_e = self.act(self.eos_fc1(h_eos))
        eos_logits = self.eos_fc2(h_e)             # [B, num_slots]

        return lm_logits, struct_logits, eos_logits

