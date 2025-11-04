# utils/stoptag.py

import torch
from transformers import StoppingCriteria

class StopOnTag(StoppingCriteria):
    def __init__(self, tokenizer, tag="</DIAG>"):
        self.ids = tokenizer(tag, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    def __call__(self, input_ids, scores, **kwargs):
        # stop if the last len(self.ids) tokens match the tag
        window = input_ids[0, -len(self.ids):]
        return torch.equal(window, self.ids.to(input_ids.device))