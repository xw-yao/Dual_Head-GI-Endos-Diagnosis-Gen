# utils/stopper.py

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

class StopAfterAdviceLine(StoppingCriteria):
    def __init__(self, tok, start_len: int, min_adv_chars: int = 5):
        self.tok = tok
        self.start_len = int(start_len)
        self.min_adv_chars = int(min_adv_chars)

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        done = True
        for b in range(input_ids.size(0)):
            gen_ids = input_ids[b, self.start_len:].tolist()
            gen_ids_tail = gen_ids[-256:] if len(gen_ids) > 256 else gen_ids
            txt = self.tok.decode(gen_ids_tail, skip_special_tokens=True)

            apos = txt.find("建议：")
            if apos == -1:
                done = False
                continue

            tail = txt[apos + len("建议："):]
            if len(tail.strip()) < self.min_adv_chars:
                done = False
                continue

            # stop once advice seems "ended"
            if ("\n" not in tail) and (len(tail) < 60):
                done = False
                continue
        return done


