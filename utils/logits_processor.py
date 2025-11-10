from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
import torch

class CopyNgramPenalty(LogitsProcessor):
    def __init__(self, src_ngrams_per_row, n=3, penalty=1.0):
        """
        src_ngrams_per_row: list[dict[tuple[int,...], int]]  # maps (n-1)-gram -> next_id counts
        n: n-gram order
        penalty: subtract from the logit of the next token that would complete a copied n-gram
        """
        super().__init__()
        assert n >= 2
        self.src_maps = src_ngrams_per_row
        self.n = n
        self.penalty = float(penalty)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        B, L = input_ids.shape
        n = self.n
        for i in range(B):
            if L < n-1: 
                continue
            tail_prefix = tuple(input_ids[i, - (n-1):].tolist())  # last n-1 generated tokens
            nxt = self.src_maps[i].get(tail_prefix)
            if nxt is None:
                continue
            # 'nxt' can be int (single next id) or set/list of ids
            if isinstance(nxt, int):
                scores[i, nxt] -= self.penalty
            else:
                for tid in nxt:
                    scores[i, tid] -= self.penalty
        return scores
