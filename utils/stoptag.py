# utils/stoptag.py

from transformers import StoppingCriteria

class StopOnAnySequence(StoppingCriteria):
    def __init__(self, stop_seqs_ids):
        # list of lists of ints
        self.stop = [tuple(s) for s in stop_seqs_ids]
        # sort by length desc so longer wins if overlapping
        self.stop.sort(key=len, reverse=True)

    def __call__(self, input_ids, scores, **kwargs):
        # input_ids: [B, T]
        for row in input_ids:
            t = row.tolist()
            for seq in self.stop:
                L = len(seq)
                if L <= len(t) and tuple(t[-L:]) == seq:
                    return True
        return False
