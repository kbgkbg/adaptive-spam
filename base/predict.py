"""Run a single local inference. No text is printed or saved."""
from getpass import getpass
import json
import sys

import torch

from .fetch import ROOT
from .model import BaseModel, compact, encode, normalize, pack


def load_model():
    checkpoint = torch.load(ROOT / 'artifacts/base.pt', map_location='cpu', weights_only=True)
    if checkpoint['format'] != 1:
        raise ValueError('Unexpected checkpoint version')
    model = BaseModel()
    model.load_state_dict(checkpoint['state'])
    return model.eval(), checkpoint['threshold']


@torch.inference_mode()
def classify(model, cut, raw):
    text, international = normalize(raw)
    folded = compact(text)
    if not folded:
        return dict(action='allow', international=international, logit=None)
    # Extra inference may trigger review, never promote the tag alone to spam.
    views = [text, folded] if international else [text]
    scores = model(*pack([encode(view) for view in views])).tolist()
    action = 'spam' if scores[0] > cut else 'allow'
    if international and action == 'allow' and scores[1] > cut:
        action = 'review'
    return dict(action=action, international=international, logit=round(scores[0], 4),
                extra_logit=round(scores[1], 4) if international else None)


if __name__ == '__main__':
    model, cut = load_model()
    raw = getpass('문자 입력 > ') if sys.stdin.isatty() else sys.stdin.read()
    print(json.dumps(classify(model, cut, raw), ensure_ascii=False))
