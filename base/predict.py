"""Run a single local inference. No text is printed or saved."""
import argparse
from getpass import getpass
import json
import sys

import torch

from .cnn import CharacterCNN
from .fetch import ROOT
from .model import BaseModel, compact, encode, normalize, pack


def load_model(version='v1'):
    filename, fmt = {'v1': ('base.pt', 1), 'v2': ('cnn.pt', 2),
                     'v2.1': ('cnn_v21.pt', 21)}[version]
    checkpoint = torch.load(ROOT / 'artifacts' / filename, map_location='cpu', weights_only=True)
    if checkpoint['format'] != fmt:
        raise ValueError('Unexpected checkpoint version')
    model = BaseModel() if fmt == 1 else CharacterCNN(checkpoint['alphabet'])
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
    tokenize, collate = (model.encode, model.pack) if isinstance(model, CharacterCNN) else (encode, pack)
    scores = model(*collate([tokenize(view) for view in views])).tolist()
    action = 'spam' if scores[0] > cut else 'allow'
    if international and action == 'allow' and scores[1] > cut:
        action = 'review'
    return dict(action=action, international=international, logit=round(scores[0], 4),
                extra_logit=round(scores[1], 4) if international else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', choices=('v1', 'v2', 'v2.1'), default='v1')
    model, cut = load_model(parser.parse_args().version)
    raw = getpass('문자 입력 > ') if sys.stdin.isatty() else sys.stdin.read()
    print(json.dumps(classify(model, cut, raw), ensure_ascii=False))
