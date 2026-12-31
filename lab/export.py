"""Portable fixed-shape CNN export. No training texts or weights committed."""

import argparse
import functools
import json
import operator

import numpy as np
import torch
from torch import nn

from base.cnn import CharacterCNN
from base.fetch import ROOT
from base.model import normalize
from base.predict import load_model
from base.probes import EXAMPLES

from .common import OUT, dump, encode
from .personal import load


class Portable(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens):
        if isinstance(self.model, CharacterCNN):
            # BOS and EOS are always present. Avoid the Core ML integer clamp_min conversion.
            x = self.model.embedding(tokens).transpose(1, 2)
            mask = tokens.ne(0).unsqueeze(1).float()
            h = (
                torch.relu(torch.cat([layer(x) for layer in self.model.convs], 1))
                * mask
            )
            features = self.model.encoder(
                torch.cat([h.amax(2), h.sum(2) / mask.sum(2)], 1)
            )
        else:
            features = self.model.features(tokens)
        return self.model.head(features), features


def inputs(ck):
    ids = {c: i for i, c in enumerate(ck["alphabet"], 4)}
    examples = functools.reduce(operator.iadd, EXAMPLES.values(), []) + [
        "가",
        "[국제발신] 앱 인증 ００００００",
        "🕊️",
        "가" * 512,
        "Ａ B\u200bC",
    ]
    for text in examples:
        seq = encode(normalize(text)[0], ids)
        yield text, torch.tensor([seq + [0] * (514 - len(seq))], dtype=torch.int32)


def main():
    import coremltools as ct
    import onnx
    import onnxruntime as ort

    torch.set_num_threads(1)
    cli = argparse.ArgumentParser()
    cli.add_argument("--checkpoint", choices=("v21", "optuna"), default="v21")
    args = cli.parse_args()
    if args.checkpoint == "v21":
        name = "v2.1"
        model, cut = load_model(name)
        ck = {"alphabet": model.alphabet, "threshold": cut}
    else:
        winner = json.loads((OUT / "optuna.json").read_text())["best"]
        name = f"search{winner}_2718"
        model, ck = load(name)
    net = Portable(model).eval()
    assets = ROOT / "ios" / "Generated"
    assets.mkdir(exist_ok=True)
    example = next(inputs(ck))[1]
    file = OUT / f"{args.checkpoint}.onnx"
    torch.onnx.export(
        net,
        (example,),
        str(file),
        input_names=["tokens"],
        output_names=["logit", "features"],
        dynamo=False,
        opset_version=17,
    )
    onnx.checker.check_model(onnx.load(file))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    ortmodel = ort.InferenceSession(
        str(file), options, providers=["CPUExecutionProvider"]
    )
    diffs = []
    fixtures = []
    with torch.inference_mode():
        for text, x in inputs(ck):
            outputs = ortmodel.run(None, {"tokens": x.numpy()})
            truth = net(x)
            torch.testing.assert_close(truth[1], model.features(x))
            torch.testing.assert_close(truth[0].flatten(), model(x))
            diff = [
                float(np.max(np.abs(a - b.numpy()))) for a, b in zip(outputs, truth)
            ]
            if max(diff) > 1e-4:
                raise ValueError(diff)
            diffs.append(max(diff))
            fixtures.append(
                {"text": text, "ids": x[x != 0].tolist(), "logit": truth[0].item()}
            )
    traced = torch.jit.trace(net, example)
    spec = ct.convert(
        traced,
        inputs=[ct.TensorType(name="tokens", shape=(1, 514), dtype=np.int32)],
        outputs=[
            ct.TensorType(name="logit", dtype=np.float32),
            ct.TensorType(name="features", dtype=np.float32),
        ],
        minimum_deployment_target=ct.target.iOS16,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    path = assets / "AdaptiveCNN.mlpackage"
    spec.save(str(path))
    verified = ct.models.MLModel(str(path), skip_model_load=True).get_spec()
    assert [v.name for v in verified.description.output] == ["logit", "features"]
    dump(
        assets / "Metadata.json",
        {
            "alphabet": [ord(c) for c in ck["alphabet"]],
            "threshold": ck["threshold"],
            "checkpoint": name,
            "fixtures": fixtures,
        },
    )
    report = {
        "checkpoint": name,
        "onnx_bytes": file.stat().st_size,
        "coreml_bytes": sum(f.stat().st_size for f in path.rglob("*") if f.is_file()),
        "cases": len(diffs),
        "onnx_max_absolute_error": max(diffs),
        "coreml_runtime_verified": False,
    }
    dump(OUT / f"export_{args.checkpoint}.json", report)
    dump(ROOT / "reports" / f"export_{args.checkpoint}.json", report)
    print(report)


if __name__ == "__main__":
    main()
