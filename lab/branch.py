"""Share an Electra prefix and run both tails. Personal graphs stay in memory."""

import copy
from io import BytesIO

import numpy as np
import torch
from torch import nn

from .models import Projection
from .retain import combine


class Branch(nn.Module):
    """Inference only. Both heads return uncalibrated logits in a fixed order."""

    def __init__(self, pair):
        super().__init__()
        if not pair.rank or pair.training:
            raise ValueError("Expected a frozen LoRA pair in eval mode")
        base, adapted = pair.base, pair.adapter
        encoder = base.encoder
        blocks = encoder.encoder.layer
        other = adapted.encoder.encoder.layer
        if len(blocks) != 12 or len(other) != 12:
            raise ValueError("Expected two 12-layer encoders")
        for original, updated in [
            (encoder.embeddings, adapted.encoder.embeddings),
            (encoder.embeddings_project, adapted.encoder.embeddings_project),
            (blocks[:8], other[:8]),
        ]:
            a, b = original.state_dict(), updated.state_dict()
            if a.keys() != b.keys() or any(not torch.equal(a[k], b[k]) for k in a):
                raise ValueError("Different prefix weights")
        self.embeddings = encoder.embeddings
        self.project = encoder.embeddings_project
        self.shared = blocks[:8]
        self.first, self.second = blocks[8:], other[8:]
        self.base_head, self.personal_head = base.head, adapted.head
        self.old, self.extra = pair.old, pair.extra
        self.eval()

    @staticmethod
    def layers(layers, z, mask):
        for layer in layers:
            z = layer(z, attention_mask=mask)[0]
        return z

    def forward(self, x):
        z = self.project(self.embeddings(input_ids=x))
        mask = x.eq(0)[:, None, None, :].to(z.dtype) * torch.finfo(z.dtype).min
        z = self.layers(self.shared, z, mask)
        first = self.base_head(self.layers(self.first, z, mask)[:, 0])
        second = self.personal_head(self.layers(self.second, z, mask)[:, 0])
        return torch.cat([first, second], dim=1)

    def merged(self):
        """Materialize delta weights on a copy, leaving shared base matrices intact."""
        model = copy.deepcopy(self)
        for layer in model.second:
            attn = layer.attention.self
            for key in ("query", "value"):
                original = getattr(attn, key)
                if not isinstance(original, Projection) or original.adapter is None:
                    raise ValueError("Missing Q/V adapter")
                a, b = original.adapter
                linear = nn.Linear(original.in_features, original.out_features)
                with torch.no_grad():
                    linear.weight.copy_(original.weight + b.weight @ a.weight)
                    linear.bias.copy_(original.bias)
                setattr(attn, key, linear)
        return model.eval()


class SharedDecision(nn.Module):
    def __init__(self, pair):
        super().__init__()
        self.branch = Branch(pair)
        self.eval()

    def forward(self, x):
        scores = self.branch(x)
        return combine(scores[:, 0], self.branch.old, scores[:, 1], self.branch.extra)


def graph(branch):
    import onnx

    buf = BytesIO()
    torch.onnx.export(
        branch.merged(),
        (torch.tensor([[2, 5, 7, 3]], dtype=torch.int32),),
        buf,
        input_names=["tokens"],
        output_names=["logits"],
        dynamic_axes={"tokens": {1: "length"}},
        opset_version=18,
        dynamo=False,
    )
    model = onnx.load_from_string(buf.getvalue())
    onnx.checker.check_model(model)
    return model


def quantize(model, *, keep_fp32=()):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    # Rewrite constant-weight MatMuls only. The attention products and heads stay FP32.
    result = copy.deepcopy(model)
    g = result.graph
    weights = {w.name: w for w in g.initializer}
    packed = {}
    keep = set(keep_fp32)
    skipped = set()
    activations = {}
    nodes = []

    def add(op, inputs, outputs, **attrs):
        nodes.append(
            helper.make_node(op, inputs, outputs, name=outputs[0] + "_node", **attrs)
        )

    for i, node in enumerate(g.node):
        if node.op_type != "MatMul" or node.input[1] not in weights:
            nodes.append(node)
            continue
        if node.name in keep:
            nodes.append(node)
            skipped.add(node.name)
            continue
        x, w = node.input
        tag = f"qmm{i}"
        if w not in packed:
            matrix = numpy_helper.to_array(weights[w])
            if matrix.ndim != 2 or matrix.dtype != np.float32:
                raise ValueError("Expected FP32 linear weight")
            scale = np.abs(matrix).max(axis=0) / np.float32(127)
            scale[scale == 0] = 1
            q = np.rint(matrix / scale).clip(-127, 127).astype(np.int8)
            packed[w] = (tag + "_weight", tag + "_scale", tag + "_zero")
            for arr, name in zip(
                (q, scale, np.zeros_like(scale, dtype=np.int8)), packed[w], strict=True
            ):
                g.initializer.append(numpy_helper.from_array(arr, name))
        if x not in activations:
            activations[x] = [tag + "_x", tag + "_xs", tag + "_xz"]
            add("DynamicQuantizeLinear", [x], activations[x])
        qx, xs, xz = activations[x]
        qw, ws, wz = packed[w]
        add("MatMulInteger", [qx, qw, xz, wz], [tag + "_product"])
        add("Cast", [tag + "_product"], [tag + "_fp"], to=TensorProto.FLOAT)
        add("Mul", [xs, ws], [tag + "_combined"])
        add("Mul", [tag + "_fp", tag + "_combined"], list(node.output))
    if keep != skipped:
        raise ValueError("Unmatched FP32 projection")
    if not packed:
        raise ValueError("No constant matrix products")
    del g.node[:]
    g.node.extend(nodes)
    used = {v for n in nodes for v in n.input}
    for w in packed.keys() - used:
        g.initializer.remove(weights[w])
    onnx.checker.check_model(result)
    return result


def session(model, *, profile_prefix=None):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    if profile_prefix is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_prefix)
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )


def score(engine, inputs):
    # One unpadded message per call. Never share activation ranges across SMS.
    results = np.concatenate([engine.run(None, {"tokens": x})[0] for x in inputs])
    if results.shape != (len(inputs), 2) or not np.isfinite(results).all():
        raise ValueError("Invalid branch outputs")
    return torch.from_numpy(results)
