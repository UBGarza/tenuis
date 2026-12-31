"""Makes the reference outputs that tests/parity.rs compares tenuis with, using Python's
ONNX Runtime. Run it through scripts/python-reference.sh, which installs what it needs.

    reference.py MODELS_FOLDER OUTPUT_FOLDER                  the saved inputs, on this machine
    reference.py MODELS_FOLDER OUTPUT_FOLDER --texts FOLDER   inputs made from the text files there

The text files are e5.texts.txt (one text per line) and minilm.pairs.txt (a query, a tab and
a passage per line). Writes a .json file with the inputs and an .f32 file with the outputs for
each model. Without --texts, also prints how far this machine's outputs are from the saved
ones. That difference is information, not a failure: ONNX Runtime can give slightly different
numbers on different processors.
"""

import argparse
import hashlib
import json
import os
import platform
import urllib.request
from pathlib import Path

os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # before onnxruntime loads

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

SAVED = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
E5 = "multilingual-e5-small/761b726dd34fb83930e26aab4e9ac3899aa1fa78/onnx/model_quantized.onnx"
MINILM = "ms-marco-MiniLM-L6-v2/233902d25c440f23af6f7d6e94d2946bac0bee0a/onnx/model_quint8_avx2.onnx"
MOBILENET = "mobilenetv2-12/23a2a25eaaa6fcd61865414c8a1acf13dda66b7a/mobilenetv2-12.onnx"


def tokenizer(owner, model, sha256, max_tokens):
    from tokenizers import Tokenizer

    name, revision = model.split("/")[:2]
    url = f"https://huggingface.co/{owner}/{name}/resolve/{revision}/tokenizer.json"
    with urllib.request.urlopen(url) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(f"{url} has an unexpected SHA-256")
    result = Tokenizer.from_str(data.decode("utf-8"))
    result.no_padding()
    result.enable_truncation(max_tokens)
    return result


def lines(path):
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def e5_inputs(folder):
    texts = lines(folder / "e5.texts.txt")
    encoder = tokenizer("Xenova", E5, "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39", 256)
    return {"model": E5, "texts": [{"text": t, "tokens": encoder.encode(t).ids} for t in texts]}


def e5_outputs(session, inputs):
    """A vector per text: the mean of the token vectors, scaled to length 1. One text per run."""
    vectors = []
    for row in inputs["texts"]:
        ids = np.array([row["tokens"]], dtype=np.int64)
        hidden = session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids),
                                    "token_type_ids": np.zeros_like(ids)})[0][0]
        vector = hidden.sum(axis=0) / np.float32(ids.size)
        vectors.append(vector / np.linalg.norm(vector))
    return np.array(vectors)


def minilm_inputs(folder):
    pairs = [line.split("\t") for line in lines(folder / "minilm.pairs.txt")]
    encoder = tokenizer("cross-encoder", MINILM, "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66", 512)
    encoder.enable_padding()
    rows = encoder.encode_batch([tuple(pair) for pair in pairs])
    return {"model": MINILM, "pairs": pairs, "input_ids": [r.ids for r in rows],
            "attention_mask": [r.attention_mask for r in rows], "token_type_ids": [r.type_ids for r in rows]}


def minilm_outputs(session, inputs):
    """A score per pair, unprocessed. All pairs in one padded batch."""
    names = ("input_ids", "attention_mask", "token_type_ids")
    return session.run(None, {n: np.array(inputs[n], dtype=np.int64) for n in names})[0]


def mobilenet_inputs(_folder):
    return {"model": MOBILENET, "images": 3}


def mobilenet_outputs(session, inputs):
    """1000 class scores per image, unprocessed. All images in one batch.

    The images are computed patterns, so that no image files or decoders are needed.
    tests/parity.rs makes the same ones."""
    image, channel, y, x = np.indices((inputs["images"], 3, 224, 224))
    pixels = ((image + 1) * x + 2 * (channel + 1) * y + 60 * channel) % 256
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    return session.run(None, {"input": (pixels.astype(np.float32) / np.float32(255) - mean) / std})[0]


REFERENCES = {
    "e5": (E5, e5_inputs, e5_outputs),
    "minilm": (MINILM, minilm_inputs, minilm_outputs),
    "mobilenet": (MOBILENET, mobilenet_inputs, mobilenet_outputs),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--texts", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"reference: Python {platform.python_version()}, onnxruntime {ort.__version__}, "
          f"{platform.system()} {platform.machine()}")
    for name, (model, make_inputs, run) in REFERENCES.items():
        if args.texts:
            inputs = make_inputs(args.texts)
        else:
            inputs = json.loads((SAVED / f"{name}.json").read_text(encoding="utf-8"))
        options = ort.SessionOptions()
        options.log_severity_level = 3
        session = ort.InferenceSession(args.models / model, options, providers=["CPUExecutionProvider"])
        outputs = run(session, inputs).astype("<f4")
        if not args.texts:
            saved = np.fromfile(SAVED / f"{name}.f32", "<f4").reshape(outputs.shape)
            print(f"reference: {name}: maximum difference from the saved outputs {np.abs(outputs - saved).max():.3e}")
        text = json.dumps(inputs, ensure_ascii=False, separators=(",", ":")).replace("],[", "],\n[").replace("},{", "},\n{")
        (args.output / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")
        outputs.tofile(args.output / f"{name}.f32")


main()
