"""Makes the small models in tests/fixtures that tests/data_types.rs runs. A maintainer runs
this when a model changes; the tests use the committed files.

    target/python/bin/python -m pip install onnx==1.24.0     (Scripts/python.exe on Windows)
    target/python/bin/python scripts/make-test-models.py
"""

from pathlib import Path

import onnx
from onnx import TensorProto as T
from onnx import helper

FOLDER = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def save(name, nodes, inputs, outputs):
    def values(types):
        return [helper.make_tensor_value_info(n, t, ["n"]) for n, t in types.items()]

    graph = helper.make_graph(nodes, name, values(inputs), values(outputs))
    model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 21)])
    onnx.checker.check_model(model, full_check=True)
    (FOLDER / f"{name}.onnx").write_bytes(model.SerializeToString(deterministic=True))


def cast(source, target, to):
    return helper.make_node("Cast", [source], [target], to=to)


# Every supported type goes in and comes out. The casts make ONNX Runtime read each value.
save(
    "types",
    [
        cast("f16", "f16_as_f32", T.FLOAT),
        cast("f32", "f32_as_f16", T.FLOAT16),
        cast("i32", "i32_as_i64", T.INT64),
        cast("i64", "i64_as_i32", T.INT32),
        helper.make_node("Identity", ["f16"], ["f16_same"]),
        helper.make_node("Identity", ["i32"], ["i32_same"]),
    ],
    {"f16": T.FLOAT16, "f32": T.FLOAT, "i32": T.INT32, "i64": T.INT64},
    {"f16_as_f32": T.FLOAT, "f32_as_f16": T.FLOAT16, "i32_as_i64": T.INT64,
     "i64_as_i32": T.INT32, "f16_same": T.FLOAT16, "i32_same": T.INT32},
)
# An unsupported type, as wide as f16.
save("unsupported", [cast("f32", "u16", T.UINT16)], {"f32": T.FLOAT}, {"u16": T.UINT16})
