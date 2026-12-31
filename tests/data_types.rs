//! Every supported data type, in and out of ONNX Runtime. The models are made by
//! scripts/make-test-models.py.

mod common;

use common::env_path;
use std::path::Path;
use tenuis::{DataType, Error, F16, Runtime, Session, Tensor};

fn load(model: &str) -> Result<Session, Error> {
    let runtime = Runtime::load(env_path("TENUIS_ORT_LIB")).unwrap();
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    Session::builder(&runtime).load(folder.join(model))
}

fn f16s(bits: &[u16]) -> Vec<F16> {
    bits.iter().map(|&b| F16::from_bits(b)).collect()
}

/// Runs types.onnx, which has one input of each type and all of the same length.
fn run_types(f16: &[u16], f32: &[f32], i32: &[i32], i64: &[i64]) -> Vec<Tensor> {
    let shape = [f16.len()];
    let outputs = load("types.onnx").unwrap().run(&[
        ("f16", &Tensor::from_f16(&shape, f16s(f16)).unwrap()),
        ("f32", &Tensor::from_f32(&shape, f32.to_vec()).unwrap()),
        ("i32", &Tensor::from_i32(&shape, i32.to_vec()).unwrap()),
        ("i64", &Tensor::from_i64(&shape, i64.to_vec()).unwrap()),
    ]);
    let outputs = outputs.unwrap();
    assert_eq!(outputs.len(), 6);
    assert!(outputs.iter().all(|o| o.shape() == shape));
    outputs
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB"]
fn reports_every_data_type() {
    use DataType::*;
    let session = load("types.onnx").unwrap();
    let types: Vec<_> = session.inputs().iter().map(|v| v.data_type()).collect();
    assert_eq!(types, [F16, F32, I32, I64]);
    let types: Vec<_> = session.outputs().iter().map(|v| v.data_type()).collect();
    assert_eq!(types, [F32, F16, I64, I32, F16, I32]);
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB"]
fn onnx_runtime_reads_and_writes_the_same_values() {
    // 1, -2, the largest finite f16, the smallest above zero, infinity.
    let f16 = [0x3C00, 0xC000, 0x7BFF, 0x0001, 0x7C00];
    let f32 = [1.0, -2.0, 65504.0, 2f32.powi(-24), f32::INFINITY];
    let i32 = [i32::MIN, -1, 0, 1, i32::MAX];
    let i64 = i32.map(i64::from);

    let outputs = run_types(&f16, &f32, &i32, &i64);
    assert_eq!(outputs[0].as_f32().unwrap(), f32);
    assert_eq!(outputs[1].as_f16().unwrap(), f16s(&f16));
    assert_eq!(outputs[2].as_i64().unwrap(), i64);
    assert_eq!(outputs[3].as_i32().unwrap(), i32);
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB"]
fn f16_bits_are_not_changed() {
    // Negative zero, and NaNs that differ only in their sign and payload.
    let f16 = [0x8000, 0x7E00, 0xFE00, 0x7E01];
    let outputs = run_types(&f16, &[0.0; 4], &[7, 8, 9, 10], &[0; 4]);
    assert_eq!(outputs[4].as_f16().unwrap(), f16s(&f16));
    assert_eq!(outputs[5].as_i32().unwrap(), [7, 8, 9, 10]);
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB"]
fn empty_tensors_of_every_type_work() {
    let outputs = run_types(&[], &[], &[], &[]);
    assert_eq!(outputs[1].as_f16(), Some(&[][..]));
    assert_eq!(outputs[3].as_i32(), Some(&[][..]));
}

#[test]
#[ignore = "needs TENUIS_ORT_LIB"]
fn unsupported_types_are_named() {
    match load("unsupported.onnx") {
        Err(Error::Unsupported { name, .. }) => assert_eq!(name, "u16"),
        other => panic!("{other:?}"),
    }
}
