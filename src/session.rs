//! Loading models and running them.

use crate::runtime::{Api, ort};
use crate::tensor::Data;
use crate::{DataType, Error, Runtime, Tensor, sys};
use std::ffi::{CStr, CString, c_char};
use std::fmt;
use std::path::Path;
use std::ptr;

/// Where a model runs. tenuis supports only the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Device {
    /// The CPU, using ONNX Runtime's own implementation.
    #[default]
    Cpu,
}

/// Name, data type and shape of a model input or output.
#[derive(Debug, Clone)]
pub struct ValueInfo {
    name: String,
    data_type: DataType,
    shape: Vec<Option<usize>>,
}

impl ValueInfo {
    /// The name, which [`Session::run`] needs for inputs.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The type of the elements.
    pub fn data_type(&self) -> DataType {
        self.data_type
    }

    /// The size of each dimension, or `None` where the model allows any size.
    pub fn shape(&self) -> &[Option<usize>] {
        &self.shape
    }
}

/// Settings for loading a model. Made by [`Session::builder`].
#[derive(Debug, Clone)]
pub struct SessionBuilder {
    runtime: Runtime,
    device: Device,
    intra_op_threads: usize,
}

impl SessionBuilder {
    /// Where to run the model. Defaults to the CPU.
    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    /// How many threads one operation inside the model may use. 0, the default, lets ONNX
    /// Runtime choose. This is separate from how many threads call [`Session::run`].
    pub fn intra_op_threads(mut self, n: usize) -> Self {
        self.intra_op_threads = n;
        self
    }

    /// Loads an ONNX model file.
    ///
    /// Fails with [`Error::Unsupported`] if any input or output of the model isn't a dense
    /// tensor of a supported [`DataType`].
    pub fn load(self, model: impl AsRef<Path>) -> Result<Session, Error> {
        let threads = self
            .intra_op_threads
            .try_into()
            .map_err(|_| Error::InvalidInput {
                reason: format!("{} threads is too many", self.intra_op_threads),
            })?;
        let model = native_path(model.as_ref())?;
        let api = self.runtime.api();

        let mut options = ptr::null_mut();
        // SAFETY: `options` is valid for writing, and is ours to release on success.
        let options = unsafe {
            api.check(ort!(api, CreateSessionOptions(&mut options)))?;
            Handle::new(options, ort!(api, ReleaseSessionOptions))
        };
        // SAFETY: the options are valid until `options` drops.
        unsafe { api.check(ort!(api, SetIntraOpNumThreads(options.0, threads)))? };
        match self.device {
            Device::Cpu => {} // ONNX Runtime's default when no provider is added
        }

        let mut session = ptr::null_mut();
        // SAFETY: the environment, the null-terminated path and the options are valid for
        // the call, and the session is ours to release on success.
        let native = unsafe {
            api.check(ort!(
                api,
                CreateSession(self.runtime.env(), model.as_ptr(), options.0, &mut session)
            ))?;
            Handle::new(session, ort!(api, ReleaseSession))
        };

        let (inputs, outputs) = read_metadata(api, native.0)?;
        Ok(Session {
            native,
            output_names: outputs
                .iter()
                .map(|o| c_string(&o.name))
                .collect::<Result<_, _>>()?,
            inputs,
            outputs,
            runtime: self.runtime,
        })
    }
}

/// A loaded model.
///
/// One session can run on several threads at the same time:
///
/// ```no_run
/// # use tenuis::{Runtime, Session, Tensor};
/// # fn main() -> Result<(), tenuis::Error> {
/// # let runtime = Runtime::load("/opt/onnxruntime/lib/libonnxruntime.so")?;
/// let session = Session::builder(&runtime).load("model.onnx")?;
/// std::thread::scope(|s| {
///     for number in 0..4 {
///         let session = &session;
///         s.spawn(move || {
///             let input = Tensor::from_i64(&[1], vec![number]).expect("1 number");
///             let outputs = session.run(&[("input", &input)]).expect("the model runs");
///             println!("{number}: {:?}", outputs[0]);
///         });
///     }
/// });
/// # Ok(())
/// # }
/// ```
pub struct Session {
    // Fields drop in this order: the native session must be released before the runtime.
    native: Handle<sys::OrtSession>,
    inputs: Vec<ValueInfo>,
    outputs: Vec<ValueInfo>,
    output_names: Vec<CString>,
    runtime: Runtime,
}

// SAFETY: the only native call made through `&Session` is Run, which several threads may call
// at once (ONNX Runtime's high-level design document, and inference_session.h in 1.32.0). The
// session is released once, in `drop`, and isn't tied to the thread that created it.
// tests/parity.rs checks concurrent runs.
unsafe impl Send for Session {}
unsafe impl Sync for Session {}

impl Session {
    /// Starts loading a model. Finish with [`SessionBuilder::load`].
    pub fn builder(runtime: &Runtime) -> SessionBuilder {
        SessionBuilder {
            runtime: runtime.clone(),
            device: Device::default(),
            intra_op_threads: 0,
        }
    }

    /// The model's inputs, in the model's order.
    pub fn inputs(&self) -> &[ValueInfo] {
        &self.inputs
    }

    /// The model's outputs, in the model's order.
    pub fn outputs(&self) -> &[ValueInfo] {
        &self.outputs
    }

    /// Runs the model on named inputs, in any order. Returns every output, in the same order
    /// as [`Session::outputs`].
    ///
    /// ONNX Runtime checks the names, data types and shapes against the model, and a mismatch
    /// fails with [`Error::Ort`]. The inputs and outputs are copied, which takes noticeable time
    /// only when they are large (megabytes).
    pub fn run(&self, inputs: &[(&str, &Tensor)]) -> Result<Vec<Tensor>, Error> {
        let api = self.runtime.api();
        let input_names = inputs
            .iter()
            .map(|(name, _)| c_string(name))
            .collect::<Result<Vec<_>, _>>()?;
        let input_values = inputs
            .iter()
            .map(|(_, tensor)| create_value(api, tensor))
            .collect::<Result<Vec<_>, _>>()?;

        let input_names: Vec<*const c_char> = input_names.iter().map(|n| n.as_ptr()).collect();
        let input_pointers: Vec<*const sys::OrtValue> =
            input_values.iter().map(|v| v.0.cast_const()).collect();
        let output_names: Vec<*const c_char> =
            self.output_names.iter().map(|n| n.as_ptr()).collect();
        let mut output_pointers = vec![ptr::null_mut(); output_names.len()];

        // SAFETY: each array has the length passed with it, and the names and values they
        // point to outlive the call. Null outputs ask ONNX Runtime to allocate them.
        let status = unsafe {
            ort!(
                api,
                Run(
                    self.native.0,
                    ptr::null(),
                    input_names.as_ptr(),
                    input_pointers.as_ptr(),
                    input_pointers.len(),
                    output_names.as_ptr(),
                    output_names.len(),
                    output_pointers.as_mut_ptr(),
                )
            )
        };
        // Owned before the status is checked, so that nothing leaks if Run failed partway.
        // SAFETY: each is null or a value that is ours to release.
        let output_values: Vec<_> = output_pointers
            .into_iter()
            .map(|value| unsafe { Handle::new(value, ort!(api, ReleaseValue)) })
            .collect();
        // SAFETY: the status came from this runtime.
        unsafe { api.check(status)? };

        self.outputs
            .iter()
            .zip(&output_values)
            .map(|(info, value)| read_value(api, value, &info.name))
            .collect()
    }
}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .finish_non_exhaustive()
    }
}

/// An owned native object, released on drop.
struct Handle<T>(*mut T, unsafe extern "C" fn(*mut T));

impl<T> Handle<T> {
    /// # Safety
    /// `pointer` must be null or an object that `release` releases, that nothing else
    /// releases, and that doesn't outlive the runtime's environment.
    unsafe fn new(pointer: *mut T, release: unsafe extern "C" fn(*mut T)) -> Self {
        Handle(pointer, release)
    }
}

impl<T> Drop for Handle<T> {
    fn drop(&mut self) {
        // SAFETY: per `new`. The C API's release functions accept null.
        unsafe { (self.1)(self.0) };
    }
}

/// Copies a tensor into memory that ONNX Runtime allocates.
fn create_value(api: &Api, tensor: &Tensor) -> Result<Handle<sys::OrtValue>, Error> {
    let shape = tensor.shape();
    let element_type = native_type(tensor.data_type());
    // SAFETY: `native_type` gives the type with the same layout as the Rust elements.
    unsafe {
        match tensor.data() {
            Data::F16(data) => copy_in(api, shape, data, element_type),
            Data::F32(data) => copy_in(api, shape, data, element_type),
            Data::I32(data) => copy_in(api, shape, data, element_type),
            Data::I64(data) => copy_in(api, shape, data, element_type),
        }
    }
}

/// # Safety
/// `element_type` must be the ONNX type with the same layout as `T`. `data` must have as many
/// elements as `shape` describes, which `Tensor` guarantees.
unsafe fn copy_in<T: Copy>(
    api: &Api,
    shape: &[usize],
    data: &[T],
    element_type: sys::ONNXTensorElementDataType,
) -> Result<Handle<sys::OrtValue>, Error> {
    // `Tensor` checks that every dimension fits.
    let shape: Vec<i64> = shape.iter().map(|&dim| dim as i64).collect();
    let mut value = ptr::null_mut();
    // SAFETY: the default allocator is valid for the life of the runtime, the shape for the
    // call, and the value is ours to release on success.
    let value = unsafe {
        api.check(ort!(
            api,
            CreateTensorAsOrtValue(
                default_allocator(api)?,
                shape.as_ptr(),
                shape.len(),
                element_type,
                &mut value,
            )
        ))?;
        Handle::new(value, ort!(api, ReleaseValue))
    };
    if !data.is_empty() {
        let mut buffer = ptr::null_mut();
        // SAFETY: the new tensor has room for exactly `data.len()` elements of `T`, and
        // can't overlap `data`.
        unsafe {
            api.check(ort!(api, GetTensorMutableData(value.0, &mut buffer)))?;
            ptr::copy_nonoverlapping(data.as_ptr(), buffer.cast::<T>(), data.len());
        }
    }
    Ok(value)
}

/// Copies an output into a Rust-owned tensor.
fn read_value(api: &Api, value: &Handle<sys::OrtValue>, name: &str) -> Result<Tensor, Error> {
    let unsupported = || Error::Unsupported {
        name: name.to_string(),
    };
    if value.0.is_null() {
        return Err(unsupported());
    }
    let mut info = ptr::null_mut();
    // SAFETY: the value is valid, and the info is ours to release on success.
    let info = unsafe {
        api.check(ort!(api, GetTensorTypeAndShape(value.0, &mut info)))?;
        Handle::new(info, ort!(api, ReleaseTensorTypeAndShapeInfo))
    };
    // SAFETY: the info is valid until `info` drops.
    let (data_type, dims) = unsafe { read_tensor_info(api, info.0)? };
    let shape = dims
        .into_iter()
        .map(|dim| usize::try_from(dim).map_err(|_| unsupported()))
        .collect::<Result<Vec<_>, _>>()?;
    let len = shape
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim))
        .ok_or_else(unsupported)?;

    // SAFETY: the value is a tensor with `len` elements of the type it reports.
    unsafe {
        match data_type.ok_or_else(unsupported)? {
            DataType::F16 => Tensor::from_f16(&shape, copy_out(api, value, len)?),
            DataType::F32 => Tensor::from_f32(&shape, copy_out(api, value, len)?),
            DataType::I32 => Tensor::from_i32(&shape, copy_out(api, value, len)?),
            DataType::I64 => Tensor::from_i64(&shape, copy_out(api, value, len)?),
        }
    }
}

/// # Safety
/// `value` must be a tensor in CPU memory with `len` elements that have the layout of `T`.
unsafe fn copy_out<T: Copy>(
    api: &Api,
    value: &Handle<sys::OrtValue>,
    len: usize,
) -> Result<Vec<T>, Error> {
    if len == 0 {
        return Ok(Vec::new()); // the data pointer may be null
    }
    let mut buffer = ptr::null_mut();
    // SAFETY: per this function's contract. The data is valid until the value is released.
    unsafe {
        api.check(ort!(api, GetTensorMutableData(value.0, &mut buffer)))?;
        Ok(std::slice::from_raw_parts(buffer.cast::<T>(), len).to_vec())
    }
}

/// Reads the model's inputs and outputs.
fn read_metadata(
    api: &Api,
    session: *const sys::OrtSession,
) -> Result<(Vec<ValueInfo>, Vec<ValueInfo>), Error> {
    let (mut input_count, mut output_count) = (0, 0);
    // SAFETY: the session is valid, and the counts are valid for writing.
    unsafe {
        api.check(ort!(api, SessionGetInputCount(session, &mut input_count)))?;
        api.check(ort!(api, SessionGetOutputCount(session, &mut output_count)))?;
    }
    let allocator = default_allocator(api)?;

    let input = |index| {
        let (mut name, mut info) = (ptr::null_mut(), ptr::null_mut());
        // SAFETY: the index is below the count. The name and info are then owned by us, as
        // `read_value_info` requires.
        unsafe {
            api.check(ort!(
                api,
                SessionGetInputName(session, index, allocator, &mut name)
            ))?;
            let name = take_name(api, allocator, name)?;
            api.check(ort!(
                api,
                SessionGetInputTypeInfo(session, index, &mut info)
            ))?;
            read_value_info(api, name, info)
        }
    };
    let output = |index| {
        let (mut name, mut info) = (ptr::null_mut(), ptr::null_mut());
        // SAFETY: as for inputs.
        unsafe {
            api.check(ort!(
                api,
                SessionGetOutputName(session, index, allocator, &mut name)
            ))?;
            let name = take_name(api, allocator, name)?;
            api.check(ort!(
                api,
                SessionGetOutputTypeInfo(session, index, &mut info)
            ))?;
            read_value_info(api, name, info)
        }
    };
    Ok((
        (0..input_count).map(input).collect::<Result<_, _>>()?,
        (0..output_count).map(output).collect::<Result<_, _>>()?,
    ))
}

/// Copies a name that ONNX Runtime allocated, and frees the original.
///
/// # Safety
/// `name` must be a null-terminated string allocated with `allocator` that nothing else frees.
unsafe fn take_name(
    api: &Api,
    allocator: *mut sys::OrtAllocator,
    name: *mut c_char,
) -> Result<String, Error> {
    // SAFETY: per this function's contract.
    unsafe {
        let copy = CStr::from_ptr(name).to_string_lossy().into_owned();
        api.check(ort!(api, AllocatorFree(allocator, name.cast())))?;
        Ok(copy)
    }
}

/// # Safety
/// `info` must be a valid type info that nothing else releases.
unsafe fn read_value_info(
    api: &Api,
    name: String,
    info: *mut sys::OrtTypeInfo,
) -> Result<ValueInfo, Error> {
    let mut tensor_info = ptr::null();
    // SAFETY: per this function's contract. The tensor info is part of `info`, so it's valid
    // until that drops, and isn't released separately.
    let (data_type, dims) = unsafe {
        let info = Handle::new(info, ort!(api, ReleaseTypeInfo));
        api.check(ort!(
            api,
            CastTypeInfoToTensorInfo(info.0, &mut tensor_info)
        ))?;
        if tensor_info.is_null() {
            return Err(Error::Unsupported { name }); // a sequence, map or optional
        }
        read_tensor_info(api, tensor_info)?
    };
    let Some(data_type) = data_type else {
        return Err(Error::Unsupported { name });
    };
    Ok(ValueInfo {
        name,
        data_type,
        // Dynamic dimensions are negative.
        shape: dims.into_iter().map(|dim| dim.try_into().ok()).collect(),
    })
}

/// The data type, or `None` if tenuis doesn't support it, and the dimensions.
///
/// # Safety
/// `info` must be valid.
unsafe fn read_tensor_info(
    api: &Api,
    info: *const sys::OrtTensorTypeAndShapeInfo,
) -> Result<(Option<DataType>, Vec<i64>), Error> {
    let mut element_type = sys::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    let mut rank = 0;
    // SAFETY: the info is valid, and `dims` has room for `rank` dimensions.
    let dims = unsafe {
        api.check(ort!(api, GetTensorElementType(info, &mut element_type)))?;
        api.check(ort!(api, GetDimensionsCount(info, &mut rank)))?;
        let mut dims = vec![0; rank];
        api.check(ort!(api, GetDimensions(info, dims.as_mut_ptr(), rank)))?;
        dims
    };
    let data_type = [DataType::F16, DataType::F32, DataType::I32, DataType::I64]
        .into_iter()
        .find(|&data_type| native_type(data_type) == element_type);
    Ok((data_type, dims))
}

/// The ONNX type whose elements have the same layout as the Rust ones.
fn native_type(data_type: DataType) -> sys::ONNXTensorElementDataType {
    match data_type {
        DataType::F16 => sys::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
        DataType::F32 => sys::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        DataType::I32 => sys::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
        DataType::I64 => sys::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
    }
}

/// ONNX Runtime's CPU allocator. It's shared, and must not be freed.
fn default_allocator(api: &Api) -> Result<*mut sys::OrtAllocator, Error> {
    let mut allocator = ptr::null_mut();
    // SAFETY: `allocator` is valid for writing.
    unsafe { api.check(ort!(api, GetAllocatorWithDefaultOptions(&mut allocator)))? };
    Ok(allocator)
}

fn c_string(name: &str) -> Result<CString, Error> {
    CString::new(name).map_err(|_| Error::InvalidInput {
        reason: format!("name {name:?} contains a null character"),
    })
}

/// A model path as the C API takes it: null-terminated UTF-16 on Windows, bytes elsewhere.
#[cfg(windows)]
fn native_path(path: &Path) -> Result<Vec<u16>, Error> {
    use std::os::windows::ffi::OsStrExt;
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return Err(null_in_path(path));
    }
    wide.push(0);
    Ok(wide)
}

#[cfg(unix)]
fn native_path(path: &Path) -> Result<CString, Error> {
    use std::os::unix::ffi::OsStrExt;
    CString::new(path.as_os_str().as_bytes()).map_err(|_| null_in_path(path))
}

fn null_in_path(path: &Path) -> Error {
    Error::InvalidInput {
        reason: format!("model path {path:?} contains a null character"),
    }
}
