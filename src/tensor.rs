use crate::Error;

/// The type of a tensor's elements. More may be added.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DataType {
    /// 16-bit float, [`struct@F16`].
    F16,
    /// 32-bit float, `f32`.
    F32,
    /// 32-bit integer, `i32`.
    I32,
    /// 64-bit integer, `i64`.
    I64,
}

/// A 16-bit float (IEEE 754 binary16), kept as its raw bits.
///
/// tenuis doesn't convert or calculate with it; a crate such as `half` can. `==` compares the
/// bits, so a NaN equals itself and 0.0 doesn't equal -0.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct F16(u16);

impl F16 {
    /// The number with these bits. For example, `0x3C00` is 1.0.
    pub const fn from_bits(bits: u16) -> F16 {
        F16(bits)
    }

    /// The number's bits.
    pub const fn to_bits(self) -> u16 {
        self.0
    }
}

/// A dense tensor that owns its data, stored in row-major order: the last dimension varies
/// fastest.
///
/// ```
/// use tenuis::Tensor;
///
/// // 2 rows of 3
/// let tensor = Tensor::from_f32(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
/// assert_eq!(tensor.shape(), [2, 3]);
///
/// let values = tensor.as_f32().expect("made from f32");
/// let second_row = &values[3..];
/// assert_eq!(second_row, [4.0, 5.0, 6.0]);
/// # Ok::<(), tenuis::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Data,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Data {
    F16(Vec<F16>),
    F32(Vec<f32>),
    I32(Vec<i32>),
    I64(Vec<i64>),
}

impl Tensor {
    /// Makes an [`struct@F16`] tensor. Fails if `data` doesn't hold exactly as many elements as
    /// `shape` describes.
    pub fn from_f16(shape: &[usize], data: Vec<F16>) -> Result<Tensor, Error> {
        Tensor::new(shape, data.len(), Data::F16(data))
    }

    /// Makes an `f32` tensor. Fails if `data` doesn't hold exactly as many elements as
    /// `shape` describes.
    pub fn from_f32(shape: &[usize], data: Vec<f32>) -> Result<Tensor, Error> {
        Tensor::new(shape, data.len(), Data::F32(data))
    }

    /// Makes an `i32` tensor. Fails if `data` doesn't hold exactly as many elements as
    /// `shape` describes.
    pub fn from_i32(shape: &[usize], data: Vec<i32>) -> Result<Tensor, Error> {
        Tensor::new(shape, data.len(), Data::I32(data))
    }

    /// Makes an `i64` tensor. Fails if `data` doesn't hold exactly as many elements as
    /// `shape` describes.
    pub fn from_i64(shape: &[usize], data: Vec<i64>) -> Result<Tensor, Error> {
        Tensor::new(shape, data.len(), Data::I64(data))
    }

    fn new(shape: &[usize], len: usize, data: Data) -> Result<Tensor, Error> {
        check_shape(shape, len)?;
        Ok(Tensor {
            shape: shape.to_vec(),
            data,
        })
    }

    /// The size of each dimension. Empty for a scalar.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The type of the elements.
    pub fn data_type(&self) -> DataType {
        match self.data {
            Data::F16(_) => DataType::F16,
            Data::F32(_) => DataType::F32,
            Data::I32(_) => DataType::I32,
            Data::I64(_) => DataType::I64,
        }
    }

    /// The elements, or `None` if this isn't an [`F16`] tensor.
    pub fn as_f16(&self) -> Option<&[F16]> {
        match &self.data {
            Data::F16(data) => Some(data),
            _ => None,
        }
    }

    /// The elements, or `None` if this isn't an `f32` tensor.
    pub fn as_f32(&self) -> Option<&[f32]> {
        match &self.data {
            Data::F32(data) => Some(data),
            _ => None,
        }
    }

    /// The elements, or `None` if this isn't an `i32` tensor.
    pub fn as_i32(&self) -> Option<&[i32]> {
        match &self.data {
            Data::I32(data) => Some(data),
            _ => None,
        }
    }

    /// The elements, or `None` if this isn't an `i64` tensor.
    pub fn as_i64(&self) -> Option<&[i64]> {
        match &self.data {
            Data::I64(data) => Some(data),
            _ => None,
        }
    }

    pub(crate) fn data(&self) -> &Data {
        &self.data
    }
}

/// Checks `shape` against the number of elements, and that every dimension fits the
/// C API's `int64_t`.
fn check_shape(shape: &[usize], len: usize) -> Result<(), Error> {
    let elements = shape
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim))
        .filter(|_| shape.iter().all(|&dim| i64::try_from(dim).is_ok()))
        .ok_or_else(|| Error::InvalidInput {
            reason: format!("shape {shape:?} is too large"),
        })?;
    if elements != len {
        return Err(Error::InvalidInput {
            reason: format!("shape {shape:?} needs {elements} elements, got {len}"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_shape_and_data() {
        let t = Tensor::from_i64(&[1, 3], vec![1, 2, 3]).unwrap();
        assert_eq!((t.shape(), t.data_type()), (&[1, 3][..], DataType::I64));
        assert_eq!(t.as_i64(), Some(&[1, 2, 3][..]));
        assert_eq!(t.as_f32(), None);
    }

    #[test]
    fn each_type_is_readable_only_as_itself() {
        let one = F16::from_bits(0x3C00);
        assert_eq!(one.to_bits(), 0x3C00);
        let tensors = [
            Tensor::from_f16(&[1], vec![one]).unwrap(),
            Tensor::from_f32(&[1], vec![1.0]).unwrap(),
            Tensor::from_i32(&[1], vec![1]).unwrap(),
            Tensor::from_i64(&[1], vec![1]).unwrap(),
        ];
        let types = [DataType::F16, DataType::F32, DataType::I32, DataType::I64];
        for (i, (t, data_type)) in tensors.iter().zip(types).enumerate() {
            assert_eq!(t.data_type(), data_type);
            let readable = [
                t.as_f16().is_some(),
                t.as_f32().is_some(),
                t.as_i32().is_some(),
                t.as_i64().is_some(),
            ];
            assert_eq!(readable, [0, 1, 2, 3].map(|j| i == j), "{t:?}");
        }
        assert!(Tensor::from_f16(&[2], vec![one]).is_err());
        assert!(Tensor::from_i32(&[2], vec![1]).is_err());
    }

    #[test]
    fn rejects_wrong_length() {
        let e = Tensor::from_f32(&[2, 2], vec![0.0; 3]).unwrap_err();
        assert!(matches!(e, Error::InvalidInput { .. }));
        assert!(e.to_string().contains('4') && e.to_string().contains('3'));
    }

    #[test]
    fn rejects_overflowing_shape() {
        // The second shape wraps to 0 elements under unchecked multiplication.
        for shape in [[usize::MAX, 2], [1 << 32, 1 << 32]] {
            let result = Tensor::from_f32(&shape, vec![]);
            assert!(matches!(result, Err(Error::InvalidInput { .. })));
        }
    }

    #[test]
    fn rejects_a_dimension_the_c_api_cannot_hold() {
        // ONNX Runtime takes int64_t dimensions. The zero makes the element count valid.
        let result = Tensor::from_f32(&[0, usize::MAX], vec![]);
        assert!(matches!(result, Err(Error::InvalidInput { .. })));
    }

    #[test]
    fn allows_zero_dimension_and_scalar() {
        assert!(Tensor::from_f32(&[0, 384], vec![]).is_ok());
        assert!(Tensor::from_f32(&[], vec![1.0]).is_ok());
    }
}
