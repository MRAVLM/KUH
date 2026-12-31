//! Quantized tensors: F32, Q8_0 and Q4_0.
//!
//! Quantized formats use blocks of 32 values:
//!   Q8_0: [f32 scale][32 x i8]            = 36 bytes per block (8.5 bits/weight)
//!   Q4_0: [f32 scale][16 x u8 packed i4]  = 20 bytes per block (4.5 bits/weight)
//! Scales are symmetric (max_abs / 127 or max_abs / 7).

pub const BLOCK: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DType {
    F32,
    Q8_0,
    Q4_0,
}

impl DType {
    pub fn parse(s: &str) -> Option<DType> {
        match s {
            "f32" => Some(DType::F32),
            "q8_0" => Some(DType::Q8_0),
            "q4_0" => Some(DType::Q4_0),
            _ => None,
        }
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::Q8_0 => "q8_0",
            DType::Q4_0 => "q4_0",
        }
    }
    pub fn block_bytes(&self) -> usize {
        match self {
            DType::F32 => 4,
            DType::Q8_0 => 4 + BLOCK,
            DType::Q4_0 => 4 + BLOCK / 2,
        }
    }
    pub fn block_elems(&self) -> usize {
        match self {
            DType::F32 => 1,
            _ => BLOCK,
        }
    }
}

#[derive(Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub data: Vec<u8>,
}

fn f32_at(data: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

impl Tensor {
    pub fn from_f32(shape: Vec<usize>, vals: &[f32]) -> Tensor {
        let n: usize = shape.iter().product();
        assert_eq!(n, vals.len(), "shape does not match data");
        let mut data = Vec::with_capacity(n * 4);
        for v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Tensor { shape, dtype: DType::F32, data }
    }

    pub fn rows(&self) -> usize {
        if self.shape.is_empty() {
            1
        } else {
            self.shape[0]
        }
    }

    pub fn cols(&self) -> usize {
        self.shape.iter().skip(1).product::<usize>().max(1)
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn nbytes_for(shape: &[usize], dtype: DType) -> usize {
        let n: usize = shape.iter().product();
        let be = dtype.block_elems();
        assert!(n % be == 0, "tensor size {n} is not a multiple of block size {be}");
        n / be * dtype.block_bytes()
    }

    /// Requantize this tensor to `target`.
    pub fn quantize(&self, target: DType) -> Tensor {
        if target == self.dtype {
            return self.clone();
        }
        let vals = self.to_f32();
        if target == DType::F32 {
            return Tensor::from_f32(self.shape.clone(), &vals);
        }
        let n = vals.len();
        let mut out = Vec::with_capacity(Tensor::nbytes_for(&self.shape, target));
        let mut i = 0;
        while i < n {
            let block = &vals[i..i + BLOCK];
            let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            match target {
                DType::Q8_0 => {
                    let scale = amax / 127.0;
                    out.extend_from_slice(&scale.to_le_bytes());
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    for v in block {
                        let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                        out.push(q as u8);
                    }
                }
                DType::Q4_0 => {
                    let scale = amax / 7.0;
                    out.extend_from_slice(&scale.to_le_bytes());
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    let mut qs = [0i8; BLOCK];
                    for (k, v) in block.iter().enumerate() {
                        qs[k] = (v * inv).round().clamp(-8.0, 7.0) as i8;
                    }
                    for k in 0..BLOCK / 2 {
                        let lo = (qs[2 * k] as u8) & 0x0F;
                        let hi = (qs[2 * k + 1] as u8) & 0x0F;
                        out.push(lo | (hi << 4));
                    }
                }
                DType::F32 => unreachable!(),
            }
            i += BLOCK;
        }
        Tensor { shape: self.shape.clone(), dtype: target, data: out }
    }

    /// Dequantize the whole tensor to f32.
    pub fn to_f32(&self) -> Vec<f32> {
        let n = self.numel();
        let mut out = vec![0.0f32; n];
        match self.dtype {
            DType::F32 => {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = f32_at(&self.data, i * 4);
                }
            }
            DType::Q8_0 => {
                let mut i = 0;
                let mut b = 0;
                while i < n {
                    let s = f32_at(&self.data, b);
                    let q = &self.data[b + 4..b + 4 + BLOCK];
                    for k in 0..BLOCK {
                        out[i + k] = s * (q[k] as i8) as f32;
                    }
                    i += BLOCK;
                    b += 36;
                }
            }
            DType::Q4_0 => {
                let mut i = 0;
                let mut b = 0;
                while i < n {
                    let s = f32_at(&self.data, b);
                    let q = &self.data[b + 4..b + 4 + BLOCK / 2];
                    for k in 0..BLOCK / 2 {
                        let byte = q[k];
                        let lo = ((byte & 0x0F) as i8) << 4 >> 4;
                        let hi = ((byte >> 4) as i8) << 4 >> 4;
                        out[i + 2 * k] = s * lo as f32;
                        out[i + 2 * k + 1] = s * hi as f32;
                    }
                    i += BLOCK;
                    b += 20;
                }
            }
        }
        out
    }

    /// Return one f32 row (for embedding lookup).
    pub fn row_f32(&self, row: usize) -> Vec<f32> {
        let cols = self.cols();
        match self.dtype {
            DType::F32 => {
                let mut out = Vec::with_capacity(cols);
                let base = row * cols * 4;
                for i in 0..cols {
                    out.push(f32_at(&self.data, base + i * 4));
                }
                out
            }
            _ => {
                let per_row = Tensor::nbytes_for(&[cols], self.dtype);
                let bytes = &self.data[row * per_row..(row + 1) * per_row];
                let tmp = Tensor { shape: vec![cols], dtype: self.dtype, data: bytes.to_vec() };
                tmp.to_f32()
            }
        }
    }

    /// y = W x, where W is (rows, cols) and x has length cols.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        let rows = self.rows();
        let cols = self.cols();
        assert_eq!(x.len(), cols, "matvec: input size mismatch");
        assert_eq!(y.len(), rows, "matvec: output size mismatch");
        match self.dtype {
            DType::F32 => {
                for r in 0..rows {
                    let base = r * cols * 4;
                    let mut sum = 0.0f32;
                    for c in 0..cols {
                        sum += f32_at(&self.data, base + c * 4) * x[c];
                    }
                    y[r] = sum;
                }
            }
            DType::Q8_0 => {
                let per_row = cols / BLOCK * 36;
                for r in 0..rows {
                    let row = &self.data[r * per_row..(r + 1) * per_row];
                    let mut sum = 0.0f32;
                    for b in 0..cols / BLOCK {
                        let scale = f32_at(row, b * 36);
                        let q = &row[b * 36 + 4..b * 36 + 4 + BLOCK];
                        let xb = &x[b * BLOCK..(b + 1) * BLOCK];
                        let mut dot = 0.0f32;
                        for k in 0..BLOCK {
                            dot += xb[k] * (q[k] as i8) as f32;
                        }
                        sum += scale * dot;
                    }
                    y[r] = sum;
                }
            }
            DType::Q4_0 => {
                let per_row = cols / BLOCK * 20;
                for r in 0..rows {
                    let row = &self.data[r * per_row..(r + 1) * per_row];
                    let mut sum = 0.0f32;
                    for b in 0..cols / BLOCK {
                        let scale = f32_at(row, b * 20);
                        let q = &row[b * 20 + 4..b * 20 + 4 + BLOCK / 2];
                        let xb = &x[b * BLOCK..(b + 1) * BLOCK];
                        let mut dot = 0.0f32;
                        for k in 0..BLOCK / 2 {
                            let byte = q[k];
                            let lo = ((byte & 0x0F) as i8) << 4 >> 4;
                            let hi = ((byte >> 4) as i8) << 4 >> 4;
                            dot += xb[2 * k] * lo as f32 + xb[2 * k + 1] * hi as f32;
                        }
                        sum += scale * dot;
                    }
                    y[r] = sum;
                }
            }
        }
    }
}

pub fn quantize_vec_for_cache(v: &[f32]) -> (Vec<i8>, f32) {
    let amax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let scale = amax / 127.0;
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    let q = v.iter().map(|x| (x * inv).round().clamp(-127.0, 127.0) as i8).collect();
    (q, scale)
}
