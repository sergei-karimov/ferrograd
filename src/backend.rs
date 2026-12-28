//! Модуль 7. Интерфейс вычислительного бэкенда.

use crate::matrix::Matrix;

/// Дано готовым.
#[derive(Clone, Copy, Debug)]
pub enum Unary { Neg, Exp, Log, Tanh, Sigmoid, Relu, Sqrt }

/// Контракт бэкенда — дан готовым.
/// В add/sub/mul/div правый операнд b: та же форма, 1×cols, rows×1 или 1×1.
pub trait Backend {
    type Storage: Clone;
    fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self::Storage;
    fn to_vec(x: &Self::Storage) -> Vec<f32>;
    fn shape(x: &Self::Storage) -> (usize, usize);
    fn matmul(a: &Self::Storage, b: &Self::Storage) -> Self::Storage;
    fn transpose(a: &Self::Storage) -> Self::Storage;
    fn add(a: &Self::Storage, b: &Self::Storage) -> Self::Storage;
    fn sub(a: &Self::Storage, b: &Self::Storage) -> Self::Storage;
    fn mul(a: &Self::Storage, b: &Self::Storage) -> Self::Storage;
    fn div(a: &Self::Storage, b: &Self::Storage) -> Self::Storage;
    fn scale(a: &Self::Storage, k: f32) -> Self::Storage;
    fn unary(op: Unary, a: &Self::Storage) -> Self::Storage;
    /// → 1×cols
    fn sum_rows(a: &Self::Storage) -> Self::Storage;
    /// → rows×1
    fn sum_cols(a: &Self::Storage) -> Self::Storage;
}

/// Бэкенд на твоей Matrix.
pub struct CpuBackend;

impl Backend for CpuBackend {
    type Storage = Matrix;
    fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Matrix { todo!("модуль 7: CpuBackend::from_vec") }
    fn to_vec(x: &Matrix) -> Vec<f32> { todo!("модуль 7: CpuBackend::to_vec") }
    fn shape(x: &Matrix) -> (usize, usize) { todo!("модуль 7: CpuBackend::shape") }
    fn matmul(a: &Matrix, b: &Matrix) -> Matrix { todo!("модуль 7: CpuBackend::matmul") }
    fn transpose(a: &Matrix) -> Matrix { todo!("модуль 7: CpuBackend::transpose") }
    fn add(a: &Matrix, b: &Matrix) -> Matrix { todo!("модуль 7: CpuBackend::add") }
    fn sub(a: &Matrix, b: &Matrix) -> Matrix { todo!("модуль 7: CpuBackend::sub") }
    fn mul(a: &Matrix, b: &Matrix) -> Matrix { todo!("модуль 7: CpuBackend::mul") }
    fn div(a: &Matrix, b: &Matrix) -> Matrix { todo!("модуль 7: CpuBackend::div") }
    fn scale(a: &Matrix, k: f32) -> Matrix { todo!("модуль 7: CpuBackend::scale") }
    fn unary(op: Unary, a: &Matrix) -> Matrix { todo!("модуль 7: CpuBackend::unary") }
    fn sum_rows(a: &Matrix) -> Matrix { todo!("модуль 7: CpuBackend::sum_rows") }
    fn sum_cols(a: &Matrix) -> Matrix { todo!("модуль 7: CpuBackend::sum_cols") }
}

// Модуль 7, вторая часть: GPU-бэкенд на candle-core.
// Объяви здесь `#[cfg(feature = "gpu")] pub struct GpuBackend;` и его `impl Backend`,
// затем раскомментируй строку в конце tests/module7.rs и запусти
//     cargo test --features gpu --test module7
