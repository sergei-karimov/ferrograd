//! Модуль 3 (+5, 6, 8). Autograd на матрицах.
//! Бинарные операции add/sub/mul/div поддерживают бродкаст правого операнда:
//! та же форма, 1×cols, rows×1 или 1×1. В backward градиент сворачивается обратно к форме операнда.

use crate::matrix::Matrix;

#[derive(Clone)]
pub struct Tensor {
    // TODO(модуль 3): общий узел графа
}

impl Tensor {
    // ---------- создание и доступ (модуль 3) ----------
    /// Обучаемый параметр (requires_grad = true).
    pub fn param(value: Matrix) -> Self { todo!("модуль 3: Tensor::param") }
    /// Константа (градиент не нужен).
    pub fn constant(value: Matrix) -> Self { todo!("модуль 3: Tensor::constant") }
    /// Константа 1×1.
    pub fn scalar(v: f32) -> Self { todo!("модуль 3: Tensor::scalar") }
    pub fn value(&self) -> Matrix { todo!("модуль 3: Tensor::value") }
    pub fn set_value(&self, m: Matrix) { todo!("модуль 3: Tensor::set_value") }
    /// None, пока backward не дошёл до этого тензора.
    pub fn grad(&self) -> Option<Matrix> { todo!("модуль 3: Tensor::grad") }
    pub fn requires_grad(&self) -> bool { todo!("модуль 3: Tensor::requires_grad") }
    pub fn shape(&self) -> (usize, usize) { todo!("модуль 3: Tensor::shape") }
    pub fn zero_grad(&self) { todo!("модуль 3: Tensor::zero_grad") }
    /// Тот же value, но без связи с графом.
    pub fn detach(&self) -> Tensor { todo!("модуль 3: Tensor::detach") }
    /// Значение тензора 1×1.
    pub fn item(&self) -> f32 { todo!("модуль 3: Tensor::item") }
    /// Только от тензора 1×1 (иначе паника). Градиенты листьев НАКАПЛИВАЮТСЯ.
    pub fn backward(&self) { todo!("модуль 3: Tensor::backward") }

    // ---------- операции (модуль 3) ----------
    pub fn matmul(&self, o: &Tensor) -> Tensor { todo!("модуль 3: Tensor::matmul") }
    pub fn add(&self, o: &Tensor) -> Tensor { todo!("модуль 3: Tensor::add") }
    pub fn sub(&self, o: &Tensor) -> Tensor { todo!("модуль 3: Tensor::sub") }
    pub fn mul(&self, o: &Tensor) -> Tensor { todo!("модуль 3: Tensor::mul") }
    pub fn div(&self, o: &Tensor) -> Tensor { todo!("модуль 3: Tensor::div") }
    pub fn relu(&self) -> Tensor { todo!("модуль 3: Tensor::relu") }
    pub fn sigmoid(&self) -> Tensor { todo!("модуль 3: Tensor::sigmoid") }
    pub fn tanh(&self) -> Tensor { todo!("модуль 3: Tensor::tanh") }
    pub fn exp(&self) -> Tensor { todo!("модуль 3: Tensor::exp") }
    pub fn log(&self) -> Tensor { todo!("модуль 3: Tensor::log") }
    pub fn sqrt(&self) -> Tensor { todo!("модуль 3: Tensor::sqrt") }
    pub fn neg(&self) -> Tensor { todo!("модуль 3: Tensor::neg") }
    pub fn scale(&self, k: f32) -> Tensor { todo!("модуль 3: Tensor::scale") }
    pub fn transpose(&self) -> Tensor { todo!("модуль 3: Tensor::transpose") }
    /// Сумма всех элементов → 1×1.
    pub fn sum(&self) -> Tensor { todo!("модуль 3: Tensor::sum") }
    pub fn mean(&self) -> Tensor { todo!("модуль 3: Tensor::mean") }
    /// → 1×cols
    pub fn sum_rows(&self) -> Tensor { todo!("модуль 3: Tensor::sum_rows") }
    /// → rows×1
    pub fn sum_cols(&self) -> Tensor { todo!("модуль 3: Tensor::sum_cols") }

    // ---------- модуль 5 ----------
    /// self — таблица V×D; результат — строки с номерами ids (len×D).
    pub fn embedding(&self, ids: &[usize]) -> Tensor { todo!("модуль 5: Tensor::embedding") }
    /// Склейка по столбцам; число строк у всех частей одинаково.
    pub fn concat_cols(parts: &[Tensor]) -> Tensor { todo!("модуль 5: Tensor::concat_cols") }

    // ---------- модуль 6 ----------
    /// Столбцы [start, start + len). Паника, если выходит за границы.
    pub fn narrow_cols(&self, start: usize, len: usize) -> Tensor { todo!("модуль 6: Tensor::narrow_cols") }

    // ---------- модуль 8 ----------
    /// Сдвиг строк вниз на k: строка i ← строка i−k, первые k строк — нули.
    pub fn shift_down(&self, k: usize) -> Tensor { todo!("модуль 8: Tensor::shift_down") }
    /// Численно устойчивый softmax по каждой строке.
    pub fn softmax_rows(&self) -> Tensor { todo!("модуль 8: Tensor::softmax_rows") }
}
