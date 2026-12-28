//! Модуль 4 (+8). Модули поверх Tensor.

use crate::matrix::Matrix;
use crate::rng::Rng;
use crate::tensor::Tensor;

/// Контракт модуля — дан готовым.
pub trait Module {
    fn forward(&self, x: &Tensor) -> Tensor;
    fn parameters(&self) -> Vec<Tensor>;
}

pub struct Linear {
    pub weight: Tensor, // n_in × n_out, ~ N(0, 1/n_in)
    pub bias: Tensor,   // 1 × n_out, нули
}
impl Linear {
    pub fn new(n_in: usize, n_out: usize, rng: &mut Rng) -> Self { todo!("модуль 4: Linear::new") }
}
impl Module for Linear {
    fn forward(&self, x: &Tensor) -> Tensor { todo!("модуль 4: Linear::forward") }
    /// Порядок: [weight, bias].
    fn parameters(&self) -> Vec<Tensor> { todo!("модуль 4: Linear::parameters") }
}

pub struct Relu;
pub struct Tanh;
pub struct Sigmoid;
impl Module for Relu { fn forward(&self, x: &Tensor) -> Tensor { todo!("модуль 4: nn::Relu") } fn parameters(&self) -> Vec<Tensor> { todo!("модуль 4") } }
impl Module for Tanh { fn forward(&self, x: &Tensor) -> Tensor { todo!("модуль 4: nn::Tanh") } fn parameters(&self) -> Vec<Tensor> { todo!("модуль 4") } }
impl Module for Sigmoid { fn forward(&self, x: &Tensor) -> Tensor { todo!("модуль 4: nn::Sigmoid") } fn parameters(&self) -> Vec<Tensor> { todo!("модуль 4") } }

pub struct Sequential { /* TODO(модуль 4) */ }
impl Sequential { pub fn new(layers: Vec<Box<dyn Module>>) -> Self { todo!("модуль 4: nn::Sequential::new") } }
impl Module for Sequential {
    fn forward(&self, x: &Tensor) -> Tensor { todo!("модуль 4: nn::Sequential::forward") }
    fn parameters(&self) -> Vec<Tensor> { todo!("модуль 4: nn::Sequential::parameters") }
}

// ---------------- модуль 8 ----------------

pub struct RmsNorm {
    pub weight: Tensor, // 1 × dim, единицы
}
impl RmsNorm { pub fn new(dim: usize) -> Self { todo!("модуль 8: RmsNorm::new") } }
impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Tensor { todo!("модуль 8: RmsNorm::forward") }
    fn parameters(&self) -> Vec<Tensor> { todo!("модуль 8: RmsNorm::parameters") }
}

/// Причинная 1D-свёртка с расширением (WaveNet). Вход и выход — T × каналы.
pub struct CausalConv { /* TODO(модуль 8) */ }
impl CausalConv {
    pub fn new(c_in: usize, c_out: usize, kernel: usize, dilation: usize, rng: &mut Rng) -> Self { todo!("модуль 8: CausalConv::new") }
}
impl Module for CausalConv {
    fn forward(&self, x: &Tensor) -> Tensor { todo!("модуль 8: CausalConv::forward") }
    fn parameters(&self) -> Vec<Tensor> { todo!("модуль 8: CausalConv::parameters") }
}

/// Многоголовое причинное самовнимание. Вход и выход — T × d_model.
pub struct CausalSelfAttention { /* TODO(модуль 8) */ }
impl CausalSelfAttention {
    pub fn new(d_model: usize, n_heads: usize, rng: &mut Rng) -> Self { todo!("модуль 8: CausalSelfAttention::new") }
}
impl Module for CausalSelfAttention {
    fn forward(&self, x: &Tensor) -> Tensor { todo!("модуль 8: CausalSelfAttention::forward") }
    fn parameters(&self) -> Vec<Tensor> { todo!("модуль 8: CausalSelfAttention::parameters") }
}
