//! Модуль 4 (+6). Оптимизаторы.

use crate::matrix::Matrix;
use crate::tensor::Tensor;

/// Контракт оптимизатора — дан готовым.
pub trait Optimizer {
    fn step(&mut self);
    fn zero_grad(&mut self);
}

pub struct Sgd { /* TODO(модуль 4) */ }
impl Sgd {
    /// momentum = 0.0 — обычный SGD.
    pub fn new(params: Vec<Tensor>, lr: f32, momentum: f32) -> Self { todo!("модуль 4: Sgd::new") }
}
impl Optimizer for Sgd {
    fn step(&mut self) { todo!("модуль 4: Sgd::step") }
    fn zero_grad(&mut self) { todo!("модуль 4: Sgd::zero_grad") }
}

/// β1 = 0.9, β2 = 0.999, ε = 1e-8, с поправкой смещения.
pub struct Adam { /* TODO(модуль 4) */ }
impl Adam {
    pub fn new(params: Vec<Tensor>, lr: f32) -> Self { todo!("модуль 4: Adam::new") }
}
impl Optimizer for Adam {
    fn step(&mut self) { todo!("модуль 4: Adam::step") }
    fn zero_grad(&mut self) { todo!("модуль 4: Adam::zero_grad") }
}

/// Модуль 6. Если общая L2-норма градиентов > max_norm — масштабирует их.
/// Возвращает норму ДО обрезки.
pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> f32 { todo!("модуль 6: clip_grad_norm") }
