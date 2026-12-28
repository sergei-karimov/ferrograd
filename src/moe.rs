//! Модуль 8. Mixture of Experts.

use crate::matrix::Matrix;
use crate::rng::Rng;
use crate::tensor::Tensor;

/// Роутер + n_experts двухслойных экспертов (d → hidden → d), на каждый токен работают top_k.
pub struct MoE { /* TODO(модуль 8) */ }

impl MoE {
    pub fn new(d: usize, n_experts: usize, top_k: usize, hidden: usize, rng: &mut Rng) -> Self { todo!("модуль 8: MoE::new") }
    /// Веса экспертов T × n_experts: в строке ровно top_k ненулевых, их сумма = 1.
    pub fn gates(&self, x: &Tensor) -> Matrix { todo!("модуль 8: MoE::gates") }
    /// (выход T × d, вспомогательная потеря балансировки 1×1).
    pub fn forward(&self, x: &Tensor) -> (Tensor, Tensor) { todo!("модуль 8: MoE::forward") }
    /// Роутер первым, затем эксперты по порядку.
    pub fn parameters(&self) -> Vec<Tensor> { todo!("модуль 8: MoE::parameters") }
}
