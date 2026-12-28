//! Модуль 6. Рекуррентные ячейки.

use crate::rng::Rng;
use crate::tensor::Tensor;

pub struct RnnCell { /* TODO(модуль 6) */ }
impl RnnCell {
    pub fn new(input: usize, hidden: usize, rng: &mut Rng) -> Self { todo!("модуль 6: RnnCell::new") }
    /// h' = tanh(x·Wx + bx + h·Wh)
    pub fn step(&self, x: &Tensor, h: &Tensor) -> Tensor { todo!("модуль 6: RnnCell::step") }
    pub fn parameters(&self) -> Vec<Tensor> { todo!("модуль 6: RnnCell::parameters") }
}

#[derive(Clone)]
pub struct LstmState {
    pub h: Tensor,
    pub c: Tensor,
}
impl LstmState {
    pub fn zeros(batch: usize, hidden: usize) -> Self { todo!("модуль 6: LstmState::zeros") }
}

/// Вентили i, f, g, o. Смещение вентиля забывания f инициализируется единицей.
pub struct LstmCell { /* TODO(модуль 6) */ }
impl LstmCell {
    pub fn new(input: usize, hidden: usize, rng: &mut Rng) -> Self { todo!("модуль 6: LstmCell::new") }
    pub fn step(&self, x: &Tensor, s: &LstmState) -> LstmState { todo!("модуль 6: LstmCell::step") }
    pub fn parameters(&self) -> Vec<Tensor> { todo!("модуль 6: LstmCell::parameters") }
}
