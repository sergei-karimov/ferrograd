//! Модуль 1. Перцептрон Розенблатта.

pub struct Perceptron {
    // TODO(модуль 1): поля
}

impl Perceptron {
    /// Нулевые веса и смещение.
    pub fn new(n_inputs: usize) -> Self { todo!("модуль 1: Perceptron::new") }
    pub fn with_weights(w: Vec<f32>, b: f32) -> Self { todo!("модуль 1: Perceptron::with_weights") }
    pub fn weights(&self) -> &[f32] { todo!("модуль 1: Perceptron::weights") }
    pub fn bias(&self) -> f32 { todo!("модуль 1: Perceptron::bias") }
    /// 1, если w·x + b > 0, иначе 0.
    pub fn predict(&self, x: &[f32]) -> u8 { todo!("модуль 1: Perceptron::predict") }
    /// Одна эпоха правила Розенблатта; возвращает число ошибок за эпоху.
    pub fn train_epoch(&mut self, data: &[(Vec<f32>, u8)], lr: f32) -> usize { todo!("модуль 1: Perceptron::train_epoch") }
}
