//! Модуль 2. Слои с ручным backprop.

use crate::matrix::Matrix;
use crate::rng::Rng;

/// Контракт слоя — дан готовым.
pub trait Layer {
    fn forward(&mut self, x: &Matrix) -> Matrix;
    /// Принимает dL/d(выход), сохраняет градиенты параметров, возвращает dL/d(вход).
    fn backward(&mut self, grad_out: &Matrix) -> Matrix;
    /// Шаг градиентного спуска. У слоёв без параметров ничего не делает.
    fn step(&mut self, _lr: f32) {}
}

pub struct Dense {
    pub w: Matrix,  // n_in × n_out
    pub b: Matrix,  // 1 × n_out
    pub dw: Matrix,
    pub db: Matrix,
    // TODO(модуль 2): что ещё нужно запомнить в forward для backward?
}
impl Dense {
    /// w ~ N(0, 1/n_in), b = 0.
    pub fn new(n_in: usize, n_out: usize, rng: &mut Rng) -> Self { todo!("модуль 2: Dense::new") }
}
impl Layer for Dense {
    fn forward(&mut self, x: &Matrix) -> Matrix { todo!("модуль 2: Dense::forward") }
    fn backward(&mut self, grad_out: &Matrix) -> Matrix { todo!("модуль 2: Dense::backward") }
    fn step(&mut self, lr: f32) { todo!("модуль 2: Dense::step") }
}

pub struct Sigmoid { /* TODO(модуль 2) */ }
impl Sigmoid { pub fn new() -> Self { todo!("модуль 2: Sigmoid::new") } }
impl Layer for Sigmoid {
    fn forward(&mut self, x: &Matrix) -> Matrix { todo!("модуль 2: Sigmoid::forward") }
    fn backward(&mut self, grad_out: &Matrix) -> Matrix { todo!("модуль 2: Sigmoid::backward") }
}

pub struct Tanh { /* TODO(модуль 2) */ }
impl Tanh { pub fn new() -> Self { todo!("модуль 2: Tanh::new") } }
impl Layer for Tanh {
    fn forward(&mut self, x: &Matrix) -> Matrix { todo!("модуль 2: Tanh::forward") }
    fn backward(&mut self, grad_out: &Matrix) -> Matrix { todo!("модуль 2: Tanh::backward") }
}

pub struct Relu { /* TODO(модуль 2) */ }
impl Relu { pub fn new() -> Self { todo!("модуль 2: Relu::new") } }
impl Layer for Relu {
    fn forward(&mut self, x: &Matrix) -> Matrix { todo!("модуль 2: Relu::forward") }
    fn backward(&mut self, grad_out: &Matrix) -> Matrix { todo!("модуль 2: Relu::backward") }
}

pub struct Sequential { /* TODO(модуль 2) */ }
impl Sequential {
    pub fn new(layers: Vec<Box<dyn Layer>>) -> Self { todo!("модуль 2: Sequential::new") }
    pub fn forward(&mut self, x: &Matrix) -> Matrix { todo!("модуль 2: Sequential::forward") }
    pub fn backward(&mut self, grad_out: &Matrix) -> Matrix { todo!("модуль 2: Sequential::backward") }
    pub fn step(&mut self, lr: f32) { todo!("модуль 2: Sequential::step") }
}

/// Среднеквадратичная ошибка: (потеря, dL/d(pred)).
pub fn mse(pred: &Matrix, target: &Matrix) -> (f32, Matrix) { todo!("модуль 2: mse") }
