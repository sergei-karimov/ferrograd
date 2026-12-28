//! Модуль 4. Данные.

use crate::matrix::Matrix;
use crate::rng::Rng;
use std::error::Error;

pub mod mnist {
    use super::*;
    /// Файл IDX с изображениями → N × 784, пиксели в [0, 1]. Ошибка при неверном magic или коротком файле.
    pub fn load_images(path: &str) -> Result<Matrix, Box<dyn Error>> { todo!("модуль 4: mnist::load_images") }
    /// Файл IDX с метками → Vec<u8>.
    pub fn load_labels(path: &str) -> Result<Vec<u8>, Box<dyn Error>> { todo!("модуль 4: mnist::load_labels") }
}

/// Перестановка 0..n (Фишер — Йейтс).
pub fn shuffled_indices(n: usize, rng: &mut Rng) -> Vec<usize> { todo!("модуль 4: shuffled_indices") }
