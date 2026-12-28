//! Модуль 4. Функции потерь и метрики.

use crate::matrix::Matrix;
use crate::tensor::Tensor;

/// Softmax + cross-entropy, среднее по батчу → тензор 1×1. Численно устойчиво.
pub fn cross_entropy(logits: &Tensor, targets: &[usize]) -> Tensor { todo!("модуль 4: cross_entropy") }

/// Доля строк, где argmax совпал с целью.
pub fn accuracy(logits: &Matrix, targets: &[usize]) -> f32 { todo!("модуль 4: accuracy") }
