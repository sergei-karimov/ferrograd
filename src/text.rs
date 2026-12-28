//! Модуль 5. Текст: словарь символов.

use crate::rng::Rng;

pub struct Vocab { /* TODO(модуль 5) */ }
impl Vocab {
    /// Уникальные символы (char), отсортированные по возрастанию.
    pub fn from_text(text: &str) -> Self { todo!("модуль 5: Vocab::from_text") }
    pub fn size(&self) -> usize { todo!("модуль 5: Vocab::size") }
    pub fn encode(&self, s: &str) -> Vec<usize> { todo!("модуль 5: Vocab::encode") }
    pub fn decode(&self, ids: &[usize]) -> String { todo!("модуль 5: Vocab::decode") }
}

/// Первые ⌊(1 − val_frac)·n⌋ — обучение, остальное — валидация.
pub fn train_val_split(ids: &[usize], val_frac: f64) -> (Vec<usize>, Vec<usize>) { todo!("модуль 5: train_val_split") }

/// Выбор номера из softmax(logits / temperature).
pub fn sample_with_temperature(logits: &[f32], temperature: f32, rng: &mut Rng) -> usize { todo!("модуль 5: sample_with_temperature") }
