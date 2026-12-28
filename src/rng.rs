//! Модуль 0. Генератор псевдослучайных чисел xorshift64 — свой, без крейта rand.
//! Тесты сверяют точные числа, поэтому алгоритм — строго как в PDF модуля 0.

use std::f32::consts::PI;

pub struct Rng {
    value: u64,
}

impl Rng {
    /// seed = 0 недопустим для xorshift — подмени его константой из PDF.
    pub fn new(seed: u64) -> Self {
        if seed == 0 {
            Self {
                value: 0x9E3779B97F4A7C15,
            }
        } else {
            Self { value: seed }
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.value ^= self.value << 13;
        self.value ^= self.value >> 7;
        self.value ^= self.value << 17;

        self.value
    }

    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Равномерно в [lo, hi).
    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    /// Стандартное нормальное распределение (Бокс — Мюллер).
    pub fn normal(&mut self) -> f32 {
        let first: f32 = self.next_f32().max(1e-7);
        let second: f32 = self.next_f32();

        (-2.0 * first.ln()).sqrt() * (2.0 * PI * second).cos()
    }

    /// Целое в [0, n).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}
