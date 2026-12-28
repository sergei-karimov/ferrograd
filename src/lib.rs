//! mygrad — твой фреймворк нейросетей с нуля.
//!
//! Все публичные типы и функции уже объявлены: сигнатуры — это контракт с тестами в tests/.
//! Тела — `todo!()`. Твоя задача — заменить каждый `todo!()` реализацией.
//! Поля структур (кроме публичных) и вспомогательные функции придумываешь сам.
//!
//! Порядок: модуль 0 → 8, см. docs/ и README.md.

// Заглушки ещё не используют свои параметры. Убери эту строку, когда закончишь курс:
#![allow(unused_variables, dead_code, unused_imports)]

pub mod rng;        // модуль 0
pub mod matrix;     // модуль 0
pub mod perceptron; // модуль 1
pub mod layers;     // модуль 2
pub mod scalar;     // модуль 3
pub mod tensor;     // модуль 3 (+ 5, 6, 8)
pub mod nn;         // модуль 4 (+ 8)
pub mod loss;       // модуль 4
pub mod optim;      // модуль 4 (+ 6)
pub mod data;       // модуль 4
pub mod io;         // модуль 4
pub mod text;       // модуль 5
pub mod rnn;        // модуль 6
pub mod backend;    // модуль 7
pub mod moe;        // модуль 8
