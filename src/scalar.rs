//! Модуль 3. Autograd на скалярах (как micrograd).

use std::ops::{Add, Mul, Neg, Sub};

/// Дешёвая в клонировании ссылка на узел графа: клон указывает на ТОТ ЖЕ узел.
#[derive(Clone)]
pub struct Value {
    // TODO(модуль 3): Rc<RefCell<…>> — см. PDF модуля 3
}

impl Value {
    pub fn new(data: f64) -> Self { todo!("модуль 3: Value::new") }
    pub fn data(&self) -> f64 { todo!("модуль 3: Value::data") }
    pub fn grad(&self) -> f64 { todo!("модуль 3: Value::grad") }
    pub fn tanh(&self) -> Value { todo!("модуль 3: Value::tanh") }
    pub fn exp(&self) -> Value { todo!("модуль 3: Value::exp") }
    pub fn powf(&self, k: f64) -> Value { todo!("модуль 3: Value::powf") }
    pub fn relu(&self) -> Value { todo!("модуль 3: Value::relu") }
    /// Обратный проход от этого узла (его градиент = 1).
    pub fn backward(&self) { todo!("модуль 3: Value::backward") }
}

impl<'a> Add<&'a Value> for &'a Value { type Output = Value; fn add(self, o: &Value) -> Value { todo!("модуль 3: &a + &b") } }
impl<'a> Mul<&'a Value> for &'a Value { type Output = Value; fn mul(self, o: &Value) -> Value { todo!("модуль 3: &a * &b") } }
impl<'a> Sub<&'a Value> for &'a Value { type Output = Value; fn sub(self, o: &Value) -> Value { todo!("модуль 3: &a - &b") } }
impl<'a> Neg for &'a Value { type Output = Value; fn neg(self) -> Value { todo!("модуль 3: -&a") } }
