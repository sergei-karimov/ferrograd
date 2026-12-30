//! Модуль 1. Перцептрон Розенблатта.

pub struct Perceptron {
    w: Vec<f32>,
    b: f32,
}

impl Perceptron {
    /// Нулевые веса и смещение.
    pub fn new(n_inputs: usize) -> Self {
        Self {
            w: vec![0.0; n_inputs],
            b: 0.0,
        }
    }

    pub fn with_weights(w: Vec<f32>, b: f32) -> Self {
        Self { w, b }
    }

    pub fn weights(&self) -> &[f32] {
        &self.w
    }
    pub fn bias(&self) -> f32 {
        self.b
    }

    /// 1, если w·x + b > 0, иначе 0.
    pub fn predict(&self, x: &[f32]) -> u8 {
        if x.len() != self.w.len() {
            panic!("размер входа не совпадает с числом весов");
        }

        let dot: f32 = self.w.iter().zip(x).map(|(w, x)| w * x).sum();

        u8::from(dot + self.b > 0.0)
    }

    /// Одна эпоха правила Розенблатта; возвращает число ошибок за эпоху.
    pub fn train_epoch(&mut self, data: &[(Vec<f32>, u8)], lr: f32) -> usize {
        let mut errors = 0;

        for (x, target) in data {
            let error = f32::from(*target) - f32::from(self.predict(x));

            if error != 0.0 {
                let step = lr * error;
                for (w, x) in self.w.iter_mut().zip(x) {
                    *w += step * x;
                }
                self.b += step;
                errors += 1;
            }
        }

        errors
    }
}
