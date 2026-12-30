//! Модуль 1 — тесты для самопроверки.   cargo test --test module1
//!
//! Ожидаемый API (см. PDF модуля 1):
//!   ferrograd::perceptron::Perceptron —
//!     new(n_inputs) (веса и bias = 0), with_weights(w, b), weights() -> &[f32], bias() -> f32,
//!     predict(&self, &[f32]) -> u8   (1, если w·x + b > 0 СТРОГО, иначе 0)
//!     train_epoch(&mut self, &[(Vec<f32>, u8)], lr) -> usize   (число ошибок за эпоху)

use ferrograd::perceptron::Perceptron;

fn table(f: impl Fn(u8, u8) -> u8) -> Vec<(Vec<f32>, u8)> {
    [(0, 0), (0, 1), (1, 0), (1, 1)]
        .iter()
        .map(|&(a, b)| (vec![a as f32, b as f32], f(a, b)))
        .collect()
}

fn train_until_zero(p: &mut Perceptron, data: &[(Vec<f32>, u8)], max_epochs: usize) -> Option<usize> {
    for epoch in 1..=max_epochs {
        if p.train_epoch(data, 1.0) == 0 {
            return Some(epoch);
        }
    }
    None
}

#[test]
fn new_starts_at_zero() {
    let p = Perceptron::new(3);
    assert_eq!(p.weights(), &[0.0, 0.0, 0.0]);
    assert_eq!(p.bias(), 0.0);
}

#[test]
fn predict_uses_strict_threshold() {
    let p = Perceptron::with_weights(vec![1.0, -1.0], 0.0);
    assert_eq!(p.predict(&[2.0, 1.0]), 1); // 1 > 0
    assert_eq!(p.predict(&[1.0, 1.0]), 0); // 0 не > 0
    assert_eq!(p.predict(&[0.0, 1.0]), 0); // -1
}

#[test]
fn predict_uses_bias() {
    let p = Perceptron::with_weights(vec![0.0, 0.0], 0.5);
    assert_eq!(p.predict(&[0.0, 0.0]), 1);
}

#[test]
fn one_update_step_follows_rosenblatt_rule() {
    // w=[0,0], b=0; пример ([1, 2], t=1) → y=0, ошибка t−y=1 → w += lr·1·x, b += lr·1
    let mut p = Perceptron::new(2);
    let errors = p.train_epoch(&[(vec![1.0, 2.0], 1)], 0.5);
    assert_eq!(errors, 1);
    assert_eq!(p.weights(), &[0.5, 1.0]);
    assert_eq!(p.bias(), 0.5);
}

#[test]
fn correct_answer_changes_nothing() {
    let mut p = Perceptron::with_weights(vec![1.0, 1.0], -0.5);
    let errors = p.train_epoch(&[(vec![1.0, 0.0], 1)], 1.0);
    assert_eq!(errors, 0);
    assert_eq!(p.weights(), &[1.0, 1.0]);
    assert_eq!(p.bias(), -0.5);
}

#[test]
fn negative_error_moves_weights_down() {
    // t=0, но y=1 → w −= lr·x
    let mut p = Perceptron::with_weights(vec![1.0, 1.0], 0.0);
    p.train_epoch(&[(vec![1.0, 1.0], 0)], 1.0);
    assert_eq!(p.weights(), &[0.0, 0.0]);
    assert_eq!(p.bias(), -1.0);
}

#[test]
fn learns_and() {
    let data = table(|a, b| a & b);
    let mut p = Perceptron::new(2);
    let epochs = train_until_zero(&mut p, &data, 100).expect("AND должен сойтись");
    println!("AND сошёлся за {epochs} эпох: w = {:?}, b = {}", p.weights(), p.bias());
    for (x, t) in &data {
        assert_eq!(p.predict(x), *t);
    }
}

#[test]
fn learns_or_and_nand() {
    for (name, data) in [("OR", table(|a, b| a | b)), ("NAND", table(|a, b| 1 - (a & b)))] {
        let mut p = Perceptron::new(2);
        assert!(train_until_zero(&mut p, &data, 100).is_some(), "{name} должен сойтись");
    }
}

#[test]
fn cannot_learn_xor() {
    // Главный результат модуля: XOR линейно неразделим. Ошибки не исчезнут никогда.
    let data = table(|a, b| a ^ b);
    let mut p = Perceptron::new(2);
    assert!(train_until_zero(&mut p, &data, 1000).is_none(), "XOR не может сойтись — проверь predict/train_epoch");
}

#[test]
fn separates_points_above_a_line() {
    // точки выше прямой y = 2x − 1 → класс 1. Данные детерминированные (без Rng).
    let mut data = vec![];
    for i in 0..20 {
        for j in 0..20 {
            let x = -1.0 + i as f32 * 0.1;
            let y = -3.0 + j as f32 * 0.3;
            let d = y - (2.0 * x - 1.0);
            if d.abs() < 0.15 {
                continue; // оставляем зазор, чтобы задача точно была разделимой
            }
            data.push((vec![x, y], (d > 0.0) as u8));
        }
    }
    let mut p = Perceptron::new(2);
    let mut ok = false;
    for _ in 0..1000 {
        if p.train_epoch(&data, 0.1) == 0 {
            ok = true;
            break;
        }
    }
    assert!(ok, "на разделимых данных перцептрон обязан сойтись (теорема Новикова)");
    // прямая w1·x + w2·y + b = 0 → y = −(w1/w2)·x − b/w2; наклон должен быть около 2
    let w = p.weights();
    let slope = -w[0] / w[1];
    println!("наклон найденной прямой: {slope:.3}");
    assert!((slope - 2.0).abs() < 0.6, "наклон {slope}, ожидали ≈ 2");
}
