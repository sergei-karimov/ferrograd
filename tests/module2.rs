//! Модуль 2 — тесты для самопроверки.   cargo test --test module2
//!
//! Ожидаемый API (см. PDF модуля 2), всё в ferrograd::layers:
//!   trait Layer { forward(&mut self, &Matrix) -> Matrix; backward(&mut self, &Matrix) -> Matrix;
//!                 step(&mut self, lr: f32) {} }
//!   Dense { pub w: Matrix (in×out), pub b: Matrix (1×out), pub dw: Matrix, pub db: Matrix, … }
//!     Dense::new(in, out, &mut Rng) — w ~ N(0, 1/in), b = 0.
//!     backward ЗАПИСЫВАЕТ dw, db (не копит), возвращает dL/dX; step: w −= lr·dw, b −= lr·db
//!   Sigmoid::new(), Tanh::new(), Relu::new()
//!   Sequential::new(Vec<Box<dyn Layer>>) с forward / backward / step
//!   mse(pred, target) -> (f32, Matrix): среднее (p−t)² по ВСЕМ элементам и его градиент

use ferrograd::layers::{mse, Dense, Layer, Relu, Sequential, Sigmoid, Tanh};
use ferrograd::matrix::Matrix;
use ferrograd::rng::Rng;

/// L = Σ (layer(x) ⊙ R). Тогда dL/dY = R — удобно проверять любой слой.
fn probe_loss(layer: &mut dyn Layer, x: &Matrix, r: &Matrix) -> f32 {
    layer.forward(x).mul_elem(r).sum()
}

fn check(name: &str, analytic: f32, numeric: f32) {
    let tol = 2e-3 + 2e-2 * analytic.abs().max(numeric.abs());
    assert!(
        (analytic - numeric).abs() <= tol,
        "{name}: аналитический {analytic} vs численный {numeric}"
    );
}

/// Входы подальше от нуля, чтобы излом ReLU не попал между x−ε и x+ε.
fn away_from_zero(m: Matrix) -> Matrix {
    m.map(|v| if v.abs() < 0.1 { v + 0.2_f32.copysign(v) } else { v })
}

fn gradcheck_input(name: &str, layer: &mut dyn Layer, x: &Matrix, r: &Matrix) {
    let eps = 1e-2;
    let _ = probe_loss(layer, x, r);
    let dx = layer.backward(r);
    assert_eq!((dx.rows(), dx.cols()), (x.rows(), x.cols()), "{name}: форма dL/dX");
    for i in 0..x.rows() {
        for j in 0..x.cols() {
            let mut xp = x.clone();
            xp[(i, j)] += eps;
            let mut xm = x.clone();
            xm[(i, j)] -= eps;
            let num = (probe_loss(layer, &xp, r) - probe_loss(layer, &xm, r)) / (2.0 * eps);
            check(&format!("{name} dX[{i},{j}]"), dx[(i, j)], num);
        }
    }
}

#[test]
fn dense_forward_is_xw_plus_b() {
    let mut r = Rng::new(1);
    let mut d = Dense::new(2, 3, &mut r);
    d.w = Matrix::from_vec(2, 3, vec![1., 2., 3., 4., 5., 6.]);
    d.b = Matrix::from_vec(1, 3, vec![0.5, 0., -0.5]);
    let y = d.forward(&Matrix::from_vec(2, 2, vec![1., 0., 0., 1.]));
    assert_eq!(y.data(), &[1.5, 2., 2.5, 4.5, 5., 5.5]);
}

#[test]
fn dense_init_shapes_and_scale() {
    let mut r = Rng::new(2);
    let d = Dense::new(400, 50, &mut r);
    assert_eq!((d.w.rows(), d.w.cols()), (400, 50));
    assert_eq!((d.b.rows(), d.b.cols()), (1, 50));
    assert!(d.b.data().iter().all(|&v| v == 0.0), "bias должен стартовать с нуля");
    let n = d.w.data().len() as f32;
    let std = (d.w.data().iter().map(|v| v * v).sum::<f32>() / n).sqrt();
    assert!((std - (1.0f32 / 400.0).sqrt()).abs() < 0.01, "std весов {std}, ожидали √(1/in) = 0.05");
}

#[test]
fn dense_weight_grads_match_numeric() {
    let mut rng = Rng::new(3);
    let mut d = Dense::new(3, 2, &mut rng);
    let x = Matrix::randn(4, 3, 1.0, &mut rng);
    let r = Matrix::randn(4, 2, 1.0, &mut rng);
    let _ = probe_loss(&mut d, &x, &r);
    let _ = d.backward(&r);
    let (dw, db) = (d.dw.clone(), d.db.clone());
    assert_eq!((dw.rows(), dw.cols()), (3, 2), "dw той же формы, что w");
    assert_eq!((db.rows(), db.cols()), (1, 2), "db той же формы, что b");
    let eps = 1e-2;
    for i in 0..3 {
        for j in 0..2 {
            let orig = d.w[(i, j)];
            d.w[(i, j)] = orig + eps;
            let lp = probe_loss(&mut d, &x, &r);
            d.w[(i, j)] = orig - eps;
            let lm = probe_loss(&mut d, &x, &r);
            d.w[(i, j)] = orig;
            check(&format!("dW[{i},{j}]"), dw[(i, j)], (lp - lm) / (2.0 * eps));
        }
    }
    for j in 0..2 {
        let orig = d.b[(0, j)];
        d.b[(0, j)] = orig + eps;
        let lp = probe_loss(&mut d, &x, &r);
        d.b[(0, j)] = orig - eps;
        let lm = probe_loss(&mut d, &x, &r);
        d.b[(0, j)] = orig;
        check(&format!("db[{j}]"), db[(0, j)], (lp - lm) / (2.0 * eps));
    }
}

#[test]
fn dense_backward_overwrites_not_accumulates() {
    let mut rng = Rng::new(4);
    let mut d = Dense::new(2, 2, &mut rng);
    let x = Matrix::randn(3, 2, 1.0, &mut rng);
    let g = Matrix::randn(3, 2, 1.0, &mut rng);
    d.forward(&x);
    d.backward(&g);
    let first = d.dw.clone();
    d.forward(&x);
    d.backward(&g);
    assert_eq!(d.dw, first, "второй backward должен дать то же dw, а не удвоенное");
}

#[test]
fn dense_input_grad_matches_numeric() {
    let mut rng = Rng::new(5);
    let mut d = Dense::new(3, 4, &mut rng);
    let x = Matrix::randn(2, 3, 1.0, &mut rng);
    let r = Matrix::randn(2, 4, 1.0, &mut rng);
    gradcheck_input("Dense", &mut d, &x, &r);
}

#[test]
fn activations_match_numeric() {
    let mut rng = Rng::new(6);
    let x = away_from_zero(Matrix::randn(3, 4, 1.5, &mut rng));
    let r = Matrix::randn(3, 4, 1.0, &mut rng);
    gradcheck_input("Sigmoid", &mut Sigmoid::new(), &x, &r);
    gradcheck_input("Tanh", &mut Tanh::new(), &x, &r);
    gradcheck_input("Relu", &mut Relu::new(), &x, &r);
}

#[test]
fn activation_values() {
    let x = Matrix::from_vec(1, 3, vec![-1., 0., 2.]);
    let s = Sigmoid::new().forward(&x);
    assert!((s[(0, 1)] - 0.5).abs() < 1e-6 && (s[(0, 2)] - 0.880797).abs() < 1e-5);
    assert_eq!(Relu::new().forward(&x).data(), &[0., 0., 2.]);
    assert!((Tanh::new().forward(&x)[(0, 0)] + 0.761594).abs() < 1e-5);
}

#[test]
fn mse_value_and_grad() {
    let p = Matrix::from_vec(2, 1, vec![1.0, 3.0]);
    let t = Matrix::from_vec(2, 1, vec![0.0, 1.0]);
    let (l, g) = mse(&p, &t);
    assert!((l - 2.5).abs() < 1e-6, "mse = (1 + 4)/2 = 2.5, получили {l}");
    assert_eq!(g.data(), &[1.0, 2.0]); // 2·(p−t)/N
}

#[test]
fn whole_network_grad_matches_numeric() {
    // сеть 2-4-1 целиком: проверяем dL/dX через Sequential
    let mut rng = Rng::new(7);
    let mut net = Sequential::new(vec![
        Box::new(Dense::new(2, 4, &mut rng)),
        Box::new(Tanh::new()),
        Box::new(Dense::new(4, 1, &mut rng)),
        Box::new(Sigmoid::new()),
    ]);
    let x = Matrix::randn(3, 2, 1.0, &mut rng);
    let t = Matrix::from_vec(3, 1, vec![0., 1., 1.]);
    let (_, g) = mse(&net.forward(&x), &t);
    let dx = net.backward(&g);
    let eps = 1e-2;
    for i in 0..3 {
        for j in 0..2 {
            let mut xp = x.clone();
            xp[(i, j)] += eps;
            let mut xm = x.clone();
            xm[(i, j)] -= eps;
            let num = (mse(&net.forward(&xp), &t).0 - mse(&net.forward(&xm), &t).0) / (2.0 * eps);
            check(&format!("net dX[{i},{j}]"), dx[(i, j)], num);
        }
    }
}

fn xor_run(seed: u64) -> f32 {
    let mut rng = Rng::new(seed);
    let mut net = Sequential::new(vec![
        Box::new(Dense::new(2, 4, &mut rng)),
        Box::new(Sigmoid::new()),
        Box::new(Dense::new(4, 1, &mut rng)),
        Box::new(Sigmoid::new()),
    ]);
    let x = Matrix::from_vec(4, 2, vec![0., 0., 0., 1., 1., 0., 1., 1.]);
    let t = Matrix::from_vec(4, 1, vec![0., 1., 1., 0.]);
    let mut loss = 1.0;
    for _ in 0..20_000 {
        let (l, g) = mse(&net.forward(&x), &t);
        loss = l;
        net.backward(&g);
        net.step(2.0);
    }
    loss
}

#[test]
fn mlp_solves_xor() {
    // Полный батч из 4 примеров, lr = 2.0, 20 000 эпох. Из-за случайной инициализации
    // отдельный запуск может застрять в локальном минимуме, поэтому смотрим на 5 seed'ов.
    let losses: Vec<f32> = (1..=5).map(xor_run).collect();
    println!("loss по seed'ам: {losses:?}");
    let solved = losses.iter().filter(|&&l| l < 0.01).count();
    assert!(solved >= 3, "XOR решён только в {solved} из 5 запусков: {losses:?}");
}
