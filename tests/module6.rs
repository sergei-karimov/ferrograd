//! Модуль 6 — тесты для самопроверки.   cargo test --release --test module6
//! (эксперименты:  cargo test --release --test module6 -- --ignored --nocapture)
//!
//! Ожидаемый API (см. PDF модуля 6):
//!   Tensor::narrow_cols(&self, start, len) -> Tensor        — столбцы [start, start+len)
//!   ferrograd::rnn::RnnCell::new(input, hidden, &mut Rng); step(&self, x: &Tensor, h: &Tensor) -> Tensor;
//!                                                         parameters() -> Vec<Tensor>
//!   ferrograd::rnn::LstmState { pub h: Tensor, pub c: Tensor }; LstmState::zeros(batch, hidden)
//!   ferrograd::rnn::LstmCell::new(input, hidden, &mut Rng); step(&self, x: &Tensor, s: &LstmState) -> LstmState;
//!                                                         parameters() -> Vec<Tensor>
//!   ferrograd::optim::clip_grad_norm(&[Tensor], max_norm) -> f32 — возвращает норму ДО обрезки

use ferrograd::loss::{accuracy, cross_entropy};
use ferrograd::matrix::Matrix;
use ferrograd::nn::{Linear, Module};
use ferrograd::optim::{clip_grad_norm, Adam, Optimizer};
use ferrograd::rng::Rng;
use ferrograd::rnn::{LstmCell, LstmState, RnnCell};
use ferrograd::tensor::Tensor;

/// Как #[should_panic], но паника заглушки todo!() НЕ засчитывается:
/// тест пройдёт, только если твой код сам отказался работать с неверными данными.
fn assert_panics(f: impl FnOnce() + std::panic::UnwindSafe) {
    match std::panic::catch_unwind(f) {
        Ok(()) => panic!("ожидалась паника на неверных данных, но код отработал без ошибки"),
        Err(e) => {
            let msg = e.downcast_ref::<String>().cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            assert!(!msg.contains("not yet implemented") && !msg.contains("not implemented"),
                "это ещё заглушка todo!(): {msg}");
        }
    }
}

fn check(name: &str, a: f32, n: f32) {
    let tol = 2e-3 + 2e-2 * a.abs().max(n.abs());
    assert!((a - n).abs() <= tol, "{name}: аналитический {a} vs численный {n}");
}

fn gradcheck(name: &str, params: &[Tensor], f: &dyn Fn() -> Tensor) {
    for p in params {
        p.zero_grad();
    }
    f().backward();
    let eps = 1e-2;
    for (k, p) in params.iter().enumerate() {
        let g = p.grad().unwrap_or_else(|| panic!("{name}: нет градиента у параметра {k}"));
        let base = p.value();
        for i in 0..base.data().len() {
            let mut a = base.clone();
            a.data_mut()[i] += eps;
            p.set_value(a);
            let lp = f().item();
            let mut b = base.clone();
            b.data_mut()[i] -= eps;
            p.set_value(b);
            let lm = f().item();
            p.set_value(base.clone());
            check(&format!("{name} p{k}[{i}]"), g.data()[i], (lp - lm) / (2.0 * eps));
        }
    }
}

#[test]
fn narrow_cols_values_and_grad() {
    let x = Tensor::param(Matrix::from_vec(2, 4, vec![0., 1., 2., 3., 4., 5., 6., 7.]));
    let y = x.narrow_cols(1, 2);
    assert_eq!(y.shape(), (2, 2));
    assert_eq!(y.value().data(), &[1., 2., 5., 6.]);
    y.sum().backward();
    assert_eq!(x.grad().unwrap().data(), &[0., 1., 1., 0., 0., 1., 1., 0.]);
}

#[test]
fn narrow_cols_out_of_range_panics() {
    assert_panics(|| {
        let _ = Tensor::constant(Matrix::zeros(1, 4)).narrow_cols(3, 2);
    });
}

#[test]
fn rnn_cell_shapes_and_range() {
    let mut r = Rng::new(1);
    let cell = RnnCell::new(5, 7, &mut r);
    let x = Tensor::constant(Matrix::randn(3, 5, 3.0, &mut r));
    let h = cell.step(&x, &Tensor::constant(Matrix::zeros(3, 7)));
    assert_eq!(h.shape(), (3, 7));
    assert!(h.value().data().iter().all(|v| v.abs() <= 1.0), "h = tanh(…) ∈ [−1, 1]");
}

#[test]
fn lstm_cell_shapes() {
    let mut r = Rng::new(2);
    let cell = LstmCell::new(4, 6, &mut r);
    let s0 = LstmState::zeros(3, 6);
    assert_eq!((s0.h.shape(), s0.c.shape()), ((3, 6), (3, 6)));
    let s1 = cell.step(&Tensor::constant(Matrix::randn(3, 4, 1.0, &mut r)), &s0);
    assert_eq!((s1.h.shape(), s1.c.shape()), ((3, 6), (3, 6)));
    assert!(s1.h.value().data().iter().all(|v| v.abs() < 1.0), "h = o·tanh(c) по модулю < 1");
}

#[test]
fn lstm_state_actually_carries_memory() {
    // один и тот же вход на шаге 2, разная история → разный выход
    let mut r = Rng::new(3);
    let cell = LstmCell::new(2, 4, &mut r);
    let x_a = Tensor::constant(Matrix::from_vec(1, 2, vec![1., 0.]));
    let x_b = Tensor::constant(Matrix::from_vec(1, 2, vec![0., 1.]));
    let same = Tensor::constant(Matrix::from_vec(1, 2, vec![0.5, 0.5]));
    let h1 = cell.step(&same, &cell.step(&x_a, &LstmState::zeros(1, 4))).h.value();
    let h2 = cell.step(&same, &cell.step(&x_b, &LstmState::zeros(1, 4))).h.value();
    assert_ne!(h1, h2, "состояние не влияет на выход — проверь, что h и c передаются дальше");
}

#[test]
fn rnn_gradcheck_through_time() {
    let mut r = Rng::new(4);
    let cell = RnnCell::new(2, 3, &mut r);
    let xs: Vec<Tensor> = (0..4).map(|_| Tensor::constant(Matrix::randn(2, 2, 1.0, &mut r))).collect();
    let w = Tensor::constant(Matrix::randn(2, 3, 1.0, &mut r));
    let f = || {
        let mut h = Tensor::constant(Matrix::zeros(2, 3));
        for x in &xs {
            h = cell.step(x, &h);
        }
        h.mul(&w).sum()
    };
    gradcheck("RNN BPTT", &cell.parameters(), &f);
}

#[test]
fn lstm_gradcheck_through_time() {
    // BPTT писать не надо: развёрнутый цикл + твой autograd = правильные градиенты
    let mut r = Rng::new(5);
    let cell = LstmCell::new(2, 3, &mut r);
    let xs: Vec<Tensor> = (0..3).map(|_| Tensor::constant(Matrix::randn(2, 2, 1.0, &mut r))).collect();
    let w = Tensor::constant(Matrix::randn(2, 3, 1.0, &mut r));
    let f = || {
        let mut s = LstmState::zeros(2, 3);
        for x in &xs {
            s = cell.step(x, &s);
        }
        s.h.mul(&w).sum().add(&s.c.sum().scale(0.3))
    };
    gradcheck("LSTM BPTT", &cell.parameters(), &f);
}

#[test]
fn clip_grad_norm_scales_down_only() {
    let a = Tensor::param(Matrix::from_vec(1, 2, vec![0., 0.]));
    let b = Tensor::param(Matrix::from_vec(1, 1, vec![0.]));
    // градиенты: a → [3, 0], b → [4]; общая норма = 5
    a.mul(&Tensor::constant(Matrix::from_vec(1, 2, vec![3., 0.]))).sum().add(&b.scale(4.0).sum()).backward();
    let n = clip_grad_norm(&[a.clone(), b.clone()], 1.0);
    assert!((n - 5.0).abs() < 1e-5, "вернуть норму ДО обрезки, получили {n}");
    let ga = a.grad().unwrap();
    let gb = b.grad().unwrap();
    assert!((ga[(0, 0)] - 0.6).abs() < 1e-5 && (gb[(0, 0)] - 0.8).abs() < 1e-5, "после обрезки норма = 1: [0.6, 0] и [0.8]");
    let n2 = clip_grad_norm(&[a.clone(), b.clone()], 10.0);
    assert!((n2 - 1.0).abs() < 1e-5);
    assert!((a.grad().unwrap()[(0, 0)] - 0.6).abs() < 1e-5, "если норма меньше порога — ничего не менять");
}

fn one_hot(ids: &[usize], n: usize) -> Tensor {
    let mut m = Matrix::zeros(ids.len(), n);
    for (i, &k) in ids.iter().enumerate() {
        m[(i, k)] = 1.0;
    }
    Tensor::constant(m)
}

/// Задача «копирование»: первый символ, потом k случайных; на последнем шаге назвать первый.
fn copy_task_accuracy(k: usize, use_lstm: bool, seed: u64) -> f32 {
    let (sym, hid, batch) = (4, 24, 32);
    let mut r = Rng::new(seed);
    let lstm = LstmCell::new(sym, hid, &mut r);
    let rnn = RnnCell::new(sym, hid, &mut r);
    let head = Linear::new(hid, sym, &mut r);
    let mut params = if use_lstm { lstm.parameters() } else { rnn.parameters() };
    params.extend(head.parameters());
    let mut opt = Adam::new(params.clone(), 0.01);
    let run = |r: &mut Rng| {
        let seqs: Vec<Vec<usize>> = (0..batch).map(|_| (0..=k).map(|_| r.below(sym)).collect()).collect();
        let target: Vec<usize> = seqs.iter().map(|s| s[0]).collect();
        let (mut s, mut h) = (LstmState::zeros(batch, hid), Tensor::constant(Matrix::zeros(batch, hid)));
        for t in 0..=k {
            let x = one_hot(&seqs.iter().map(|q| q[t]).collect::<Vec<_>>(), sym);
            if use_lstm { s = lstm.step(&x, &s) } else { h = rnn.step(&x, &h) }
        }
        (head.forward(if use_lstm { &s.h } else { &h }), target)
    };
    for _ in 0..400 {
        opt.zero_grad();
        let (logits, y) = run(&mut r);
        cross_entropy(&logits, &y).backward();
        clip_grad_norm(&params, 1.0);
        opt.step();
    }
    let (logits, y) = run(&mut r);
    accuracy(&logits.value(), &y)
}

#[test]
fn lstm_remembers_first_symbol() {
    let acc = copy_task_accuracy(10, true, 6);
    println!("LSTM, k = 10: точность {acc:.2}");
    assert!(acc > 0.9, "LSTM должна запомнить символ через 10 шагов, точность {acc}");
}

/// Эксперимент: найди k, на котором простая RNN ломается. Сравни с LSTM.
#[test]
#[ignore]
fn experiment_rnn_vs_lstm_memory() {
    for k in [2, 5, 10, 20, 40] {
        println!("k = {k:>2}:  RNN {:.2}   LSTM {:.2}", copy_task_accuracy(k, false, 7), copy_task_accuracy(k, true, 7));
    }
}
