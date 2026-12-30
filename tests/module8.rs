//! Модуль 8 — тесты для самопроверки.   cargo test --release --test module8
//!
//! Последовательность здесь — матрица T×C: строка = момент времени (батч = 1 текст).
//! Ожидаемый API (см. PDF модуля 8):
//!   Tensor::shift_down(&self, k) -> Tensor      — строки сдвинуты вниз на k, сверху нули
//!   Tensor::softmax_rows(&self) -> Tensor       — softmax в каждой строке
//!   ferrograd::nn::RmsNorm::new(dim)                — pub weight (1×dim, старт = 1); Module
//!   ferrograd::nn::CausalConv::new(c_in, c_out, kernel, dilation, &mut Rng) — Module, T×c_in → T×c_out
//!       y[t] = b + Σₖ x[t − (kernel−1−k)·dilation] · Wₖ   (за пределами начала — нули)
//!   ferrograd::nn::CausalSelfAttention::new(d_model, n_heads, &mut Rng) — Module, T×d → T×d
//!   ferrograd::moe::MoE::new(d, n_experts, top_k, hidden, &mut Rng)
//!       forward(&self, x) -> (Tensor T×d, Tensor aux 1×1); gates(&self, x) -> Matrix T×n_experts;
//!       parameters() -> Vec<Tensor>

use ferrograd::matrix::Matrix;
use ferrograd::moe::MoE;
use ferrograd::nn::{CausalConv, CausalSelfAttention, Module, RmsNorm};
use ferrograd::rng::Rng;
use ferrograd::tensor::Tensor;

fn check(name: &str, a: f32, n: f32) {
    let tol = 3e-3 + 3e-2 * a.abs().max(n.abs());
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

/// Меняем только строку `t` входа и проверяем, что строки < t выхода не изменились.
fn assert_causal(name: &str, f: &dyn Fn(&Tensor) -> Tensor, x: &Matrix, t: usize) {
    let y1 = f(&Tensor::constant(x.clone())).value();
    let mut x2 = x.clone();
    for j in 0..x.cols() {
        x2[(t, j)] += 5.0;
    }
    let y2 = f(&Tensor::constant(x2)).value();
    for i in 0..t {
        for j in 0..y1.cols() {
            assert!((y1[(i, j)] - y2[(i, j)]).abs() < 1e-5, "{name}: выход в момент {i} зависит от будущего момента {t}");
        }
    }
    let changed = (0..y1.cols()).any(|j| (y1[(t, j)] - y2[(t, j)]).abs() > 1e-6);
    assert!(changed, "{name}: момент {t} не зависит сам от себя — подозрительно");
}

// ───────────── новые операции ─────────────

#[test]
fn shift_down_values_and_grad() {
    let x = Tensor::param(Matrix::from_vec(3, 2, vec![1., 2., 3., 4., 5., 6.]));
    let y = x.shift_down(1);
    assert_eq!(y.value().data(), &[0., 0., 1., 2., 3., 4.]);
    y.sum().backward();
    assert_eq!(x.grad().unwrap().data(), &[1., 1., 1., 1., 0., 0.], "последняя строка «выпала» → градиент 0");
    assert_eq!(x.shift_down(5).value().data(), &[0.; 6]);
}

#[test]
fn softmax_rows_values_and_grad() {
    let x = Tensor::constant(Matrix::from_vec(2, 3, vec![1., 2., 3., 1000., 1000., 1000.]));
    let s = x.softmax_rows().value();
    assert!((s[(0, 2)] - 0.665241).abs() < 1e-5);
    assert!((s[(1, 0)] - 1.0 / 3.0).abs() < 1e-5, "большие логиты не должны давать NaN");
    let mut r = Rng::new(1);
    let p = Tensor::param(Matrix::randn(3, 4, 1.0, &mut r));
    let w = Tensor::constant(Matrix::randn(3, 4, 1.0, &mut r));
    gradcheck("softmax_rows", &[p.clone()], &|| p.softmax_rows().mul(&w).sum());
}

#[test]
fn rmsnorm_normalizes_rows() {
    let n = RmsNorm::new(4);
    let y = n.forward(&Tensor::constant(Matrix::from_vec(2, 4, vec![1., 1., 1., 1., 2., -2., 2., -2.]))).value();
    for i in 0..2 {
        let ms: f32 = (0..4).map(|j| y[(i, j)].powi(2)).sum::<f32>() / 4.0;
        assert!((ms - 1.0).abs() < 1e-3, "после RMSNorm средний квадрат строки = 1, получили {ms}");
    }
    let mut r = Rng::new(2);
    let x = Tensor::param(Matrix::randn(3, 4, 1.0, &mut r));
    let w = Tensor::constant(Matrix::randn(3, 4, 1.0, &mut r));
    let mut params = n.parameters();
    params.push(x.clone());
    gradcheck("RmsNorm", &params, &|| n.forward(&x).mul(&w).sum());
}

// ───────────── свёртка ─────────────

#[test]
fn causal_conv_matches_formula() {
    let mut r = Rng::new(3);
    let (t, cin, cout, k, dil) = (9, 2, 3, 3, 2);
    let conv = CausalConv::new(cin, cout, k, dil, &mut r);
    let x = Matrix::randn(t, cin, 1.0, &mut r);
    let y = conv.forward(&Tensor::constant(x.clone())).value();
    assert_eq!((y.rows(), y.cols()), (t, cout));
    // восстановим веса из parameters(): ожидаем порядок [W0, W1, …, W(k−1), bias]
    let p = conv.parameters();
    assert_eq!(p.len(), k + 1, "параметры CausalConv: k матриц ядра + bias");
    for tt in 0..t {
        for o in 0..cout {
            let mut want = p[k].value()[(0, o)];
            for (kk, w) in p[..k].iter().enumerate() {
                let back = (k - 1 - kk) * dil;
                if tt >= back {
                    for c in 0..cin {
                        want += x[(tt - back, c)] * w.value()[(c, o)];
                    }
                }
            }
            assert!((y[(tt, o)] - want).abs() < 1e-4, "y[{tt},{o}] = {} vs {want}", y[(tt, o)]);
        }
    }
}

#[test]
fn causal_conv_is_causal_and_has_right_receptive_field() {
    let mut r = Rng::new(4);
    let conv = CausalConv::new(2, 2, 2, 4, &mut r); // видит t и t−4
    let x = Matrix::randn(10, 2, 1.0, &mut r);
    let f = |x: &Tensor| conv.forward(x);
    assert_causal("CausalConv", &f, &x, 5);
    // момент 9 зависит от 5 (= 9 − 4), но НЕ от 6, 7, 8
    let base = f(&Tensor::constant(x.clone())).value();
    for (src, should) in [(5, true), (6, false), (7, false), (8, false)] {
        let mut x2 = x.clone();
        x2[(src, 0)] += 3.0;
        let d = (f(&Tensor::constant(x2)).value()[(9, 0)] - base[(9, 0)]).abs();
        assert_eq!(d > 1e-6, should, "зависимость y[9] от x[{src}]");
    }
}

#[test]
fn causal_conv_gradcheck() {
    let mut r = Rng::new(5);
    let conv = CausalConv::new(2, 3, 2, 2, &mut r);
    let x = Tensor::param(Matrix::randn(6, 2, 1.0, &mut r));
    let w = Tensor::constant(Matrix::randn(6, 3, 1.0, &mut r));
    let mut params = conv.parameters();
    params.push(x.clone());
    gradcheck("CausalConv", &params, &|| conv.forward(&x).mul(&w).sum());
}

// ───────────── внимание ─────────────

#[test]
fn attention_shape_and_causality() {
    let mut r = Rng::new(6);
    let att = CausalSelfAttention::new(8, 2, &mut r);
    let x = Matrix::randn(7, 8, 1.0, &mut r);
    assert_eq!(att.forward(&Tensor::constant(x.clone())).shape(), (7, 8));
    let f = |x: &Tensor| att.forward(x);
    for t in [1, 3, 6] {
        assert_causal("Attention", &f, &x, t);
    }
}

#[test]
fn attention_first_position_sees_only_itself() {
    // в момент 0 доступен только он сам → выход не меняется от любых изменений в 1..T
    let mut r = Rng::new(7);
    let att = CausalSelfAttention::new(4, 1, &mut r);
    let x = Matrix::randn(5, 4, 1.0, &mut r);
    let y0 = att.forward(&Tensor::constant(x.clone())).value();
    let y1 = att.forward(&Tensor::constant(Matrix::from_vec(1, 4, x.data()[..4].to_vec()))).value();
    for j in 0..4 {
        assert!((y0[(0, j)] - y1[(0, j)]).abs() < 1e-5);
    }
}

#[test]
fn attention_gradcheck() {
    let mut r = Rng::new(8);
    let att = CausalSelfAttention::new(4, 2, &mut r);
    let x = Tensor::param(Matrix::randn(4, 4, 1.0, &mut r));
    let w = Tensor::constant(Matrix::randn(4, 4, 1.0, &mut r));
    let mut params = att.parameters();
    params.push(x.clone());
    gradcheck("Attention", &params, &|| att.forward(&x).mul(&w).sum());
}

// ───────────── MoE ─────────────

#[test]
fn moe_gates_pick_exactly_top_k() {
    let mut r = Rng::new(9);
    let moe = MoE::new(6, 8, 2, 12, &mut r);
    let x = Tensor::constant(Matrix::randn(10, 6, 1.0, &mut r));
    let g = moe.gates(&x);
    assert_eq!((g.rows(), g.cols()), (10, 8));
    for i in 0..10 {
        let nz = (0..8).filter(|&j| g[(i, j)] > 0.0).count();
        let s: f32 = (0..8).map(|j| g[(i, j)]).sum();
        assert_eq!(nz, 2, "в строке {i} должно быть ровно top_k = 2 ненулевых веса");
        assert!((s - 1.0).abs() < 1e-5, "веса выбранных экспертов перенормированы до 1, сумма {s}");
    }
    let (y, aux) = moe.forward(&x);
    assert_eq!(y.shape(), (10, 6));
    assert_eq!(aux.shape(), (1, 1));
}

#[test]
fn moe_aux_loss_is_one_when_balanced() {
    // aux = E · Σ fᵢ·Pᵢ. Если роутер выдаёт одинаковые вероятности (нулевые веса роутера),
    // то Pᵢ = 1/E, Σ fᵢ = 1 → aux = 1 — это минимум. Обнуляем параметры роутера:
    let mut r = Rng::new(10);
    let moe = MoE::new(4, 4, 2, 8, &mut r);
    let p = moe.parameters();
    for t in &p[..2] {
        let (a, b) = t.shape();
        t.set_value(Matrix::zeros(a, b)); // ожидаем: parameters() начинается с [router.weight, router.bias]
    }
    let (_, aux) = moe.forward(&Tensor::constant(Matrix::randn(6, 4, 1.0, &mut r)));
    assert!((aux.item() - 1.0).abs() < 1e-4, "aux = {}", aux.item());
}

#[test]
fn moe_gradcheck_experts_and_router() {
    let mut r = Rng::new(11);
    let moe = MoE::new(3, 4, 2, 5, &mut r);
    let x = Tensor::constant(Matrix::randn(3, 3, 1.0, &mut r));
    let w = Tensor::constant(Matrix::randn(3, 3, 1.0, &mut r));
    gradcheck("MoE", &moe.parameters(), &|| {
        let (y, aux) = moe.forward(&x);
        y.mul(&w).sum().add(&aux.scale(0.5))
    });
}
