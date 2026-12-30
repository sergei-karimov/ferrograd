//! Модуль 7 — тесты для самопроверки.   cargo test --release --test module7
//!
//! Ожидаемый API (см. PDF модуля 7), ferrograd::backend:
//!   enum Unary { Neg, Exp, Log, Tanh, Sigmoid, Relu, Sqrt }
//!   trait Backend {
//!       type Storage: Clone;
//!       fn from_vec(rows, cols, Vec<f32>) -> Storage;   fn to_vec(&Storage) -> Vec<f32>;
//!       fn shape(&Storage) -> (usize, usize);
//!       fn matmul(a, b); fn transpose(a);
//!       fn add(a, b); fn sub(a, b); fn mul(a, b); fn div(a, b);   // b: та же форма, 1×cols, rows×1 или 1×1
//!       fn scale(a, k: f32); fn unary(Unary, a);
//!       fn sum_rows(a) -> 1×cols;  fn sum_cols(a) -> rows×1;
//!   }
//!   struct CpuBackend — реализация на твоей Matrix.
//!
//! Каждый бэкенд проверяется против НАИВНОЙ реализации прямо в этом файле (простые циклы по Vec).
//! Когда напишешь GPU-бэкенд, раскомментируй строку в самом низу и запусти:
//!     cargo test --release --features gpu --test module7

use ferrograd::backend::{Backend, CpuBackend, Unary};
use ferrograd::rng::Rng;

/// Наивная «эталонная» матрица: (rows, cols, data)
type M = (usize, usize, Vec<f32>);

fn rand_m(r: &mut Rng, rows: usize, cols: usize) -> M {
    (rows, cols, (0..rows * cols).map(|_| r.normal()).collect())
}
fn positive(r: &mut Rng, rows: usize, cols: usize) -> M {
    let (a, b, d) = rand_m(r, rows, cols);
    (a, b, d.into_iter().map(|v| v.abs() + 0.5).collect())
}
fn at(m: &M, i: usize, j: usize) -> f32 {
    // с бродкастом: строка/столбец/скаляр
    let (r, c, d) = m;
    d[(if *r == 1 { 0 } else { i }) * c + if *c == 1 { 0 } else { j }]
}
fn naive_matmul(a: &M, b: &M) -> M {
    let mut out = vec![0.0; a.0 * b.1];
    for i in 0..a.0 {
        for j in 0..b.1 {
            for p in 0..a.1 {
                out[i * b.1 + j] += a.2[i * a.1 + p] * b.2[p * b.1 + j];
            }
        }
    }
    (a.0, b.1, out)
}
fn naive_bin(a: &M, b: &M, f: fn(f32, f32) -> f32) -> M {
    let mut out = vec![0.0; a.0 * a.1];
    for i in 0..a.0 {
        for j in 0..a.1 {
            out[i * a.1 + j] = f(at(a, i, j), at(b, i, j));
        }
    }
    (a.0, a.1, out)
}

pub fn assert_close(name: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{name}: длина");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol * (1.0 + w.abs()), "{name}[{i}]: {g} vs {w}");
    }
}

macro_rules! conformance {
    ($modname:ident, $B:ty) => {
        mod $modname {
            use super::*;
            type B = $B;
            fn up(m: &M) -> <B as Backend>::Storage {
                B::from_vec(m.0, m.1, m.2.clone())
            }

            #[test]
            fn roundtrip_and_shape() {
                let m = (2, 3, vec![1., 2., 3., 4., 5., 6.]);
                let s = up(&m);
                assert_eq!(B::shape(&s), (2, 3));
                assert_eq!(B::to_vec(&s), m.2);
            }

            #[test]
            fn matmul_many_sizes() {
                // в том числе «неудобные» размеры, не кратные размеру тайла на GPU
                let mut r = Rng::new(1);
                for &(m, k, n) in &[(1, 1, 1), (2, 3, 4), (7, 5, 3), (16, 16, 16), (33, 17, 65), (64, 128, 32)] {
                    let (a, b) = (rand_m(&mut r, m, k), rand_m(&mut r, k, n));
                    let c = B::matmul(&up(&a), &up(&b));
                    assert_eq!(B::shape(&c), (m, n));
                    assert_close(&format!("matmul {m}x{k}x{n}"), &B::to_vec(&c), &naive_matmul(&a, &b).2, 1e-4);
                }
            }

            #[test]
            fn transpose_works() {
                let a = (2, 3, vec![1., 2., 3., 4., 5., 6.]);
                let t = B::transpose(&up(&a));
                assert_eq!(B::shape(&t), (3, 2));
                assert_eq!(B::to_vec(&t), vec![1., 4., 2., 5., 3., 6.]);
            }

            #[test]
            fn binary_ops_with_broadcast() {
                let mut r = Rng::new(2);
                let a = rand_m(&mut r, 5, 4);
                for b in [positive(&mut r, 5, 4), positive(&mut r, 1, 4), positive(&mut r, 5, 1), positive(&mut r, 1, 1)] {
                    let tag = format!("{}x{}", b.0, b.1);
                    assert_close(&format!("add {tag}"), &B::to_vec(&B::add(&up(&a), &up(&b))), &naive_bin(&a, &b, |x, y| x + y).2, 1e-5);
                    assert_close(&format!("sub {tag}"), &B::to_vec(&B::sub(&up(&a), &up(&b))), &naive_bin(&a, &b, |x, y| x - y).2, 1e-5);
                    assert_close(&format!("mul {tag}"), &B::to_vec(&B::mul(&up(&a), &up(&b))), &naive_bin(&a, &b, |x, y| x * y).2, 1e-5);
                    assert_close(&format!("div {tag}"), &B::to_vec(&B::div(&up(&a), &up(&b))), &naive_bin(&a, &b, |x, y| x / y).2, 1e-5);
                }
            }

            #[test]
            fn unary_ops() {
                let mut r = Rng::new(3);
                let a = rand_m(&mut r, 3, 7);
                let p = positive(&mut r, 3, 7);
                let cases: [(Unary, &M, fn(f32) -> f32); 7] = [
                    (Unary::Neg, &a, |x| -x),
                    (Unary::Exp, &a, |x| x.exp()),
                    (Unary::Tanh, &a, |x| x.tanh()),
                    (Unary::Sigmoid, &a, |x| 1.0 / (1.0 + (-x).exp())),
                    (Unary::Relu, &a, |x| x.max(0.0)),
                    (Unary::Log, &p, |x| x.ln()),
                    (Unary::Sqrt, &p, |x| x.sqrt()),
                ];
                for (op, m, f) in cases {
                    let want: Vec<f32> = m.2.iter().map(|&x| f(x)).collect();
                    assert_close(&format!("{op:?}"), &B::to_vec(&B::unary(op, &up(m))), &want, 1e-5);
                }
                let s = B::scale(&up(&a), -2.5);
                assert_close("scale", &B::to_vec(&s), &a.2.iter().map(|x| x * -2.5).collect::<Vec<_>>(), 1e-6);
            }

            #[test]
            fn reductions() {
                let a = (2, 3, vec![1., 2., 3., 4., 5., 6.]);
                let sr = B::sum_rows(&up(&a));
                assert_eq!(B::shape(&sr), (1, 3));
                assert_close("sum_rows", &B::to_vec(&sr), &[5., 7., 9.], 1e-6);
                let sc = B::sum_cols(&up(&a));
                assert_eq!(B::shape(&sc), (2, 1));
                assert_close("sum_cols", &B::to_vec(&sc), &[6., 15.], 1e-6);
                // большая редукция: ошибки накопления в f32 не должны быть огромными
                let big = (1000, 1, vec![0.1; 1000]);
                assert_close("sum 1000×0.1", &B::to_vec(&B::sum_rows(&up(&big))), &[100.0], 1e-3);
            }

            #[test]
            fn inputs_are_not_modified() {
                let a = up(&(1, 2, vec![1., 2.]));
                let b = up(&(1, 2, vec![3., 4.]));
                let _ = B::add(&a, &b);
                let _ = B::unary(Unary::Exp, &a);
                assert_eq!(B::to_vec(&a), vec![1., 2.]);
            }

            /// Таблица скорости: cargo test --release --test module7 -- --ignored --nocapture
            #[test]
            #[ignore]
            fn bench_matmul() {
                let mut r = Rng::new(9);
                for n in [64usize, 256, 512, 1024] {
                    let (a, b) = (up(&rand_m(&mut r, n, n)), up(&rand_m(&mut r, n, n)));
                    let _ = B::to_vec(&B::matmul(&a, &b)); // прогрев
                    let t = std::time::Instant::now();
                    let reps = 5;
                    for _ in 0..reps {
                        let _ = B::to_vec(&B::matmul(&a, &b)); // to_vec — чтобы дождаться GPU
                    }
                    let s = t.elapsed().as_secs_f64() / reps as f64;
                    println!("{:>6} n = {n:>4}: {:8.2} мс, {:7.2} GFLOP/s", stringify!($modname), s * 1e3, 2.0 * (n as f64).powi(3) / s / 1e9);
                }
            }
        }
    };
}

conformance!(cpu, CpuBackend);
// #[cfg(feature = "gpu")]
// conformance!(gpu, ferrograd::backend::GpuBackend);
