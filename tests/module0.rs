//! Модуль 0 — тесты для самопроверки.
//! Положи этот файл в `tests/module0.rs` своего крейта `ferrograd` и запусти:
//!     cargo test --test module0
//!
//! Ожидаемый API (см. PDF модуля 0):
//!   ferrograd::rng::Rng      — new, next_u64, uniform, normal, below
//!   ferrograd::matrix::Matrix — zeros, from_vec, randn, rows, cols, data, m[(r, c)],
//!                            matmul, transpose, map, add, sub, mul_elem, scale,
//!                            add_row_broadcast, sum_rows, sum

use ferrograd::matrix::Matrix;
use ferrograd::rng::Rng;

/// Как #[should_panic], но паника заглушки todo!() НЕ засчитывается:
/// тест пройдёт, только если твой код сам отказался работать с неверными данными.
fn assert_panics(f: impl FnOnce() + std::panic::UnwindSafe) {
    match std::panic::catch_unwind(f) {
        Ok(()) => panic!("ожидалась паника на неверных данных, но код отработал без ошибки"),
        Err(e) => {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            assert!(
                !msg.contains("not yet implemented") && !msg.contains("not implemented"),
                "это ещё заглушка todo!(): {msg}"
            );
        }
    }
}

fn close(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

fn assert_mat_close(a: &Matrix, b: &Matrix, tol: f32) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()), "разные формы");
    for (i, (x, y)) in a.data().iter().zip(b.data()).enumerate() {
        assert!(close(*x, *y, tol), "элемент {i}: {x} != {y}");
    }
}

// ───────────── Rng ─────────────

#[test]
fn rng_xorshift_exact_sequence() {
    // xorshift64: x ^= x << 13; x ^= x >> 7; x ^= x << 17; — начиная с state = seed
    let mut r = Rng::new(42);
    assert_eq!(r.next_u64(), 45454805674);
    assert_eq!(r.next_u64(), 11532217803599905471);
    assert_eq!(r.next_u64(), 10021416941527320954);
}

#[test]
fn rng_seed_zero_is_not_stuck() {
    // из нуля xorshift вечно выдаёт ноль — seed 0 нужно заменить ненулевой константой
    let mut r = Rng::new(0);
    let a = r.next_u64();
    let b = r.next_u64();
    assert!(a != 0 && b != 0 && a != b);
}

#[test]
fn rng_same_seed_same_numbers() {
    let mut a = Rng::new(7);
    let mut b = Rng::new(7);
    for _ in 0..100 {
        assert_eq!(a.next_u64(), b.next_u64());
    }
}

#[test]
fn rng_uniform_in_range_and_mean() {
    let mut r = Rng::new(1);
    let n = 20_000;
    let mut sum = 0.0;
    for _ in 0..n {
        let x = r.uniform(-2.0, 3.0);
        assert!((-2.0..3.0).contains(&x), "uniform вне диапазона: {x}");
        sum += x as f64;
    }
    let mean = sum / n as f64;
    assert!(
        (mean - 0.5).abs() < 0.05,
        "среднее uniform(-2,3) = {mean}, ожидали ≈ 0.5"
    );
}

#[test]
fn rng_normal_mean_and_std() {
    let mut r = Rng::new(123);
    let n = 20_000;
    let xs: Vec<f64> = (0..n).map(|_| r.normal() as f64).collect();
    let mean = xs.iter().sum::<f64>() / n as f64;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    assert!(mean.abs() < 0.05, "среднее normal = {mean}");
    assert!(
        (var.sqrt() - 1.0).abs() < 0.05,
        "std normal = {}",
        var.sqrt()
    );
    assert!(
        xs.iter().all(|x| x.is_finite()),
        "normal вернул NaN/inf (log(0)?)"
    );
}

#[test]
fn rng_below_covers_all_values() {
    let mut r = Rng::new(5);
    let mut seen = [0usize; 6];
    for _ in 0..6000 {
        let k = r.below(6);
        assert!(k < 6);
        seen[k] += 1;
    }
    assert!(
        seen.iter().all(|&c| c > 800),
        "below(6) неравномерен: {seen:?}"
    );
}

// ───────────── Matrix: создание и индексы ─────────────

#[test]
fn zeros_and_shape() {
    let m = Matrix::zeros(2, 3);
    assert_eq!((m.rows(), m.cols()), (2, 3));
    assert_eq!(m.data(), &[0.0; 6]);
}

#[test]
fn row_major_layout() {
    // элемент (r, c) лежит по индексу r * cols + c
    let m = Matrix::from_vec(2, 3, vec![1., 2., 3., 4., 5., 6.]);
    assert_eq!(m[(0, 0)], 1.0);
    assert_eq!(m[(0, 2)], 3.0);
    assert_eq!(m[(1, 0)], 4.0);
    assert_eq!(m[(1, 2)], 6.0);
}

#[test]
fn index_mut_writes() {
    let mut m = Matrix::zeros(2, 2);
    m[(1, 0)] = 7.0;
    assert_eq!(m.data(), &[0., 0., 7., 0.]);
}

#[test]
fn from_vec_wrong_length_panics() {
    assert_panics(|| {
        let _ = Matrix::from_vec(2, 2, vec![1., 2., 3.]);
    });
}

#[test]
fn index_out_of_bounds_panics() {
    assert_panics(|| {
        let m = Matrix::zeros(2, 2);
        let _ = m[(0, 2)]; // (0, 2) не существует, хотя 0*2+2 = 2 < 4 — проверяй r и c по отдельности!
    });
}

#[test]
fn randn_has_requested_std() {
    let mut r = Rng::new(9);
    let m = Matrix::randn(100, 100, 0.5, &mut r);
    let n = m.data().len() as f32;
    let mean = m.data().iter().sum::<f32>() / n;
    let std = (m.data().iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n).sqrt();
    assert!(
        mean.abs() < 0.02 && (std - 0.5).abs() < 0.02,
        "mean {mean}, std {std}"
    );
}

// ───────────── Matrix: операции ─────────────

#[test]
fn matmul_2x2() {
    let a = Matrix::from_vec(2, 2, vec![1., 2., 3., 4.]);
    let b = Matrix::from_vec(2, 2, vec![5., 6., 7., 8.]);
    assert_mat_close(
        &a.matmul(&b),
        &Matrix::from_vec(2, 2, vec![19., 22., 43., 50.]),
        1e-6,
    );
}

#[test]
fn matmul_rectangular() {
    let a = Matrix::from_vec(2, 3, vec![1., 0., 2., -1., 3., 1.]);
    let b = Matrix::from_vec(3, 1, vec![3., 2., 1.]);
    let c = a.matmul(&b);
    assert_eq!((c.rows(), c.cols()), (2, 1));
    assert_mat_close(&c, &Matrix::from_vec(2, 1, vec![5., 4.]), 1e-6);
}

#[test]
fn matmul_shape_mismatch_panics() {
    assert_panics(|| {
        let a = Matrix::zeros(2, 3);
        let b = Matrix::zeros(2, 3);
        let _ = a.matmul(&b);
    });
}

#[test]
fn transpose_shape_and_values() {
    let m = Matrix::from_vec(2, 3, vec![1., 2., 3., 4., 5., 6.]);
    let t = m.transpose();
    assert_eq!((t.rows(), t.cols()), (3, 2));
    assert_mat_close(
        &t,
        &Matrix::from_vec(3, 2, vec![1., 4., 2., 5., 3., 6.]),
        0.0,
    );
    assert_mat_close(&t.transpose(), &m, 0.0);
}

#[test]
fn transpose_of_product() {
    // (AB)ᵀ = BᵀAᵀ
    let mut r = Rng::new(3);
    let a = Matrix::randn(3, 4, 1.0, &mut r);
    let b = Matrix::randn(4, 5, 1.0, &mut r);
    assert_mat_close(
        &a.matmul(&b).transpose(),
        &b.transpose().matmul(&a.transpose()),
        1e-5,
    );
}

#[test]
fn matmul_identity() {
    let mut r = Rng::new(4);
    let a = Matrix::randn(4, 4, 1.0, &mut r);
    let mut id = Matrix::zeros(4, 4);
    for i in 0..4 {
        id[(i, i)] = 1.0;
    }
    assert_mat_close(&a.matmul(&id), &a, 1e-6);
    assert_mat_close(&id.matmul(&a), &a, 1e-6);
}

#[test]
fn elementwise_ops() {
    let a = Matrix::from_vec(1, 3, vec![1., 2., 3.]);
    let b = Matrix::from_vec(1, 3, vec![4., 5., 6.]);
    assert_eq!(a.add(&b).data(), &[5., 7., 9.]);
    assert_eq!(b.sub(&a).data(), &[3., 3., 3.]);
    assert_eq!(a.mul_elem(&b).data(), &[4., 10., 18.]);
    assert_eq!(a.scale(2.0).data(), &[2., 4., 6.]);
    assert_eq!(a.map(|x| x * x).data(), &[1., 4., 9.]);
}

#[test]
fn add_shape_mismatch_panics() {
    assert_panics(|| {
        let _ = Matrix::zeros(2, 2).add(&Matrix::zeros(1, 2));
    });
}

#[test]
fn add_row_broadcast_adds_to_every_row() {
    let m = Matrix::from_vec(2, 2, vec![1., 2., 3., 4.]);
    let b = Matrix::from_vec(1, 2, vec![10., 20.]);
    assert_eq!(m.add_row_broadcast(&b).data(), &[11., 22., 13., 24.]);
}

#[test]
fn sum_rows_and_sum() {
    let m = Matrix::from_vec(3, 2, vec![1., 2., 3., 4., 5., 6.]);
    let s = m.sum_rows();
    assert_eq!((s.rows(), s.cols()), (1, 2));
    assert_eq!(s.data(), &[9., 12.]);
    assert_eq!(m.sum(), 21.0);
}

#[test]
fn ops_do_not_modify_inputs() {
    // все операции возвращают новую матрицу и не трогают исходные
    let a = Matrix::from_vec(1, 2, vec![1., 2.]);
    let b = Matrix::from_vec(1, 2, vec![3., 4.]);
    let _ = a.add(&b);
    let _ = a.scale(10.0);
    let _ = a.transpose();
    assert_eq!(a.data(), &[1., 2.]);
    assert_eq!(b.data(), &[3., 4.]);
}

#[test]
fn display_prints_something() {
    let m = Matrix::from_vec(2, 2, vec![1., 2., 3., 4.]);
    let s = format!("{m}");
    assert!(
        s.contains('1') && s.contains('4') && s.lines().count() >= 2,
        "Display:\n{s}"
    );
}

/// Бенчмарк, а не проверка. Запусти: cargo test --release --test module0 -- --ignored --nocapture
#[test]
#[ignore]
fn bench_matmul_512() {
    let mut r = Rng::new(1);
    let a = Matrix::randn(512, 512, 1.0, &mut r);
    let b = Matrix::randn(512, 512, 1.0, &mut r);
    let t = std::time::Instant::now();
    let c = a.matmul(&b);
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let gflops = 2.0 * 512f64.powi(3) / (ms / 1000.0) / 1e9;
    println!(
        "matmul 512×512: {ms:.1} мс ({gflops:.2} GFLOP/s), c[0,0] = {}",
        c[(0, 0)]
    );
}
