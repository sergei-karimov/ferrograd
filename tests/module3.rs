//! Модуль 3 — тесты для самопроверки.   cargo test --test module3
//!
//! Ожидаемый API (см. PDF модуля 3):
//! 3а. ferrograd::scalar::Value (числа f64)
//!     Value::new(x), data(), grad(), backward()  — backward сам обнуляет градиенты графа
//!     операторы для ссылок: &a + &b, &a - &b, &a * &b, -&a;  методы tanh(), exp(), powf(k), relu()
//! 3б. ferrograd::tensor::Tensor (обёртка над Matrix, клонируется дёшево — это хэндл)
//!     Tensor::param(Matrix) (requires_grad = true), Tensor::constant(Matrix), Tensor::scalar(f32)
//!     value() -> Matrix, set_value(Matrix), grad() -> Option<Matrix> (у параметров),
//!     shape(), item() -> f32 (для 1×1), zero_grad(), detach(), requires_grad()
//!     backward() — только из тензора 1×1; градиенты параметров НАКАПЛИВАЮТСЯ (+=), пока не вызван zero_grad
//!     операции: matmul, add, sub, mul, div (правый операнд той же формы, 1×cols, rows×1 или 1×1),
//!               relu, sigmoid, tanh, exp, log, sqrt, neg, scale(k), transpose,
//!               sum() -> 1×1, mean() -> 1×1, sum_rows() -> 1×cols, sum_cols() -> rows×1

use ferrograd::layers::{Dense, Layer};
use ferrograd::matrix::Matrix;
use ferrograd::rng::Rng;
use ferrograd::scalar::Value;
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

// ═════════════ 3а: скаляры ═════════════

fn near(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() < tol
}

#[test]
fn scalar_forward_values() {
    let a = Value::new(2.0);
    let b = Value::new(-3.0);
    assert_eq!((&a + &b).data(), -1.0);
    assert_eq!((&a - &b).data(), 5.0);
    assert_eq!((&a * &b).data(), -6.0);
    assert_eq!((-&a).data(), -2.0);
    assert!(near(a.powf(3.0).data(), 8.0, 1e-12));
    assert!(near(a.exp().data(), 2.0f64.exp(), 1e-12));
    assert_eq!(b.relu().data(), 0.0);
}

#[test]
fn scalar_neuron_example() {
    // f = tanh(a·b + c), a=2, b=−3, c=10 → a·b+c = 4
    let (a, b, c) = (Value::new(2.0), Value::new(-3.0), Value::new(10.0));
    let ab = &a * &b;
    let s = &ab + &c;
    let f = s.tanh();
    f.backward();
    assert!(near(f.data(), 0.999329, 1e-6), "f = {}", f.data());
    assert!(near(a.grad(), -0.004023, 1e-5), "df/da = {}", a.grad());
    assert!(near(b.grad(), 0.002682, 1e-5), "df/db = {}", b.grad());
    assert!(near(c.grad(), 0.001341, 1e-5), "df/dc = {}", c.grad());
}

#[test]
fn scalar_reused_node_accumulates() {
    // y = x·x + x → dy/dx = 2x + 1 = 7 при x = 3.   Ловит «=» вместо «+=».
    let x = Value::new(3.0);
    let xx = &x * &x;
    let y = &xx + &x;
    y.backward();
    assert!(near(x.grad(), 7.0, 1e-12), "dy/dx = {}", x.grad());
}

#[test]
fn scalar_topological_order() {
    // y = (x + x)·x = 2x² → dy/dx = 4x = 8 при x = 2.   Ловит неправильный порядок обхода.
    let x = Value::new(2.0);
    let s = &x + &x;
    let y = &s * &x;
    y.backward();
    assert!(near(x.grad(), 8.0, 1e-12), "dy/dx = {}", x.grad());
}

#[test]
fn scalar_diamond_graph() {
    // a → b = a², c = 3a → d = b·c = 3a³ → dd/da = 9a² = 36 при a = 2
    let a = Value::new(2.0);
    let b = a.powf(2.0);
    let three = Value::new(3.0);
    let c = &three * &a;
    let d = &b * &c;
    d.backward();
    assert!(near(a.grad(), 36.0, 1e-9), "dd/da = {}", a.grad());
}

#[test]
fn scalar_backward_twice_is_stable() {
    // повторный backward() того же графа даёт те же градиенты (он сам обнуляет их)
    let x = Value::new(1.5);
    let y = x.tanh();
    y.backward();
    let g1 = x.grad();
    y.backward();
    assert!(near(x.grad(), g1, 1e-12), "{} vs {}", x.grad(), g1);
}

#[test]
fn scalar_long_chain_no_stack_overflow() {
    // 3 000 последовательных сложений. Рекурсивный DFS может переполнить стек —
    // если упало со stack overflow, перепиши обход на явный стек (Vec).
    let x = Value::new(1.0);
    let mut acc = Value::new(0.0);
    for _ in 0..3_000 {
        acc = &acc + &x;
    }
    acc.backward();
    assert!(near(x.grad(), 3_000.0, 1e-6));
}

// ═════════════ 3б: тензоры ═════════════

fn check(name: &str, a: f32, n: f32) {
    let tol = 2e-3 + 2e-2 * a.abs().max(n.abs());
    assert!((a - n).abs() <= tol, "{name}: аналитический {a} vs численный {n}");
}

/// Сравнивает градиенты всех параметров с конечными разностями для функции loss = f() (1×1).
fn gradcheck(name: &str, params: &[Tensor], f: &dyn Fn() -> Tensor) {
    for p in params {
        p.zero_grad();
    }
    let loss = f();
    assert_eq!(loss.shape(), (1, 1));
    loss.backward();
    let eps = 1e-2;
    for (k, p) in params.iter().enumerate() {
        let g = p.grad().unwrap_or_else(|| panic!("{name}: у параметра {k} нет градиента"));
        let base = p.value();
        assert_eq!((g.rows(), g.cols()), (base.rows(), base.cols()), "{name}: форма градиента {k}");
        for i in 0..base.data().len() {
            let mut plus = base.clone();
            plus.data_mut()[i] += eps;
            p.set_value(plus);
            let lp = f().item();
            let mut minus = base.clone();
            minus.data_mut()[i] -= eps;
            p.set_value(minus);
            let lm = f().item();
            p.set_value(base.clone());
            check(&format!("{name} param{k}[{i}]"), g.data()[i], (lp - lm) / (2.0 * eps));
        }
    }
}

fn rand(rng: &mut Rng, r: usize, c: usize) -> Matrix {
    Matrix::randn(r, c, 1.0, rng)
}
fn positive(rng: &mut Rng, r: usize, c: usize) -> Matrix {
    Matrix::randn(r, c, 0.3, rng).map(|v| v.abs() + 0.5)
}
fn away_from_zero(m: Matrix) -> Matrix {
    m.map(|v| if v.abs() < 0.1 { v + 0.2_f32.copysign(v) } else { v })
}

#[test]
fn tensor_basics() {
    let p = Tensor::param(Matrix::from_vec(1, 2, vec![1., 2.]));
    let c = Tensor::constant(Matrix::from_vec(1, 2, vec![3., 4.]));
    assert!(p.requires_grad() && !c.requires_grad());
    assert_eq!(p.shape(), (1, 2));
    assert_eq!(p.add(&c).value().data(), &[4., 6.]);
    assert!(p.grad().is_none(), "до backward градиента нет");
    assert_eq!(Tensor::scalar(2.5).item(), 2.5);
}

#[test]
fn tensor_handle_is_shared() {
    // clone() — это ещё одна ссылка на тот же узел, а не копия данных
    let p = Tensor::param(Matrix::zeros(1, 1));
    let q = p.clone();
    q.set_value(Matrix::from_vec(1, 1, vec![5.0]));
    assert_eq!(p.item(), 5.0);
}

#[test]
fn grad_matmul() {
    let mut r = Rng::new(1);
    let a = Tensor::param(rand(&mut r, 3, 4));
    let b = Tensor::param(rand(&mut r, 4, 2));
    let w = Tensor::constant(rand(&mut r, 3, 2));
    gradcheck("matmul", &[a.clone(), b.clone()], &|| a.matmul(&b).mul(&w).sum());
}

#[test]
fn grad_elementwise_same_shape() {
    let mut r = Rng::new(2);
    let a = Tensor::param(rand(&mut r, 2, 3));
    let b = Tensor::param(positive(&mut r, 2, 3));
    let w = Tensor::constant(rand(&mut r, 2, 3));
    gradcheck("add", &[a.clone(), b.clone()], &|| a.add(&b).mul(&w).sum());
    gradcheck("sub", &[a.clone(), b.clone()], &|| a.sub(&b).mul(&w).sum());
    gradcheck("mul", &[a.clone(), b.clone()], &|| a.mul(&b).mul(&w).sum());
    gradcheck("div", &[a.clone(), b.clone()], &|| a.div(&b).mul(&w).sum());
}

#[test]
fn grad_broadcast_row_col_scalar() {
    // правый операнд 1×cols (bias), rows×1 (по строкам) и 1×1: градиент суммируется по «размноженной» оси
    let mut r = Rng::new(3);
    let a = Tensor::param(rand(&mut r, 3, 4));
    let row = Tensor::param(positive(&mut r, 1, 4));
    let col = Tensor::param(positive(&mut r, 3, 1));
    let s = Tensor::param(positive(&mut r, 1, 1));
    let w = Tensor::constant(rand(&mut r, 3, 4));
    assert_eq!(a.add(&row).shape(), (3, 4));
    gradcheck("add row", &[a.clone(), row.clone()], &|| a.add(&row).mul(&w).sum());
    gradcheck("mul col", &[a.clone(), col.clone()], &|| a.mul(&col).mul(&w).sum());
    gradcheck("div col", &[a.clone(), col.clone()], &|| a.div(&col).mul(&w).sum());
    gradcheck("sub scalar", &[a.clone(), s.clone()], &|| a.sub(&s).mul(&w).sum());
}

#[test]
fn grad_unary() {
    let mut r = Rng::new(4);
    let x = Tensor::param(away_from_zero(rand(&mut r, 2, 3)));
    let pos = Tensor::param(positive(&mut r, 2, 3));
    let w = Tensor::constant(rand(&mut r, 2, 3));
    gradcheck("relu", &[x.clone()], &|| x.relu().mul(&w).sum());
    gradcheck("sigmoid", &[x.clone()], &|| x.sigmoid().mul(&w).sum());
    gradcheck("tanh", &[x.clone()], &|| x.tanh().mul(&w).sum());
    gradcheck("exp", &[x.clone()], &|| x.exp().mul(&w).sum());
    gradcheck("neg", &[x.clone()], &|| x.neg().mul(&w).sum());
    gradcheck("scale", &[x.clone()], &|| x.scale(-3.0).mul(&w).sum());
    gradcheck("log", &[pos.clone()], &|| pos.log().mul(&w).sum());
    gradcheck("sqrt", &[pos.clone()], &|| pos.sqrt().mul(&w).sum());
}

#[test]
fn grad_reductions_and_transpose() {
    let mut r = Rng::new(5);
    let x = Tensor::param(rand(&mut r, 3, 4));
    let wr = Tensor::constant(rand(&mut r, 1, 4));
    let wc = Tensor::constant(rand(&mut r, 3, 1));
    let wt = Tensor::constant(rand(&mut r, 4, 3));
    assert_eq!(x.sum_rows().shape(), (1, 4));
    assert_eq!(x.sum_cols().shape(), (3, 1));
    gradcheck("sum", &[x.clone()], &|| x.sum());
    gradcheck("mean", &[x.clone()], &|| x.mean().scale(7.0));
    gradcheck("sum_rows", &[x.clone()], &|| x.sum_rows().mul(&wr).sum());
    gradcheck("sum_cols", &[x.clone()], &|| x.sum_cols().mul(&wc).sum());
    gradcheck("transpose", &[x.clone()], &|| x.transpose().mul(&wt).sum());
}

#[test]
fn reused_tensor_accumulates() {
    // y = Σ(x·x + x) → dy/dx = 2x + 1
    let x = Tensor::param(Matrix::from_vec(1, 3, vec![1., 2., 3.]));
    x.mul(&x).add(&x).sum().backward();
    assert_eq!(x.grad().unwrap().data(), &[3., 5., 7.]);
}

#[test]
fn grads_accumulate_until_zero_grad() {
    let x = Tensor::param(Matrix::from_vec(1, 2, vec![1., 2.]));
    x.scale(3.0).sum().backward();
    x.scale(3.0).sum().backward();
    assert_eq!(x.grad().unwrap().data(), &[6., 6.], "два backward → градиенты складываются");
    x.zero_grad();
    x.scale(3.0).sum().backward();
    assert_eq!(x.grad().unwrap().data(), &[3., 3.]);
}

#[test]
fn constants_get_no_grad() {
    let x = Tensor::param(Matrix::from_vec(1, 1, vec![2.0]));
    let c = Tensor::constant(Matrix::from_vec(1, 1, vec![5.0]));
    x.mul(&c).sum().backward();
    assert!(c.grad().is_none(), "константа не должна получать градиент");
    assert_eq!(x.grad().unwrap().data(), &[5.0]);
}

#[test]
fn detach_stops_gradient() {
    let x = Tensor::param(Matrix::from_vec(1, 1, vec![3.0]));
    // y = x · detach(x) → dy/dx = detach(x) = 3, а не 2x = 6
    x.mul(&x.detach()).sum().backward();
    assert_eq!(x.grad().unwrap().data(), &[3.0]);
}

#[test]
fn backward_requires_scalar() {
    assert_panics(|| {
        Tensor::param(Matrix::zeros(2, 2)).backward();
    });
}

#[test]
fn matches_manual_dense_from_module2() {
    // Tensor-версия слоя и ручной Dense из модуля 2 должны дать одинаковые dW и db
    let mut rng = Rng::new(6);
    let mut dense = Dense::new(3, 2, &mut rng);
    let x = Matrix::randn(4, 3, 1.0, &mut rng);
    let r = Matrix::randn(4, 2, 1.0, &mut rng);
    dense.forward(&x);
    dense.backward(&r);

    let w = Tensor::param(dense.w.clone());
    let b = Tensor::param(dense.b.clone());
    Tensor::constant(x).matmul(&w).add(&b).mul(&Tensor::constant(r)).sum().backward();
    for (a, m) in w.grad().unwrap().data().iter().zip(dense.dw.data()) {
        assert!((a - m).abs() < 1e-4, "dW: {a} vs {m}");
    }
    for (a, m) in b.grad().unwrap().data().iter().zip(dense.db.data()) {
        assert!((a - m).abs() < 1e-4, "db: {a} vs {m}");
    }
}

#[test]
fn long_chain_no_stack_overflow() {
    // ~3000 узлов подряд — примерно столько даёт LSTM на 128 шагах.
    // Рекурсивный обход графа здесь уже может упасть: делай обход на явном стеке (Vec).
    let x = Tensor::param(Matrix::from_vec(1, 1, vec![1.0]));
    let mut acc = Tensor::scalar(0.0);
    for _ in 0..3_000 {
        acc = acc.add(&x);
    }
    acc.backward();
    assert_eq!(x.grad().unwrap().data(), &[3_000.0]);
}

/// Задача со звёздочкой: граф глубиной 200 000. Даже с итеративным backward программа упадёт
/// при УНИЧТОЖЕНИИ графа: Drop для Rc-цепочки рекурсивен. Лечится своим `impl Drop`, который
/// забирает родителей узла в Vec и разбирает цепочку циклом.
///     cargo test --test module3 -- --ignored
#[test]
#[ignore]
fn star_very_deep_graph_drops_cleanly() {
    let x = Tensor::param(Matrix::from_vec(1, 1, vec![1.0]));
    let mut acc = Tensor::scalar(0.0);
    for _ in 0..200_000 {
        acc = acc.add(&x);
    }
    acc.backward();
    assert_eq!(x.grad().unwrap().data(), &[200_000.0]);
}
