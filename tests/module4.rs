//! Модуль 4 — тесты для самопроверки.   cargo test --test module4
//! (тяжёлые тесты:  cargo test --release --test module4 -- --ignored)
//!
//! Ожидаемый API (см. PDF модуля 4):
//!   ferrograd::nn:    trait Module { forward(&self, &Tensor) -> Tensor; parameters(&self) -> Vec<Tensor> }
//!                  Linear::new(in, out, &mut Rng) с pub weight (in×out), pub bias (1×out);
//!                  Relu, Tanh, Sigmoid (unit-структуры); Sequential::new(Vec<Box<dyn Module>>)
//!   ferrograd::loss:  cross_entropy(&Tensor logits N×C, &[usize]) -> Tensor 1×1 (среднее по батчу)
//!                  accuracy(&Matrix logits, &[usize]) -> f32
//!   ferrograd::optim: trait Optimizer { step(&mut self); zero_grad(&mut self) }
//!                  Sgd::new(params, lr, momentum)  — v = μ·v + g;  w −= lr·v
//!                  Adam::new(params, lr)           — β1 = 0.9, β2 = 0.999, ε = 1e-8, с поправкой смещения
//!   ferrograd::data:  mnist::load_images(path) -> Result<Matrix, Box<dyn Error>>  (N × rows·cols, пиксели / 255)
//!                  mnist::load_labels(path) -> Result<Vec<u8>, Box<dyn Error>>
//!                  shuffled_indices(n, &mut Rng) -> Vec<usize>
//!   ferrograd::io:    save_params(path, &[Tensor]) -> io::Result<()>, load_params(path, &[Tensor]) -> io::Result<()>

use ferrograd::data::{mnist, shuffled_indices};
use ferrograd::io::{load_params, save_params};
use ferrograd::loss::{accuracy, cross_entropy};
use ferrograd::matrix::Matrix;
use ferrograd::nn::{Linear, Module, Relu, Sequential, Sigmoid, Tanh};
use ferrograd::optim::{Adam, Optimizer, Sgd};
use ferrograd::rng::Rng;
use ferrograd::tensor::Tensor;

fn tmp(name: &str) -> String {
    let dir = std::env::temp_dir().join("ferrograd_tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name).to_string_lossy().into_owned()
}

// ───────────── cross-entropy ─────────────

#[test]
fn cross_entropy_known_value_and_grad() {
    // logits [1, 2, 3], класс 2: p = softmax = [0.0900, 0.2447, 0.6652], L = −ln 0.6652 = 0.4076
    let z = Tensor::param(Matrix::from_vec(1, 3, vec![1., 2., 3.]));
    let l = cross_entropy(&z, &[2]);
    assert!((l.item() - 0.407606).abs() < 1e-4, "loss = {}", l.item());
    l.backward();
    let g = z.grad().unwrap();
    let want = [0.090031, 0.244728, -0.334759]; // p − one_hot
    for (a, b) in g.data().iter().zip(want) {
        assert!((a - b).abs() < 1e-4, "grad {:?}", g.data());
    }
}

#[test]
fn cross_entropy_averages_over_batch() {
    // два одинаковых примера: loss тот же, а градиент на каждый пример делится на N = 2
    let z = Tensor::param(Matrix::from_vec(2, 3, vec![1., 2., 3., 1., 2., 3.]));
    let l = cross_entropy(&z, &[2, 2]);
    assert!((l.item() - 0.407606).abs() < 1e-4);
    l.backward();
    assert!((z.grad().unwrap()[(1, 2)] + 0.334759 / 2.0).abs() < 1e-4);
}

#[test]
fn cross_entropy_uniform_is_ln_c() {
    let z = Tensor::constant(Matrix::zeros(5, 10));
    let l = cross_entropy(&z, &[0, 1, 2, 3, 4]);
    assert!((l.item() - 10f32.ln()).abs() < 1e-5, "равные логиты → ln(10) = 2.3026, получили {}", l.item());
}

#[test]
fn cross_entropy_is_numerically_stable() {
    let z = Tensor::param(Matrix::from_vec(2, 3, vec![1000., 0., 0., -1000., 0., 1000.]));
    let l = cross_entropy(&z, &[0, 1]);
    assert!(l.item().is_finite(), "loss = {} — вычитай max перед exp", l.item());
    assert!((l.item() - 500.0).abs() < 1.0, "первый пример ≈ 0, второй ≈ 1000 → среднее ≈ 500");
    l.backward();
    assert!(z.grad().unwrap().data().iter().all(|g| g.is_finite()));
}

#[test]
fn accuracy_counts_argmax() {
    let z = Matrix::from_vec(3, 2, vec![0.1, 0.9, 0.8, 0.2, 0.3, 0.7]);
    assert!((accuracy(&z, &[1, 0, 0]) - 2.0 / 3.0).abs() < 1e-6);
}

// ───────────── модули ─────────────

#[test]
fn linear_shapes_and_params() {
    let mut r = Rng::new(1);
    let lin = Linear::new(5, 3, &mut r);
    assert_eq!(lin.weight.shape(), (5, 3));
    assert_eq!(lin.bias.shape(), (1, 3));
    assert_eq!(lin.parameters().len(), 2);
    assert!(lin.parameters().iter().all(|p| p.requires_grad()));
    let y = lin.forward(&Tensor::constant(Matrix::zeros(4, 5)));
    assert_eq!(y.shape(), (4, 3));
}

#[test]
fn sequential_collects_parameters() {
    let mut r = Rng::new(2);
    let net = Sequential::new(vec![
        Box::new(Linear::new(4, 8, &mut r)),
        Box::new(Relu),
        Box::new(Linear::new(8, 8, &mut r)),
        Box::new(Tanh),
        Box::new(Linear::new(8, 2, &mut r)),
        Box::new(Sigmoid),
    ]);
    assert_eq!(net.parameters().len(), 6);
    let n: usize = net.parameters().iter().map(|p| { let (a, b) = p.shape(); a * b }).sum();
    assert_eq!(n, 4 * 8 + 8 + 8 * 8 + 8 + 8 * 2 + 2);
    assert_eq!(net.forward(&Tensor::constant(Matrix::zeros(3, 4))).shape(), (3, 2));
}

#[test]
fn parameters_share_storage_with_module() {
    // parameters() должен возвращать хэндлы на те же узлы, а не копии — иначе оптимизатор ничего не обучит
    let mut r = Rng::new(3);
    let lin = Linear::new(1, 1, &mut r);
    lin.parameters()[0].set_value(Matrix::from_vec(1, 1, vec![42.0]));
    assert_eq!(lin.weight.item(), 42.0);
}

// ───────────── оптимизаторы ─────────────

fn quad_param(w0: f32) -> (Tensor, impl Fn(&Tensor) -> Tensor) {
    // L = 3w  → dL/dw = 3 на каждом шаге
    (Tensor::param(Matrix::from_vec(1, 1, vec![w0])), |w: &Tensor| w.scale(3.0).sum())
}

#[test]
fn sgd_plain_step() {
    let (w, f) = quad_param(1.0);
    let mut opt = Sgd::new(vec![w.clone()], 0.1, 0.0);
    f(&w).backward();
    opt.step();
    assert!((w.item() - 0.7).abs() < 1e-6, "1 − 0.1·3 = 0.7, получили {}", w.item());
}

#[test]
fn sgd_momentum_two_steps() {
    // v1 = 3 → w = 1 − 0.1·3 = 0.7;  v2 = 0.9·3 + 3 = 5.7 → w = 0.7 − 0.57 = 0.13
    let (w, f) = quad_param(1.0);
    let mut opt = Sgd::new(vec![w.clone()], 0.1, 0.9);
    for _ in 0..2 {
        opt.zero_grad();
        f(&w).backward();
        opt.step();
    }
    assert!((w.item() - 0.13).abs() < 1e-5, "получили {}", w.item());
}

#[test]
fn adam_first_step_is_lr() {
    // на первом шаге m̂ = g, v̂ = g² → шаг ровно lr·sign(g) (ε пренебрежимо мал)
    let (w, f) = quad_param(1.0);
    let mut opt = Adam::new(vec![w.clone()], 0.01);
    f(&w).backward();
    opt.step();
    assert!((w.item() - 0.99).abs() < 1e-5, "получили {} — забыта поправка 1 − βᵗ?", w.item());
}

#[test]
fn adam_two_steps_constant_grad() {
    let (w, f) = quad_param(1.0);
    let mut opt = Adam::new(vec![w.clone()], 0.01);
    for _ in 0..2 {
        opt.zero_grad();
        f(&w).backward();
        opt.step();
    }
    assert!((w.item() - 0.98).abs() < 1e-5, "при постоянном градиенте каждый шаг = lr; получили {}", w.item());
}

#[test]
fn zero_grad_clears() {
    let (w, f) = quad_param(1.0);
    let mut opt = Sgd::new(vec![w.clone()], 0.1, 0.0);
    f(&w).backward();
    opt.zero_grad();
    assert!(w.grad().map_or(true, |g| g.data().iter().all(|&x| x == 0.0)));
}

#[test]
fn can_overfit_tiny_dataset() {
    // если сеть не может заучить 32 примера — где-то баг (самый полезный тест в ML)
    let mut r = Rng::new(4);
    let x = Tensor::constant(Matrix::randn(32, 6, 1.0, &mut r));
    let y: Vec<usize> = (0..32).map(|_| r.below(4)).collect();
    let net = Sequential::new(vec![Box::new(Linear::new(6, 32, &mut r)), Box::new(Relu), Box::new(Linear::new(32, 4, &mut r))]);
    let mut opt = Adam::new(net.parameters(), 0.01);
    let mut loss = 0.0;
    for _ in 0..500 {
        opt.zero_grad();
        let l = cross_entropy(&net.forward(&x), &y);
        loss = l.item();
        l.backward();
        opt.step();
    }
    assert!(loss < 0.05, "loss после 500 шагов = {loss}");
    assert_eq!(accuracy(&net.forward(&x).value(), &y), 1.0);
}

// ───────────── данные и файлы ─────────────

fn write_idx_images(path: &str, n: u32, rows: u32, cols: u32, pixels: &[u8]) {
    let mut b = vec![];
    for v in [2051u32, n, rows, cols] {
        b.extend_from_slice(&v.to_be_bytes());
    }
    b.extend_from_slice(pixels);
    std::fs::write(path, b).unwrap();
}

#[test]
fn mnist_images_parse() {
    let p = tmp("imgs.idx");
    write_idx_images(&p, 2, 2, 3, &[0, 255, 51, 0, 0, 0, 255, 255, 255, 255, 255, 255]);
    let m = mnist::load_images(&p).unwrap();
    assert_eq!((m.rows(), m.cols()), (2, 6), "N × (rows·cols)");
    assert!((m[(0, 1)] - 1.0).abs() < 1e-6 && (m[(0, 2)] - 0.2).abs() < 1e-6, "пиксели / 255");
    assert_eq!(m[(1, 5)], 1.0);
}

#[test]
fn mnist_labels_parse() {
    let p = tmp("labels.idx");
    let mut b = vec![];
    b.extend_from_slice(&2049u32.to_be_bytes());
    b.extend_from_slice(&3u32.to_be_bytes());
    b.extend_from_slice(&[7, 0, 9]);
    std::fs::write(&p, b).unwrap();
    assert_eq!(mnist::load_labels(&p).unwrap(), vec![7, 0, 9]);
}

#[test]
fn mnist_bad_magic_and_short_file_are_errors() {
    let p = tmp("bad.idx");
    write_idx_images(&p, 1, 2, 2, &[0, 0, 0, 0]);
    assert!(mnist::load_labels(&p).is_err(), "magic 2051 — это картинки, не метки");
    let short = tmp("short.idx");
    write_idx_images(&short, 10, 28, 28, &[1, 2, 3]);
    assert!(mnist::load_images(&short).is_err(), "файл короче заявленного — ошибка, а не паника");
    assert!(mnist::load_images(&tmp("nope.idx")).is_err());
}

#[test]
fn shuffled_indices_is_permutation() {
    let mut r = Rng::new(5);
    let v = shuffled_indices(1000, &mut r);
    let mut s = v.clone();
    s.sort();
    assert_eq!(s, (0..1000).collect::<Vec<_>>());
    assert_ne!(v, (0..1000).collect::<Vec<_>>(), "перемешивание ничего не перемешало");
    let w = shuffled_indices(1000, &mut r);
    assert_ne!(v, w);
}

#[test]
fn save_load_roundtrip() {
    let mut r = Rng::new(6);
    let a = Linear::new(3, 4, &mut r);
    let b = Linear::new(3, 4, &mut r);
    let p = tmp("params.bin");
    save_params(&p, &a.parameters()).unwrap();
    load_params(&p, &b.parameters()).unwrap();
    assert_eq!(a.weight.value(), b.weight.value());
    assert_eq!(a.bias.value(), b.bias.value());
    let wrong = Linear::new(4, 4, &mut r);
    assert!(load_params(&p, &wrong.parameters()).is_err(), "несовпадение форм — ошибка");
}

/// Экзамен модуля. Нужны настоящие файлы MNIST в ./data/:
///   train-images-idx3-ubyte, train-labels-idx1-ubyte, t10k-images-idx3-ubyte, t10k-labels-idx1-ubyte
///   cargo test --release --test module4 -- --ignored --nocapture
#[test]
#[ignore]
fn exam_mnist_97_percent() {
    let xs = mnist::load_images("data/train-images-idx3-ubyte").expect("нет data/train-images-idx3-ubyte");
    let ys: Vec<usize> = mnist::load_labels("data/train-labels-idx1-ubyte").unwrap().into_iter().map(|v| v as usize).collect();
    let xt = mnist::load_images("data/t10k-images-idx3-ubyte").unwrap();
    let yt: Vec<usize> = mnist::load_labels("data/t10k-labels-idx1-ubyte").unwrap().into_iter().map(|v| v as usize).collect();
    let mut r = Rng::new(0);
    let net = Sequential::new(vec![Box::new(Linear::new(784, 128, &mut r)), Box::new(Relu), Box::new(Linear::new(128, 10, &mut r))]);
    let mut opt = Adam::new(net.parameters(), 1e-3);
    let n = xs.rows();
    for epoch in 0..5 {
        let t = std::time::Instant::now();
        let idx = shuffled_indices(n, &mut r);
        for chunk in idx.chunks(64) {
            let mut data = Vec::with_capacity(chunk.len() * 784);
            for &i in chunk {
                data.extend_from_slice(&xs.data()[i * 784..(i + 1) * 784]);
            }
            let xb = Tensor::constant(Matrix::from_vec(chunk.len(), 784, data));
            let yb: Vec<usize> = chunk.iter().map(|&i| ys[i]).collect();
            opt.zero_grad();
            cross_entropy(&net.forward(&xb), &yb).backward();
            opt.step();
        }
        let acc = accuracy(&net.forward(&Tensor::constant(xt.clone())).value(), &yt);
        println!("эпоха {epoch}: test accuracy {:.2}% ({:.0} c)", acc * 100.0, t.elapsed().as_secs_f64());
        if epoch == 4 {
            assert!(acc >= 0.97, "точность {acc}");
        }
    }
}
