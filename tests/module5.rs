//! Модуль 5 — тесты для самопроверки.   cargo test --release --test module5
//! (в debug-сборке два обучающих теста идут около минуты, в --release — пара секунд)
//!
//! Ожидаемый API (см. PDF модуля 5):
//!   ferrograd::text::Vocab — from_text(&str), size(), encode(&str) -> Vec<usize>, decode(&[usize]) -> String
//!                         символы отсортированы по возрастанию (как в BTreeSet<char>)
//!   ferrograd::text::train_val_split(&[usize], val_frac) -> (train, val)  — val = ПОСЛЕДНИЕ ⌈…⌉ символы,
//!                         граница = floor((1 − val_frac) · len)
//!   ferrograd::text::sample_with_temperature(&[f32] logits, temperature, &mut Rng) -> usize
//!   Tensor::embedding(&self /* таблица V×d */, ids: &[usize]) -> Tensor (len×d)
//!   Tensor::concat_cols(&[Tensor]) -> Tensor   (склейка по столбцам, строк одинаково)

use ferrograd::loss::cross_entropy;
use ferrograd::matrix::Matrix;
use ferrograd::nn::{Linear, Module};
use ferrograd::optim::{Adam, Optimizer};
use ferrograd::rng::Rng;
use ferrograd::tensor::Tensor;
use ferrograd::text::{sample_with_temperature, train_val_split, Vocab};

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

// ───────────── словарь ─────────────

#[test]
fn vocab_counts_chars_not_bytes() {
    let v = Vocab::from_text("привет, мир");
    // п р и в е т , ␠ м — уникальных: п,р,и,в,е,т,',',' ',м = 9
    assert_eq!(v.size(), 9, "считай .chars(), а не байты: кириллица в UTF-8 — 2 байта");
}

#[test]
fn vocab_is_sorted_and_roundtrips() {
    let text = "Все счастливые семьи похожи друг на друга.";
    let v = Vocab::from_text(text);
    let ids = v.encode(text);
    assert_eq!(ids.len(), text.chars().count());
    assert_eq!(v.decode(&ids), text);
    // сортировка: пробел (U+0020) меньше точки (U+002E), а та меньше любой буквы
    assert_eq!(v.decode(&[0, 1]), " .");
    assert!(v.encode("а")[0] < v.encode("с")[0]);
}

#[test]
fn split_is_by_position() {
    let ids: Vec<usize> = (0..80).collect();
    let (tr, va) = train_val_split(&ids, 0.125);
    assert_eq!(tr.len(), 70);
    assert_eq!(va.len(), 10);
    assert_eq!(va[0], 70, "валидация — это КОНЕЦ текста, без перемешивания");
}

// ───────────── новые операции ─────────────

#[test]
fn embedding_picks_rows() {
    let t = Tensor::param(Matrix::from_vec(3, 2, vec![0., 1., 10., 11., 20., 21.]));
    let e = t.embedding(&[2, 0, 2]);
    assert_eq!(e.shape(), (3, 2));
    assert_eq!(e.value().data(), &[20., 21., 0., 1., 20., 21.]);
}

#[test]
fn embedding_grad_accumulates_repeated_ids() {
    let t = Tensor::param(Matrix::zeros(3, 2));
    t.embedding(&[2, 0, 2]).sum().backward();
    // строка 2 использована дважды → градиент 2; строка 1 не использована → 0
    assert_eq!(t.grad().unwrap().data(), &[1., 1., 0., 0., 2., 2.]);
}

#[test]
fn embedding_gradcheck() {
    let mut r = Rng::new(1);
    let t = Tensor::param(Matrix::randn(5, 3, 1.0, &mut r));
    let w = Tensor::constant(Matrix::randn(4, 3, 1.0, &mut r));
    gradcheck("embedding", &[t.clone()], &|| t.embedding(&[1, 4, 1, 0]).mul(&w).sum());
}

#[test]
fn concat_cols_values_and_grad() {
    let mut r = Rng::new(2);
    let a = Tensor::param(Matrix::randn(2, 2, 1.0, &mut r));
    let b = Tensor::param(Matrix::randn(2, 3, 1.0, &mut r));
    let c = Tensor::concat_cols(&[a.clone(), b.clone()]);
    assert_eq!(c.shape(), (2, 5));
    assert_eq!(c.value()[(1, 0)], a.value()[(1, 0)]);
    assert_eq!(c.value()[(1, 4)], b.value()[(1, 2)]);
    let w = Tensor::constant(Matrix::randn(2, 5, 1.0, &mut r));
    gradcheck("concat_cols", &[a.clone(), b.clone()], &|| Tensor::concat_cols(&[a.clone(), b.clone()]).mul(&w).sum());
}

// ───────────── сэмплирование ─────────────

#[test]
fn sampling_matches_probabilities() {
    // logits = ln[0.2, 0.5, 0.3] при T = 1 → частоты ≈ 0.2 / 0.5 / 0.3
    let logits = [0.2f32.ln(), 0.5f32.ln(), 0.3f32.ln()];
    let mut r = Rng::new(3);
    let mut cnt = [0usize; 3];
    for _ in 0..20_000 {
        cnt[sample_with_temperature(&logits, 1.0, &mut r)] += 1;
    }
    let f: Vec<f32> = cnt.iter().map(|&c| c as f32 / 20_000.0).collect();
    assert!((f[0] - 0.2).abs() < 0.02 && (f[1] - 0.5).abs() < 0.02 && (f[2] - 0.3).abs() < 0.02, "{f:?}");
}

#[test]
fn low_temperature_is_almost_argmax() {
    let logits = [1.0, 2.0, 1.5];
    let mut r = Rng::new(4);
    let hits = (0..1000).filter(|_| sample_with_temperature(&logits, 0.05, &mut r) == 1).count();
    assert!(hits > 990, "при T → 0 почти всегда максимум, получили {hits}/1000");
}

#[test]
fn sampling_handles_large_logits() {
    let mut r = Rng::new(5);
    let k = sample_with_temperature(&[1000.0, 0.0, 999.0], 1.0, &mut r);
    assert!(k == 0 || k == 2, "не должно быть NaN/переполнения");
}

// ───────────── главный тест: нейронная биграмма = биграмма счётом ─────────────

fn corpus() -> String {
    let words = ["мама", "мыла", "раму", "рама", "была", "мыта", "а", "у", "мамы", "рамы"];
    let mut r = Rng::new(10);
    (0..600).map(|_| words[r.below(words.len())]).collect::<Vec<_>>().join(" ")
}

#[test]
fn neural_bigram_matches_counting() {
    let text = corpus();
    let v = Vocab::from_text(&text);
    let ids = v.encode(&text);
    let vs = v.size();

    // 1) биграмма счётом: P(b|a) = count(a→b) / count(a→·); loss = средний −ln P на тех же парах
    let mut counts = vec![vec![0f64; vs]; vs];
    for w in ids.windows(2) {
        counts[w[0]][w[1]] += 1.0;
    }
    let mut count_loss = 0.0;
    for w in ids.windows(2) {
        let row: f64 = counts[w[0]].iter().sum();
        count_loss -= (counts[w[0]][w[1]] / row).ln();
    }
    count_loss /= (ids.len() - 1) as f64;

    // 2) «перцептрон» V→V на твоём фреймворке: logits = W[a] (embedding = one-hot · W)
    let mut r = Rng::new(11);
    let table = Tensor::param(Matrix::randn(vs, vs, 0.01, &mut r));
    let xs = &ids[..ids.len() - 1];
    let ys = &ids[1..];
    let mut opt = Adam::new(vec![table.clone()], 0.1);
    let mut loss = 0.0;
    for _ in 0..400 {
        opt.zero_grad();
        let l = cross_entropy(&table.embedding(xs), ys);
        loss = l.item();
        l.backward();
        opt.step();
    }
    println!("биграмма счётом: {count_loss:.4}, нейронная: {loss:.4}");
    assert!((loss as f64 - count_loss).abs() < 0.03, "нейронная биграмма должна сойтись к счётной");
}

#[test]
fn mlp_with_window_beats_bigram() {
    // окно из 3 символов → эмбеддинги → concat → Linear → tanh → Linear
    let text = corpus();
    let v = Vocab::from_text(&text);
    let ids = v.encode(&text);
    let vs = v.size();
    let (ctx, d) = (3, 8);
    let mut r = Rng::new(12);
    let emb = Tensor::param(Matrix::randn(vs, d, 1.0, &mut r));
    let l1 = Linear::new(ctx * d, 64, &mut r);
    let l2 = Linear::new(64, vs, &mut r);
    let mut params = vec![emb.clone()];
    params.extend(l1.parameters());
    params.extend(l2.parameters());
    let mut opt = Adam::new(params, 0.01);
    let n = ids.len() - ctx;
    let ys: Vec<usize> = (0..n).map(|i| ids[i + ctx]).collect();
    let forward = || {
        let cols: Vec<Tensor> = (0..ctx).map(|k| emb.embedding(&(0..n).map(|i| ids[i + k]).collect::<Vec<_>>())).collect();
        l2.forward(&l1.forward(&Tensor::concat_cols(&cols)).tanh())
    };
    let mut loss = 0.0;
    for _ in 0..300 {
        opt.zero_grad();
        let l = cross_entropy(&forward(), &ys);
        loss = l.item();
        l.backward();
        opt.step();
    }
    println!("MLP с окном 3: loss {loss:.4}");
    // биграмма на этом корпусе ≈ 0.81 (см. тест выше); окно из 3 символов видит больше и должно быть заметно лучше
    assert!(loss < 0.7, "loss {loss}");
}
