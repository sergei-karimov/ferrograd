//! Модуль 0. Своя матрица f32, хранение по строкам (row-major).

use crate::rng::Rng;
use std::ops::{Index, IndexMut};

#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Паника, если data.len() != rows * cols.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        if rows * cols != data.len() {
            panic!("from_vec: {rows} x {cols} требует {} элементов, получено {}", rows * cols, data.len());
        }

        Matrix { rows, cols, data }
    }

    /// Элементы ~ N(0, std²).
    pub fn randn(rows: usize, cols: usize, std: f32, rng: &mut Rng) -> Self {
        Self {
            rows,
            cols,
            data: (0..rows * cols).map(|_| rng.normal() * std).collect(),
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// (m×k)·(k×n) → m×n. Паника при несовпадении внутренних размеров.
    pub fn matmul(&self, o: &Matrix) -> Matrix {
        if self.cols() != o.rows() {
            panic!(
                "matmul: {}x{} * {}x{}",
                self.rows, self.cols, o.rows, o.cols
            )
        }

        let (m, k, n) = (self.rows, self.cols, o.cols);
        let mut res = Matrix::zeros(m, n);

        // for i in 0..m {
        //     for j in 0..n {
        //         let mut acc = 0.0;
        //         for p in 0..k {
        //             acc += self.data[i * k + p] * o.data[p * n + j];
        //         }
        //         res.data[i * n + j] = acc;
        //     }
        // }

        for i in 0..m {
            let out_row = &mut res.data[i * n..(i + 1) * n];
            for p in 0..k {
                let a = self.data[i * k + p];
                let b_row = &o.data[p * n..(p + 1) * n];
                for (c, &b) in out_row.iter_mut().zip(b_row) {
                    *c += a * b;
                }
            }
        }

        res
    }

    pub fn transpose(&self) -> Matrix {
        let (m, n) = (self.rows, self.cols);
        let mut res = Matrix::zeros(n, m);

        for i in 0..m {
            for j in 0..n {
                res[(j, i)] = self[(i, j)];
            }
        }

        res
    }

    pub fn map(&self, f: impl Fn(f32) -> f32) -> Matrix {
        Matrix { rows: self.rows, cols: self.cols, data: self.data.iter().map(|&x| f(x)).collect() }
    }

    fn zip_with(&self, o: &Matrix, name: &str, f: impl Fn(f32, f32) -> f32) -> Matrix {
        if self.rows != o.rows || self.cols != o.cols {
            panic!("{name}: {}x{} vs {}x{}", self.rows, self.cols, o.rows, o.cols);
        }
        let data = self.data.iter().zip(&o.data).map(|(&a, &b)| f(a, b)).collect();
        Matrix { rows: self.rows, cols: self.cols, data }
    }

    /// Поэлементные операции: паника при разных формах.
    pub fn add(&self, o: &Matrix) -> Matrix {
        self.zip_with(o, "add", |a, b| a + b)
    }

    pub fn sub(&self, o: &Matrix) -> Matrix {
        self.zip_with(o, "sub", |a, b| a - b)
    }

    pub fn mul_elem(&self, o: &Matrix) -> Matrix {
        self.zip_with(o, "mul_elem", |a, b| a * b)
    }

    pub fn scale(&self, k: f32) -> Matrix {
        self.map(|x| x * k)
    }

    /// Прибавить строку 1×cols к каждой строке.
    pub fn add_row_broadcast(&self, row: &Matrix) -> Matrix {
        if row.rows() != 1 || row.cols() != self.cols() {
            panic!("add_row_broadcast: {}x{} + {}x{} (нужна строка 1x{})",
                   self.rows, self.cols, row.rows, row.cols, self.cols);
        }

        let (m, n) = (self.rows, self.cols);
        let mut res = Matrix::zeros(m, n);
        for i in 0..m {
            for j in 0..n {
                res[(i, j)] = self[(i, j)] + row[(0, j)];
            }
        }

        res
    }

    /// Сумма по строкам → 1×cols.
    pub fn sum_rows(&self) -> Matrix {
        let mut res = Matrix::zeros(1, self.cols);

        for i in 0..self.rows {
            for j in 0..self.cols {
                res[(0, j)] += self.data[i * self.cols + j];
            }
        }

        res
    }

    pub fn sum(&self) -> f32 {
        self.data.iter().sum()
    }
}

impl Matrix {
    fn idx(&self, r: usize, c: usize) -> usize {
        assert!(r < self.rows, "строка {r} вне 0..{}", self.rows);
        assert!(c < self.cols, "столбец {c} вне 0..{}", self.cols);
        r * self.cols + c
    }
}

/// m[(r, c)]. Паника, если r >= rows или c >= cols (проверяй по отдельности!).
impl Index<(usize, usize)> for Matrix {
    type Output = f32;
    fn index(&self, (r, c): (usize, usize)) -> &f32 {
        &self.data[self.idx(r, c)]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut f32 {
        let i = self.idx(r, c);
        &mut self.data[i]
    }
}

/// Печать матрицы по строкам (формат — см. тест display_* в tests/module0.rs).
impl std::fmt::Display for Matrix {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        for r in 0..self.rows {
            write!(f, "[")?;
            for c in 0..self.cols {
                if c > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{}", self[(r, c)])?;
            }
            writeln!(f, "]")?;
        }
        Ok(())
    }
}
