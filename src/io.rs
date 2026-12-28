//! Модуль 4. Сохранение и загрузка весов. Формат файла — на твоё усмотрение.

use crate::tensor::Tensor;

pub fn save_params(path: &str, params: &[Tensor]) -> std::io::Result<()> { todo!("модуль 4: save_params") }
/// Ошибка (а не паника), если число или формы параметров не совпадают.
pub fn load_params(path: &str, params: &[Tensor]) -> std::io::Result<()> { todo!("модуль 4: load_params") }
