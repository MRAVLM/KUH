use kuh_core::model::{format_chat, GenOpts, Model};
use std::cell::RefCell;
use wasm_bindgen::prelude::*;

thread_local! {
    static MODEL: RefCell<Option<Model>> = RefCell::new(None);
}

#[wasm_bindgen]
pub fn load_model(data: &[u8]) -> Result<(), JsValue> {
    let m = Model::load_bytes(data).map_err(|e| JsValue::from_str(&e))?;
    MODEL.with(|cell| *cell.borrow_mut() = Some(m));
    Ok(())
}

#[wasm_bindgen]
pub fn is_loaded() -> bool {
    MODEL.with(|cell| cell.borrow().is_some())
}

#[wasm_bindgen]
pub fn generate(prompt: &str, max_new: u32) -> String {
    MODEL.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let m = match borrow.as_mut() {
            Some(m) => m,
            None => return "Model not loaded".to_string(),
        };
        let messages = vec![("user".to_string(), prompt.to_string())];
        let ids = format_chat(&m.tok, &messages);
        let opts = GenOpts {
            max_new: max_new as usize,
            temperature: 0.0,
            top_p: 0.9,
            top_k: 40,
            repeat_penalty: 1.1,
            seed: 42,
            stop: Vec::new(),
        };
        let out = m.generate(&ids, &opts);
        out.text
    })
}