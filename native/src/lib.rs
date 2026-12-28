mod encoder {
    pub const NUM_LAYERS: usize = 48;
    pub const HIDDEN: usize = 1280;
    pub const INTER: usize = 3840;
    pub const HEADS: usize = 8;
    pub const HEAD_DIM: usize = 160;
}
mod engine;
mod frontend;
mod host;
pub mod metal;
mod safetensors;
mod tokenizer;
