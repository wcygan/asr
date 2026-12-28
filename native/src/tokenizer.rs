//! Zero-dependency Cohere Transcribe 2 tokenizer (`tokenizer.json`).
//!
//! Handles prompt construction for all 14 languages + `clean`/`verbatim` modes
//! and exact SentencePiece/BPE decoding (`Replace('▁',' ')`, `ByteFallback`,
//! `Fuse`, `Strip(' ', start=1)`).

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

pub const DECODER_START_TOKEN_ID: u32 = 13764;
pub const EOS_TOKEN_ID: u32 = 3;

#[derive(Deserialize)]
struct RawTokenizer {
    added_tokens: Vec<AddedToken>,
    model: RawModel,
}

#[derive(Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
    special: bool,
}

#[derive(Deserialize)]
struct RawModel {
    vocab: HashMap<String, u32>,
}

pub struct CohereTokenizer {
    id_to_piece: Vec<String>,
    piece_to_id: HashMap<String, u32>,
    special_ids: HashSet<u32>,
}

impl CohereTokenizer {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("tokenizer.json");
        let raw_str =
            fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let raw: RawTokenizer = serde_json::from_str(&raw_str)?;

        let mut max_id = 0u32;
        for &id in raw.model.vocab.values() {
            max_id = max_id.max(id);
        }
        for tok in &raw.added_tokens {
            max_id = max_id.max(tok.id);
        }

        anyhow::ensure!(max_id < 16384, "unexpected vocabulary");
        let mut id_to_piece = vec![String::new(); (max_id as usize) + 1];
        let mut piece_to_id =
            HashMap::with_capacity(raw.model.vocab.len() + raw.added_tokens.len());
        let mut special_ids = HashSet::new();

        for (piece, id) in raw.model.vocab {
            id_to_piece[id as usize] = piece.clone();
            piece_to_id.insert(piece, id);
        }
        for tok in raw.added_tokens {
            id_to_piece[tok.id as usize] = tok.content.clone();
            piece_to_id.insert(tok.content, tok.id);
            if tok.special {
                special_ids.insert(tok.id);
            }
        }

        Ok(Self {
            id_to_piece,
            piece_to_id,
            special_ids,
        })
    }

    fn require_id(&self, piece: &str) -> Result<u32> {
        self.piece_to_id
            .get(piece)
            .copied()
            .with_context(|| format!("missing special token {piece}"))
    }

    pub fn prompt_tokens(&self, language: &str, clean_mode: bool) -> Result<Vec<u32>> {
        let lang_tag = if language == "auto" {
            "unklang"
        } else {
            language
        };
        let mode_tag = if clean_mode { "clean" } else { "verbatim" };
        let tags = [
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            &format!("<|{mode_tag}|>"),
            &format!("<|{lang_tag}|>"),
        ];
        let mut ids = Vec::with_capacity(6);
        ids.push(DECODER_START_TOKEN_ID);
        for t in &tags {
            match self.require_id(t) {
                Ok(id) => ids.push(id),
                Err(_) => bail!("unsupported prompt tag {t}"),
            }
        }
        Ok(ids)
    }

    pub fn decode(&self, token_ids: &[u32]) -> String {
        if token_ids.is_empty() {
            return String::new();
        }
        let mut bytes: Vec<u8> = Vec::with_capacity(token_ids.len() * 6);
        for &id in token_ids {
            if self.special_ids.contains(&id) {
                continue;
            }
            let Some(piece) = self.id_to_piece.get(id as usize) else {
                continue;
            };
            // ByteFallback: `<0xHH>`
            if piece.len() == 6
                && piece.starts_with("<0x")
                && piece.ends_with('>')
                && let Ok(b) = u8::from_str_radix(&piece[3..5], 16)
            {
                bytes.push(b);
                continue;
            }
            // Replace '▁' (U+2581) with ASCII space ' '
            for ch in piece.chars() {
                if ch == '\u{2581}' {
                    bytes.push(b' ');
                } else {
                    let mut tmp = [0u8; 4];
                    let s = ch.encode_utf8(&mut tmp);
                    bytes.extend_from_slice(s.as_bytes());
                }
            }
        }
        let s = String::from_utf8_lossy(&bytes);
        let stripped = s.strip_prefix(' ').unwrap_or(&s);
        stripped.trim().to_owned()
    }
}
