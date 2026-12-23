use crate::ffi::{AceError, AceResult};
use std::path::Path;
use tokenizers::Tokenizer;

pub struct AceTokenizers {
    lm: Tokenizer,
    dit: Tokenizer,
}

impl AceTokenizers {
    pub fn load(flash_dir: &Path) -> AceResult<Self> {
        let lm_path = flash_dir.join("lm/tokenizer.json");
        let dit_path = flash_dir.join("dit/tokenizer/tokenizer.json");

        let (lm_res, dit_res) = std::thread::scope(|s| {
            let lm_handle = s.spawn(|| {
                Tokenizer::from_file(&lm_path).map_err(|e| {
                    AceError::Tokenizer(format!("Failed to load {}: {e}", lm_path.display()))
                })
            });
            let dit = Tokenizer::from_file(&dit_path).map_err(|e| {
                AceError::Tokenizer(format!("Failed to load {}: {e}", dit_path.display()))
            });
            let lm = lm_handle
                .join()
                .unwrap_or_else(|_| Err(AceError::Tokenizer("LM tokenizer load panicked".into())));
            (lm, dit)
        });

        Ok(Self {
            lm: lm_res?,
            dit: dit_res?,
        })
    }

    pub fn encode_lm(&self, text: &str) -> AceResult<Vec<i32>> {
        let enc = self
            .lm
            .encode(text, false)
            .map_err(|e| AceError::Tokenizer(format!("LM encode failed: {e}")))?;
        Ok(enc.get_ids().iter().map(|&u| u as i32).collect())
    }

    pub fn decode_lm(&self, ids: &[i32], skip_special_tokens: bool) -> AceResult<String> {
        let u_ids: Vec<u32> = ids
            .iter()
            .filter_map(|&i| (i >= 0).then_some(i as u32))
            .collect();
        self.lm
            .decode(&u_ids, skip_special_tokens)
            .map_err(|e| AceError::Tokenizer(format!("LM decode failed: {e}")))
    }

    pub fn encode_dit(&self, text: &str, max_length: usize) -> AceResult<Vec<i32>> {
        let enc = self
            .dit
            .encode(text, false)
            .map_err(|e| AceError::Tokenizer(format!("DiT encode failed: {e}")))?;
        let ids = enc.get_ids();
        let take = ids.len().min(max_length);
        Ok(ids[..take].iter().map(|&u| u as i32).collect())
    }
}
