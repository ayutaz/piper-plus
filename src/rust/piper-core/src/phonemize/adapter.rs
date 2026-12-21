//! Adapter from `piper_plus_g2p::Phonemizer` to `piper_core::phonemize::Phonemizer`.
//!
//! `piper-plus-g2p`'s `Phonemizer` trait is IPA-first: it returns clean token lists
//! without BOS/EOS/padding or `phoneme_id_map` knowledge.  The adapter fills
//! in `get_phoneme_id_map()` (always `None` -- use config.json) and
//! `post_process_ids()` (delegates to `default_post_process_ids` for non-JA
//! languages; no-op for JA which handles markers inline).

use piper_plus_g2p::Phonemizer as G2pPhonemizer;

use super::{Phonemizer, ProsodyFeature, ProsodyInfo};
use crate::config::PhonemeIdMap;
use crate::error::PiperError;
use piper_plus_g2p::multilingual::default_post_process_ids;

/// Wraps a `piper_plus_g2p::Phonemizer` so it satisfies
/// `piper_core::phonemize::Phonemizer`.
pub struct G2pAdapter {
    inner: Box<dyn G2pPhonemizer>,
    /// Japanese handles BOS/EOS/padding inline during phonemization,
    /// so `post_process_ids` is a no-op.
    is_japanese: bool,
}

impl G2pAdapter {
    pub fn new(inner: Box<dyn G2pPhonemizer>) -> Self {
        let is_japanese = inner.language_code() == "ja";
        Self { inner, is_japanese }
    }
}

/// Convert piper_plus_g2p::ProsodyInfo -> piper_core::phonemize::ProsodyInfo
fn convert_prosody(prosody: Vec<Option<piper_plus_g2p::ProsodyInfo>>) -> Vec<Option<ProsodyInfo>> {
    prosody
        .into_iter()
        .map(|opt| {
            opt.map(|p| ProsodyInfo {
                a1: p.a1,
                a2: p.a2,
                a3: p.a3,
            })
        })
        .collect()
}

impl Phonemizer for G2pAdapter {
    fn phonemize_with_prosody(
        &self,
        text: &str,
    ) -> Result<(Vec<String>, Vec<Option<ProsodyInfo>>), PiperError> {
        let (tokens, prosody) = self.inner.phonemize_with_prosody(text)?;
        Ok((tokens, convert_prosody(prosody)))
    }

    fn phonemize_with_language(
        &self,
        text: &str,
        language: &str,
    ) -> Result<(Vec<String>, Vec<Option<ProsodyInfo>>), PiperError> {
        let (tokens, prosody) = self.inner.phonemize_with_language(text, language)?;
        Ok((tokens, convert_prosody(prosody)))
    }

    fn phonemize_with_eos(
        &self,
        text: &str,
        language: Option<&str>,
    ) -> Result<(Vec<String>, Vec<Option<ProsodyInfo>>, String), PiperError> {
        let (tokens, prosody, eos) = self.inner.phonemize_with_eos(text, language)?;
        Ok((tokens, convert_prosody(prosody), eos))
    }

    fn get_phoneme_id_map(&self) -> Option<&PhonemeIdMap> {
        None // All languages use config.json's map
    }

    fn post_process_ids(
        &self,
        ids: Vec<i64>,
        prosody: Vec<Option<ProsodyFeature>>,
        id_map: &PhonemeIdMap,
    ) -> (Vec<i64>, Vec<Option<ProsodyFeature>>) {
        self.post_process_ids_with_eos(ids, prosody, id_map, "$")
    }

    fn post_process_ids_with_eos(
        &self,
        ids: Vec<i64>,
        prosody: Vec<Option<ProsodyFeature>>,
        id_map: &PhonemeIdMap,
        eos: &str,
    ) -> (Vec<i64>, Vec<Option<ProsodyFeature>>) {
        if self.is_japanese {
            // No-op: Japanese handles BOS/EOS/padding inline during phonemization.
            (ids, prosody)
        } else {
            // The EOS is looked up by its token, not its PUA codepoint, as the
            // training data was (`piper_train.preprocess`): "?!" / "?." / "?~"
            // are not keys of the map, so those questions end with "$"; only
            // "?" is an EOS.
            let eos_token = eos
                .chars()
                .next()
                .filter(|_| eos.chars().count() == 1)
                .and_then(piper_plus_g2p::token_map::pua_to_token)
                .unwrap_or(eos);
            default_post_process_ids(ids, prosody, id_map, eos_token)
        }
    }

    fn language_code(&self) -> &str {
        self.inner.language_code()
    }

    fn detect_primary_language(&self, text: &str) -> &str {
        self.inner.detect_primary_language(text)
    }

    fn set_zh_en_dispatch(&mut self, enabled: bool) {
        self.inner.set_zh_en_dispatch(enabled);
    }

    fn is_zh_en_dispatch_enabled(&self) -> bool {
        self.inner.is_zh_en_dispatch_enabled()
    }
}
