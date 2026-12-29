//! Phoneme token-to-ID conversion.
//!
//! Converts phoneme token strings to phoneme_id integers using the
//! phoneme_id_map from config.json.

use crate::error::G2pError;
use crate::phonemizer::PhonemeIdMap;

use crate::phonemizer::ProsodyFeature;
use crate::phonemizer::ProsodyInfo;
use crate::token_map::token_to_pua;

/// Convert a sequence of phoneme token strings to phoneme IDs.
///
/// Each token is a single character (regular or PUA). The token is looked up
/// in the phoneme_id_map to get the corresponding integer ID(s).
/// This is an exact lookup: it does not perform PUA conversion or insert
/// BOS/EOS/PAD. Prefer [`PiperEncoder::encode`] for G2P token lists and
/// [`PiperEncoder::encode_ipa`] for already-transcribed IPA strings.
pub fn tokens_to_ids(
    tokens: &[String],
    phoneme_id_map: &PhonemeIdMap,
) -> Result<Vec<i64>, G2pError> {
    let mut ids = Vec::with_capacity(tokens.len() * 2);
    for token in tokens {
        match phoneme_id_map.get(token) {
            Some(id_list) => ids.extend(id_list.iter().copied()),
            None => {
                return Err(G2pError::PhonemeIdNotFound {
                    phoneme: token.clone(),
                });
            }
        }
    }
    Ok(ids)
}

/// Convert prosody info list to prosody features array (for ONNX input).
/// Each `ProsodyInfo` becomes `[a1, a2, a3]`. `None` becomes `[0, 0, 0]`.
pub fn prosody_to_features(prosody: &[Option<ProsodyInfo>]) -> Vec<ProsodyFeature> {
    prosody
        .iter()
        .map(|p| match p {
            Some(info) => [info.a1, info.a2, info.a3],
            None => [0, 0, 0],
        })
        .collect()
}

/// The phoneme ID layout the multilingual models were trained on.
///
/// `BOS, PAD, (id, PAD)..., EOS`: a PAD follows every phoneme ID except an ID
/// that is itself PAD (the pause `_`), so a pause is one PAD, not two. This is
/// `_post_process_ids` in
/// `src/python/piper_train/tools/prepare_multilingual_dataset.py`, which wrote
/// the 6-language datasets, and `PiperEncoder._post_process` in the Python
/// `piper_plus_g2p`. Both [`PiperEncoder`] and
/// [`crate::multilingual::default_post_process_ids`] use it (Issue #1069).
/// BOS, the PAD after it, every inserted PAD and EOS get `None` prosody.
pub(crate) fn training_layout(
    ids: &[i64],
    prosody: &[Option<ProsodyFeature>],
    pad_ids: &[i64],
    bos_ids: Option<&[i64]>,
    eos_ids: Option<&[i64]>,
) -> (Vec<i64>, Vec<Option<ProsodyFeature>>) {
    let capacity = ids.len() * 2 + 3;
    let mut out_ids = Vec::with_capacity(capacity);
    let mut out_prosody = Vec::with_capacity(capacity);

    if let Some(bos) = bos_ids {
        out_ids.extend_from_slice(bos);
        out_ids.extend(pad_ids.first().copied());
        out_prosody.extend(std::iter::repeat_n(None, out_ids.len()));
    }

    for (id, p) in ids.iter().zip(prosody.iter()) {
        out_ids.push(*id);
        out_prosody.push(*p);
        if !pad_ids.contains(id) {
            out_ids.extend_from_slice(pad_ids);
            out_prosody.extend(std::iter::repeat_n(None, pad_ids.len()));
        }
    }

    if let Some(eos) = eos_ids {
        out_ids.extend_from_slice(eos);
        out_prosody.extend(std::iter::repeat_n(None, eos.len()));
    }

    (out_ids, out_prosody)
}

/// Encoding mode for handling unknown tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum UnknownTokenMode {
    /// Raise an error on unknown tokens (strict mode).
    Strict,
    /// Skip unknown tokens with a warning log (default).
    #[default]
    Skip,
}

/// High-level encoder that converts IPA token sequences into
/// Piper-compatible phoneme ID arrays with BOS/EOS/PAD insertion.
pub struct PiperEncoder {
    id_map: PhonemeIdMap,
    mode: UnknownTokenMode,
    bos_id: i64,
    eos_id: i64,
    /// The IDs of `_` (PAD); a phoneme ID among them gets no extra PAD.
    pad_ids: Vec<i64>,
}

impl PiperEncoder {
    /// Encode an already-transcribed IPA string using the target model's vocabulary.
    ///
    /// No language registration or G2P backend is required. Uses
    /// [`crate::IpaTokenizer`] for longest-match segmentation, exact model-key
    /// lookup before canonical PUA aliases, and BOS/EOS/PAD insertion.
    /// Unknown symbols always fail, even in [`UnknownTokenMode::Skip`] mode,
    /// so a transcription is never silently changed. The model must have
    /// learned the requested sounds; this method adds no phonemes to it.
    pub fn encode_ipa(&self, ipa: &str) -> Result<Vec<i64>, G2pError> {
        let tokens = crate::IpaTokenizer::new(&self.id_map).tokenize(ipa)?;
        // The tokenizer rejects `_`, but another key can still have the PAD
        // id: a phoneme alias (`,` -> `_`, `docs/spec/phoneme-alias-contract.toml`)
        // is an ordinary key with its canonical key's ids. As in the training
        // layout of `encode`, such a token gets no extra PAD. Any other token
        // that expands to several IDs gets one PAD after the whole list
        // (README); every model this repository trains has one ID per symbol,
        // where this is the training layout of `encode`.
        let pad_id = self.pad_ids[0];
        let mut ids = vec![self.bos_id, pad_id];
        for token in tokens {
            let id_list = self
                .id_map
                .get(&token)
                .filter(|ids| !ids.is_empty())
                .or_else(|| {
                    token_to_pua(&token)
                        .and_then(|ch| self.id_map.get(&ch.to_string()))
                        .filter(|ids| !ids.is_empty())
                })
                .ok_or_else(|| G2pError::PhonemeIdNotFound {
                    phoneme: token.clone(),
                })?;
            ids.extend(id_list.iter().copied());
            if !id_list.iter().all(|id| self.pad_ids.contains(id)) {
                ids.push(pad_id);
            }
        }
        ids.push(self.eos_id);
        Ok(ids)
    }

    /// [`training_layout`] with this encoder's BOS and PAD and the given EOS.
    fn layout(
        &self,
        raw_ids: &[i64],
        raw_prosody: &[Option<ProsodyFeature>],
        eos_id: i64,
    ) -> (Vec<i64>, Vec<Option<ProsodyFeature>>) {
        training_layout(
            raw_ids,
            raw_prosody,
            &self.pad_ids,
            Some(&[self.bos_id]),
            Some(&[eos_id]),
        )
    }

    /// Create a new encoder from a phoneme ID map.
    pub fn new(id_map: PhonemeIdMap, mode: UnknownTokenMode) -> Result<Self, G2pError> {
        let bos_id = id_map
            .get("^")
            .and_then(|ids| ids.first().copied())
            .ok_or_else(|| G2pError::Phonemize("phoneme_id_map missing '^' (BOS)".into()))?;
        let eos_id = id_map
            .get("$")
            .and_then(|ids| ids.first().copied())
            .ok_or_else(|| G2pError::Phonemize("phoneme_id_map missing '$' (EOS)".into()))?;
        let pad_ids = id_map
            .get("_")
            .filter(|ids| !ids.is_empty())
            .cloned()
            .ok_or_else(|| G2pError::Phonemize("phoneme_id_map missing '_' (PAD)".into()))?;
        Ok(Self {
            id_map,
            mode,
            bos_id,
            eos_id,
            pad_ids,
        })
    }

    /// Resolve the EOS phoneme ID for the given token.
    ///
    /// - `None` → default EOS (`"$"`)
    /// - `Some(token)` → look up the token in the id_map (direct, then PUA)
    fn resolve_eos_id(&self, eos_token: Option<&str>) -> Result<i64, G2pError> {
        match eos_token {
            None => Ok(self.eos_id),
            Some(token) => {
                // Try direct lookup first
                if let Some(&id) = self.id_map.get(token).and_then(|ids| ids.first()) {
                    return Ok(id);
                }
                // Try PUA mapping
                if let Some(pua_char) = token_to_pua(token) {
                    let pua_str = pua_char.to_string();
                    if let Some(&id) = self.id_map.get(&pua_str).and_then(|ids| ids.first()) {
                        return Ok(id);
                    }
                }
                Err(G2pError::PhonemeIdNotFound {
                    phoneme: token.to_string(),
                })
            }
        }
    }

    /// Symbols of `tokens` missing from the model's phoneme ID map, i.e. what
    /// [`UnknownTokenMode::Skip`] drops (and `Strict` rejects), each listed
    /// once in first-seen order. Lookup is the same as in encoding: a token
    /// with a PUA mapping is checked as its PUA codepoint, others char by char.
    pub fn dropped_symbols(&self, tokens: &[String]) -> Vec<String> {
        let mut dropped: Vec<String> = Vec::new();
        for token in tokens {
            let mapped: String = match token_to_pua(token) {
                Some(pua_char) => pua_char.to_string(),
                None => token.clone(),
            };
            for ch in mapped.chars() {
                let ch_str = ch.to_string();
                if !self.id_map.contains_key(&ch_str) && !dropped.contains(&ch_str) {
                    dropped.push(ch_str);
                }
            }
        }
        dropped
    }

    /// Encode IPA tokens to phoneme IDs with BOS/EOS/PAD insertion.
    ///
    /// The IDs are in the training layout (see [`training_layout`]):
    /// `BOS, PAD, (id, PAD)..., EOS`, no extra PAD after the pause `_`, and
    /// a symbol missing from the map dropped with no PAD
    /// ([`UnknownTokenMode::Skip`]).
    pub fn encode(&self, tokens: &[String]) -> Result<Vec<i64>, G2pError> {
        self.encode_with_eos(tokens, None)
    }

    /// Encode IPA tokens with a custom EOS token.
    ///
    /// - `eos_token = None` → default EOS (`"$"`)
    /// - `eos_token = Some("?")` → look up `"?"` in id_map
    /// - `eos_token = Some("?!")` → look up PUA-mapped `"?!"` in id_map
    pub fn encode_with_eos(
        &self,
        tokens: &[String],
        eos_token: Option<&str>,
    ) -> Result<Vec<i64>, G2pError> {
        let (ids, _) = self.encode_with_prosody_and_eos(tokens, &[], eos_token)?;
        Ok(ids)
    }

    /// Encode IPA tokens with prosody alignment.
    pub fn encode_with_prosody(
        &self,
        tokens: &[String],
        prosody: &[Option<ProsodyInfo>],
    ) -> Result<(Vec<i64>, Vec<ProsodyFeature>), G2pError> {
        self.encode_with_prosody_and_eos(tokens, prosody, None)
    }

    /// Encode IPA tokens with prosody alignment and a custom EOS token.
    pub fn encode_with_prosody_and_eos(
        &self,
        tokens: &[String],
        prosody: &[Option<ProsodyInfo>],
        eos_token: Option<&str>,
    ) -> Result<(Vec<i64>, Vec<ProsodyFeature>), G2pError> {
        let resolved_eos = self.resolve_eos_id(eos_token)?;
        let mut raw_ids = Vec::with_capacity(tokens.len());
        let mut raw_prosody = Vec::with_capacity(tokens.len());

        for (i, token) in tokens.iter().enumerate() {
            // If the token has a PUA mapping, use the single PUA char;
            // otherwise iterate the chars of the original token.
            let mapped: String = match token_to_pua(token) {
                Some(pua_char) => pua_char.to_string(),
                None => token.clone(),
            };
            let feat = prosody
                .get(i)
                .and_then(|o| o.as_ref())
                .map(|info| [info.a1, info.a2, info.a3]);
            for ch in mapped.chars() {
                let ch_str = ch.to_string();
                match self.id_map.get(&ch_str) {
                    Some(id_list) => {
                        raw_ids.extend_from_slice(id_list);
                        raw_prosody.extend(std::iter::repeat_n(feat, id_list.len()));
                    }
                    None => match self.mode {
                        UnknownTokenMode::Strict => {
                            return Err(G2pError::PhonemeIdNotFound { phoneme: ch_str });
                        }
                        UnknownTokenMode::Skip => {
                            tracing::warn!(phoneme = %ch_str, "unknown symbol dropped");
                        }
                    },
                }
            }
        }

        let (ids, pros) = self.layout(&raw_ids, &raw_prosody, resolved_eos);
        Ok((
            ids,
            pros.into_iter().map(|p| p.unwrap_or([0, 0, 0])).collect(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Helper: build a PhonemeIdMap from (key, ids) pairs.
    fn make_map(entries: &[(&str, &[i64])]) -> PhonemeIdMap {
        let mut map = HashMap::new();
        for (key, ids) in entries {
            map.insert(key.to_string(), ids.to_vec());
        }
        map
    }

    #[test]
    fn test_basic_token_to_id() {
        let map = make_map(&[
            ("^", &[1]),
            ("_", &[0]),
            ("$", &[2]),
            ("a", &[15]),
            ("k", &[30]),
        ]);
        let tokens: Vec<String> = vec!["^", "a", "_", "k", "$"]
            .into_iter()
            .map(String::from)
            .collect();

        let ids = tokens_to_ids(&tokens, &map).unwrap();
        assert_eq!(ids, vec![1, 15, 0, 30, 2]);
    }

    #[test]
    fn test_pua_character_conversion() {
        // PUA char U+E000 represents "a:" (long vowel)
        let map = make_map(&[("^", &[1]), ("\u{E000}", &[45]), ("$", &[2])]);
        let tokens: Vec<String> = vec!["^", "\u{E000}", "$"]
            .into_iter()
            .map(String::from)
            .collect();

        let ids = tokens_to_ids(&tokens, &map).unwrap();
        assert_eq!(ids, vec![1, 45, 2]);
    }

    #[test]
    fn test_unknown_phoneme_error() {
        let map = make_map(&[("a", &[15])]);
        let tokens: Vec<String> = vec!["a", "Z"].into_iter().map(String::from).collect();

        let result = tokens_to_ids(&tokens, &map);
        assert!(result.is_err());
        let err = result.unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("Z"),
            "error message should contain the unknown phoneme 'Z', got: {msg}"
        );
    }

    #[test]
    fn test_prosody_conversion() {
        let prosody = vec![
            Some(ProsodyInfo {
                a1: -2,
                a2: 1,
                a3: 5,
            }),
            None,
            Some(ProsodyInfo {
                a1: 0,
                a2: 3,
                a3: 4,
            }),
        ];

        let features = prosody_to_features(&prosody);
        assert_eq!(features.len(), 3);
        assert_eq!(features[0], [-2, 1, 5]);
        assert_eq!(features[1], [0, 0, 0]);
        assert_eq!(features[2], [0, 3, 4]);
    }

    #[test]
    fn test_multi_id_mapping() {
        // Some phoneme_id_map entries map to multiple IDs
        let map = make_map(&[("a", &[10, 11]), ("b", &[20])]);
        let tokens: Vec<String> = vec!["a", "b"].into_iter().map(String::from).collect();

        let ids = tokens_to_ids(&tokens, &map).unwrap();
        assert_eq!(ids, vec![10, 11, 20]);
    }

    #[test]
    fn test_empty_tokens() {
        let map = make_map(&[("a", &[1])]);
        let tokens: Vec<String> = vec![];

        let ids = tokens_to_ids(&tokens, &map).unwrap();
        assert!(ids.is_empty());
    }

    #[test]
    fn test_piper_encoder_basic() {
        let map = make_map(&[
            ("^", &[1]),
            ("_", &[0]),
            ("$", &[2]),
            ("a", &[15]),
            ("k", &[30]),
        ]);
        let encoder = PiperEncoder::new(map, UnknownTokenMode::Skip).unwrap();
        let tokens: Vec<String> = vec!["a", "k"].into_iter().map(String::from).collect();
        let ids = encoder.encode(&tokens).unwrap();
        // Pin the full intersperse pattern (`^ _ <a> _ <k> _ $`) instead of
        // just spot-checking BOS/EOS + .contains() — that earlier shape
        // would happily pass even if the encoder emitted ids in the wrong
        // order, dropped a pad, or duplicated a phoneme.
        assert_eq!(
            ids,
            vec![1, 0, 15, 0, 30, 0, 2],
            "BOS + pad-interspersed phonemes + EOS sequence drifted"
        );
    }

    #[test]
    fn test_piper_encoder_pause_gets_no_second_pad() {
        // The pause `_` is itself PAD: training writes one PAD for it.
        let map = make_map(&[("^", &[1]), ("_", &[0]), ("$", &[2]), ("a", &[15])]);
        let encoder = PiperEncoder::new(map, UnknownTokenMode::Skip).unwrap();
        let tokens: Vec<String> = vec!["a", "_", "a"].into_iter().map(String::from).collect();
        assert_eq!(
            encoder.encode(&tokens).unwrap(),
            vec![1, 0, 15, 0, 0, 15, 0, 2]
        );
    }

    #[test]
    fn test_piper_encoder_pads_every_id_of_a_multi_id_token() {
        let map = make_map(&[("^", &[1]), ("_", &[0]), ("$", &[2]), ("a", &[10, 11])]);
        let encoder = PiperEncoder::new(map, UnknownTokenMode::Skip).unwrap();
        let tokens: Vec<String> = vec!["a".to_string()];
        let prosody = vec![Some(ProsodyInfo {
            a1: 3,
            a2: 2,
            a3: 1,
        })];
        let (ids, pros) = encoder.encode_with_prosody(&tokens, &prosody).unwrap();
        assert_eq!(ids, vec![1, 0, 10, 0, 11, 0, 2]);
        assert_eq!(
            pros,
            vec![
                [0, 0, 0],
                [0, 0, 0],
                [3, 2, 1],
                [0, 0, 0],
                [3, 2, 1],
                [0, 0, 0],
                [0, 0, 0]
            ]
        );
    }

    #[test]
    fn test_piper_encoder_empty_tokens() {
        let map = make_map(&[("^", &[1]), ("_", &[0]), ("$", &[2])]);
        let encoder = PiperEncoder::new(map, UnknownTokenMode::Skip).unwrap();
        assert_eq!(encoder.encode(&[]).unwrap(), vec![1, 0, 2]);
    }

    #[test]
    fn test_piper_encoder_strict_error() {
        let map = make_map(&[("^", &[1]), ("_", &[0]), ("$", &[2]), ("a", &[15])]);
        let encoder = PiperEncoder::new(map, UnknownTokenMode::Strict).unwrap();
        let tokens: Vec<String> = vec!["a", "Z"].into_iter().map(String::from).collect();
        assert!(encoder.encode(&tokens).is_err());
    }

    #[test]
    fn test_dropped_symbols_lists_what_skip_mode_drops() {
        let map = make_map(&[
            ("^", &[1]),
            ("_", &[0]),
            ("$", &[2]),
            ("a", &[15]),
            ("\u{E00E}", &[40]),
        ]);
        let encoder = PiperEncoder::new(map, UnknownTokenMode::Skip).unwrap();
        // "ch" resolves through its PUA codepoint; " " and "Z" are dropped,
        // each listed once in first-seen order.
        let tokens: Vec<String> = vec!["a", "Z", " ", "ch", "Z"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(encoder.dropped_symbols(&tokens), vec!["Z", " "]);
        let known: Vec<String> = vec!["a", "ch"].into_iter().map(String::from).collect();
        assert!(encoder.dropped_symbols(&known).is_empty());
    }

    #[test]
    fn test_piper_encoder_skip_unknown() {
        let map = make_map(&[("^", &[1]), ("_", &[0]), ("$", &[2]), ("a", &[15])]);
        let encoder = PiperEncoder::new(map, UnknownTokenMode::Skip).unwrap();
        let tokens: Vec<String> = vec!["a", "Z"].into_iter().map(String::from).collect();
        let ids = encoder.encode(&tokens).unwrap();
        // The unknown 'Z' is dropped with no PAD, as the training side
        // drops a symbol missing from the map (Issue #1069): `^ _ <a> _ $`.
        assert_eq!(
            ids,
            vec![1, 0, 15, 0, 2],
            "Skip mode encoder layout drifted; expected ^_<a>_$"
        );
        // The unknown token must NOT inherit any "real" ID from the map.
        assert!(
            !ids.contains(&99),
            "Skip mode must not inject phantom IDs, got {:?}",
            ids
        );
    }

    #[test]
    fn test_piper_encoder_missing_bos() {
        let map = make_map(&[("_", &[0]), ("$", &[2])]);
        assert!(PiperEncoder::new(map, UnknownTokenMode::Skip).is_err());
    }

    #[test]
    fn test_encode_with_default_eos() {
        let map = make_map(&[
            ("^", &[1]),
            ("_", &[0]),
            ("$", &[2]),
            ("a", &[15]),
            ("k", &[30]),
        ]);
        let encoder = PiperEncoder::new(map, UnknownTokenMode::Skip).unwrap();
        let tokens: Vec<String> = vec!["a", "k"].into_iter().map(String::from).collect();
        let ids_default = encoder.encode(&tokens).unwrap();
        let ids_none = encoder.encode_with_eos(&tokens, None).unwrap();
        assert_eq!(ids_default, ids_none);
    }

    #[test]
    fn test_encode_with_question_eos() {
        let map = make_map(&[
            ("^", &[1]),
            ("_", &[0]),
            ("$", &[2]),
            ("?", &[99]),
            ("a", &[15]),
        ]);
        let encoder = PiperEncoder::new(map, UnknownTokenMode::Skip).unwrap();
        let tokens: Vec<String> = vec!["a"].into_iter().map(String::from).collect();
        let ids = encoder.encode_with_eos(&tokens, Some("?")).unwrap();
        // Last element should be "?" ID (99), not default EOS (2)
        assert_eq!(*ids.last().unwrap(), 99);
        // BOS should still be first
        assert_eq!(ids[0], 1);
    }

    #[test]
    fn test_encode_with_pua_eos() {
        // "?!" maps to PUA U+E016 via token_to_pua
        let pua_char = crate::token_map::token_to_pua("?!").unwrap();
        let pua_str = pua_char.to_string();
        let map = make_map(&[
            ("^", &[1]),
            ("_", &[0]),
            ("$", &[2]),
            (&pua_str, &[88]),
            ("a", &[15]),
        ]);
        let encoder = PiperEncoder::new(map, UnknownTokenMode::Skip).unwrap();
        let tokens: Vec<String> = vec!["a"].into_iter().map(String::from).collect();
        let ids = encoder.encode_with_eos(&tokens, Some("?!")).unwrap();
        assert_eq!(*ids.last().unwrap(), 88);
    }

    #[test]
    fn test_encode_with_prosody_and_eos() {
        let map = make_map(&[
            ("^", &[1]),
            ("_", &[0]),
            ("$", &[2]),
            ("?", &[99]),
            ("a", &[15]),
        ]);
        let encoder = PiperEncoder::new(map, UnknownTokenMode::Skip).unwrap();
        let tokens: Vec<String> = vec!["a"].into_iter().map(String::from).collect();
        let prosody = vec![Some(ProsodyInfo {
            a1: -2,
            a2: 1,
            a3: 5,
        })];
        let (ids, pros) = encoder
            .encode_with_prosody_and_eos(&tokens, &prosody, Some("?"))
            .unwrap();
        // Last ID should be custom EOS
        assert_eq!(*ids.last().unwrap(), 99);
        // Prosody for EOS should be zero
        assert_eq!(*pros.last().unwrap(), [0, 0, 0]);
        // ids and pros must have same length
        assert_eq!(ids.len(), pros.len());
    }

    #[test]
    fn test_resolve_eos_invalid() {
        let map = make_map(&[("^", &[1]), ("_", &[0]), ("$", &[2]), ("a", &[15])]);
        let encoder = PiperEncoder::new(map, UnknownTokenMode::Skip).unwrap();
        let tokens: Vec<String> = vec!["a"].into_iter().map(String::from).collect();
        let result = encoder.encode_with_eos(&tokens, Some("NONEXISTENT"));
        assert!(result.is_err());
        let msg = format!("{}", result.unwrap_err());
        assert!(
            msg.contains("NONEXISTENT"),
            "error should mention the unknown token, got: {msg}"
        );
    }
}
