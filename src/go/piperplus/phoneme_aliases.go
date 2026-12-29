package piperplus

import (
	"fmt"
	"sort"
)

// Phoneme aliases (docs/spec/phoneme-alias-contract.toml). A model trained
// with phoneme aliases has a config.json "phoneme_id_aliases" object
// {alias key: canonical key}: the alias keys (the word-boundary space,
// `, . ! ; : —`, pt `ã`, es `ʝ`, fr `ɥ`) are ordinary phoneme_id_map keys
// pointing at the ids of their canonical key (`#`, `_`, `ɐ̃`, `j`, `y`), so
// the text path encodes them through phoneme_id_map as training did. The
// aliases change two things: an id is named by its canonical key in phoneme
// timing ([VoiceConfig.CanonicalPhonemeIDMap]), and a phoneme silence key
// that is an alias key is refused ([PhonemeSilenceAliasError]). A config
// without the key (every published model) behaves as before.

// parsePhonemeIDAliases reads config.json's "phoneme_id_aliases" value v
// (decoded with json.Number) against the config's phoneme_id_map. An absent
// key or null is no aliases. A value that is not an object of string ->
// string, an alias or canonical key missing from phoneme_id_map, an alias
// whose ids differ from its canonical key's, or a canonical key that is
// itself an alias is an error saying what is wrong ([config] invalid of the
// contract).
func parsePhonemeIDAliases(v any, idMap map[string][]int64) (map[string]string, error) {
	if v == nil {
		return nil, nil
	}
	obj, ok := v.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("is %s, expected an object of string to string", configJSONType(v))
	}
	if len(obj) == 0 {
		return nil, nil
	}
	aliases := make(map[string]string, len(obj))
	for _, alias := range sortedKeys(obj) {
		canonical, ok := obj[alias].(string)
		if !ok {
			return nil, fmt.Errorf("the value of %q is %s, expected a string", alias, configJSONType(obj[alias]))
		}
		// A canonical key that is itself an alias (a chain, or an alias
		// pointing at itself) would leave the id without a name in
		// CanonicalPhonemeIDMap, which drops every alias key.
		if _, isAlias := obj[canonical]; isAlias {
			return nil, fmt.Errorf("canonical key %q of alias %q is itself an alias", canonical, alias)
		}
		aliasIDs, ok := idMap[alias]
		if !ok {
			return nil, fmt.Errorf("alias %q is not a phoneme_id_map key", alias)
		}
		canonicalIDs, ok := idMap[canonical]
		if !ok {
			return nil, fmt.Errorf("canonical key %q of alias %q is not a phoneme_id_map key", canonical, alias)
		}
		if !int64sEqual(aliasIDs, canonicalIDs) {
			return nil, fmt.Errorf("alias %q has ids %v but its canonical key %q has %v",
				alias, aliasIDs, canonical, canonicalIDs)
		}
		aliases[alias] = canonical
	}
	return aliases, nil
}

// CanonicalPhonemeIDMap is phoneme_id_map without the keys listed in
// phoneme_id_aliases: the keys that name ids. Pass it to
// [ResolveTimingTokens] / [BuildPhonemeIDReverseMap] so that an id is named
// by its canonical key (`_`, `#`, `ɐ̃`) and not by an alias key that sorts
// first (`!`, a space, `ã`) (docs/spec/phoneme-alias-contract.toml
// [reverse_map]). Without aliases it is PhonemeIDMap itself; the map is not
// to be modified.
func (c *VoiceConfig) CanonicalPhonemeIDMap() map[string][]int64 {
	if c == nil {
		return nil
	}
	if len(c.PhonemeIDAliases) == 0 {
		return c.PhonemeIDMap
	}
	out := make(map[string][]int64, len(c.PhonemeIDMap))
	for key, ids := range c.PhonemeIDMap {
		if _, isAlias := c.PhonemeIDAliases[key]; !isAlias {
			out[key] = ids
		}
	}
	return out
}

// PhonemeSilenceAliasError refuses a phoneme silence key that the model's
// phoneme_id_aliases lists: a silence after it would follow every
// occurrence of its canonical id (`,` is the PAD id, so every PAD). Its
// message is the contract's line
// "piper-plus: phoneme-silence: '<key>' is an alias of '<canonical>' in this model"
// (docs/spec/phoneme-alias-contract.toml [phoneme_silence]).
type PhonemeSilenceAliasError struct {
	Key       string
	Canonical string
}

func (e *PhonemeSilenceAliasError) Error() string {
	return fmt.Sprintf("piper-plus: phoneme-silence: '%s' is an alias of '%s' in this model", e.Key, e.Canonical)
}

// checkPhonemeSilenceAliases returns a *PhonemeSilenceAliasError for the
// first key of silence (in sorted order) that aliases lists.
func checkPhonemeSilenceAliases(silence map[string]float64, aliases map[string]string) error {
	if len(silence) == 0 || len(aliases) == 0 {
		return nil
	}
	keys := make([]string, 0, len(silence))
	for k := range silence {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		if canonical, ok := aliases[k]; ok {
			return &PhonemeSilenceAliasError{Key: k, Canonical: canonical}
		}
	}
	return nil
}
