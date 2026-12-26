package com.piperplus.g2p

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * L4: CJK punctuation contract (#823, #1096).
 *
 * Contract: docs/spec/cjk-punctuation-contract.toml. Cases:
 * tests/fixtures/g2p/cjk_punctuation_cases.json (synced into androidTest
 * assets by the syncG2pFixture Gradle task). The Kotlin API exposes neither
 * the detector nor the replacement, so both are checked through phonemize:
 *   - a neutral character between two Latin letters is read as its `latin`
 *     string, in every Latin-script language;
 *   - a fullwidth Latin letter is read as the default Latin language. The
 *     C API reports the dominant language of the text when no language is
 *     given, so "ＡＡ中" must come back as `default_latin`: a letter read as
 *     neutral or as CJK would leave 中 (zh) as the dominant language.
 */
@RunWith(AndroidJUnit4::class)
class CjkPunctuationContractTest {

    private val ctx get() = InstrumentationRegistry.getInstrumentation().context
    private val targetCtx get() = InstrumentationRegistry.getInstrumentation().targetContext

    private fun fixture(): JSONObject = JSONObject(
        ctx.assets.open("g2p_fixtures/cjk_punctuation_cases.json").bufferedReader().use { it.readText() },
    )

    private fun strings(array: JSONArray): List<String> = (0 until array.length()).map { array.getString(it) }

    @Test
    fun detector_languages_are_the_c_api_languages() {
        val fixture = fixture()
        assertEquals(1, fixture.getInt("schema_version"))
        PiperPlusG2p.create(targetCtx).use { g2p ->
            assertEquals(
                "the C API registers every language of the detector",
                strings(fixture.getJSONArray("detector_languages")).sorted(),
                g2p.availableLanguages().sorted(),
            )
        }
    }

    @Test
    fun neutral_character_is_read_as_its_latin_string() {
        val fixture = fixture()
        val neutral = fixture.getJSONArray("neutral")
        assertTrue("fixture has no neutral entries", neutral.length() > 0)
        val failures = mutableListOf<String>()
        val stale = mutableListOf<String>()
        PiperPlusG2p.create(targetCtx).use { g2p ->
            for (language in strings(fixture.getJSONArray("latin_languages"))) {
                for (i in 0 until neutral.length()) {
                    val entry = neutral.getJSONObject(i)
                    val codePoint = entry.getString("code_point")
                    val read = g2p.phonemize("a" + entry.getString("char") + "b", language).phonemeList
                    val expected = g2p.phonemize("a" + entry.getString("latin") + "b", language).phonemeList
                    val listed = codePoint in SENTENCE_SPLIT_DIVERGENCES
                    if (read != expected && !listed) {
                        failures += "$codePoint in a $language segment: got $read, want $expected"
                    }
                    if (read == expected && listed) stale += "$codePoint in a $language segment now matches"
                    if (listed) {
                        // Without a letter after it, neither text is split:
                        // the replacement itself still has to hold.
                        val end = g2p.phonemize("a" + entry.getString("char"), language).phonemeList
                        val endExpected = g2p.phonemize("a" + entry.getString("latin"), language).phonemeList
                        if (end != endExpected) {
                            failures += "$codePoint at the end of a $language segment: got $end, want $endExpected"
                        }
                    }
                }
            }
        }
        assertEquals("CJK punctuation drift", emptyList<String>(), failures)
        assertEquals("remove these from SENTENCE_SPLIT_DIVERGENCES", emptyList<String>(), stale)
    }

    @Test
    fun fullwidth_latin_is_read_as_default_latin() {
        val fixture = fixture()
        val defaultLatin = fixture.getString("default_latin")
        // With no language given, the C API takes "en" as the Latin default.
        assertEquals("the C API's Latin default", "en", defaultLatin)
        val letters = fixture.getJSONArray("fullwidth_latin")
        assertTrue("fixture has no fullwidth letters", letters.length() > 0)
        val failures = mutableListOf<String>()
        PiperPlusG2p.create(targetCtx).use { g2p ->
            for (i in 0 until letters.length()) {
                val entry = letters.getJSONObject(i)
                val char = entry.getString("char")
                val language = g2p.phonemize(char + char + "中", null).language
                if (language != defaultLatin) failures += "${entry.getString("code_point")} read as $language"
            }
        }
        assertEquals("fullwidth Latin drift", emptyList<String>(), failures)
    }

    private companion object {
        /**
         * Neutral characters whose `latin` string ends a sentence while the
         * character itself does not (docs/spec/text-splitter-contract.toml).
         * The C API splits the text into sentences before the replacement, so
         * "a｡b" is one sentence and "a.b" two, and only the first has a word
         * break token between the full stop and "b". The replacement is
         * checked at the end of the text instead, where neither is split.
         */
        val SENTENCE_SPLIT_DIVERGENCES = setOf("U+FF61")
    }
}
