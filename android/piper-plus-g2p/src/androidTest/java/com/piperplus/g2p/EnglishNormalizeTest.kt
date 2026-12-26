package com.piperplus.g2p

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * L4: English text normalization (#1096).
 *
 * Cases: tests/fixtures/g2p/english_normalize_cases.json, generated from
 * g2p_en by scripts/build_english_normalize_fixture.py (synced into
 * androidTest assets by the syncG2pFixture Gradle task). The Kotlin API does
 * not expose the normalizer, so each `numbers` case checks that phonemizing
 * the input reads the same phonemes as phonemizing the normalizer's output.
 *
 * Stress marks are left out of the comparison: the English phonemizer takes
 * stress from the part of speech of the words before the numbers are
 * expanded. The `tokens` cases are not read here: they are lowercased, and
 * the phonemizer reads "iPhone" and "iphone" differently on purpose.
 */
@RunWith(AndroidJUnit4::class)
class EnglishNormalizeTest {

    private val ctx get() = InstrumentationRegistry.getInstrumentation().context
    private val targetCtx get() = InstrumentationRegistry.getInstrumentation().targetContext

    private fun phonemes(g2p: PiperPlusG2p, text: String): List<String> =
        g2p.phonemize(text, "en").phonemeList.filter { it !in STRESS_MARKS }

    @Test
    fun numbers_read_as_their_words() {
        val fixture = JSONObject(
            ctx.assets.open("g2p_fixtures/english_normalize_cases.json").bufferedReader().use { it.readText() },
        )
        assertEquals(1, fixture.getInt("schema_version"))
        val numbers = fixture.getJSONArray("numbers")
        assertTrue("fixture has no numbers cases", numbers.length() > 0)
        val failures = mutableListOf<String>()
        val stale = mutableListOf<String>()
        PiperPlusG2p.create(targetCtx).use { g2p ->
            for (i in 0 until numbers.length()) {
                val entry = numbers.getJSONObject(i)
                val input = entry.getString("input")
                val output = entry.getString("output")
                val read = phonemes(g2p, input)
                val expected = phonemes(g2p, output)
                val listed = input in SENTENCE_SPLIT_DIVERGENCES
                if (read != expected && !listed) failures += "$input is not read as $output: got $read, want $expected"
                if (read == expected && listed) stale += input
            }
        }
        assertEquals("English normalization drift", emptyList<String>(), failures)
        assertEquals("remove these from SENTENCE_SPLIT_DIVERGENCES", emptyList<String>(), stale)
    }

    private companion object {
        val STRESS_MARKS = setOf("ˈ", "ˌ")

        /**
         * The C API splits the text into sentences at a full stop
         * (docs/spec/text-splitter-contract.toml) before the English
         * normalizer sees it, and a full stop between two digits does not end
         * a sentence. "$.5" is split into "$." and "5", so it reads ". five"
         * instead of "five cents"; the output "one point two.three dollars" is
         * split after "two." while the input "$1.2.3" is not, so only the
         * output has the full stop token.
         */
        val SENTENCE_SPLIT_DIVERGENCES = setOf("\$.5", "\$1.2.3")
    }
}
