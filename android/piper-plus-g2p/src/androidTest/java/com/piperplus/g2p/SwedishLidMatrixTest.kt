package com.piperplus.g2p

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * L4: shared Swedish per-word LID matrix (#539, #1096).
 *
 * Cases: tests/fixtures/g2p/swedish_lid_matrix.json (synced into androidTest
 * assets by the syncG2pFixture Gradle task). The Kotlin API exposes no
 * language detector, and the C API always registers all eight languages, so
 * each case is phonemized twice: with the fixture's `default_latin` (en) and
 * with Swedish as the Latin default. The C++ detector turns a whole Latin
 * segment into Swedish when one of its words is a Swedish indicator, so the
 * two readings are the same exactly for the cases with expect_contains_sv
 * (every fixture text is a single Latin segment). The reported language
 * cannot be used instead: it is the dominant language by character, which
 * reads "och" as en.
 */
@RunWith(AndroidJUnit4::class)
class SwedishLidMatrixTest {

    private val ctx get() = InstrumentationRegistry.getInstrumentation().context
    private val targetCtx get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test
    fun matrix_cases() {
        val matrix = JSONObject(
            ctx.assets.open("g2p_fixtures/swedish_lid_matrix.json").bufferedReader().use { it.readText() },
        )
        assertEquals(1, matrix.getInt("schema_version"))
        val codes = matrix.getJSONArray("languages")
        assertEquals("languages drifted", listOf("en", "sv"), (0 until codes.length()).map { codes.getString(it) })
        val defaultLatin = matrix.getString("default_latin")
        val cases = matrix.getJSONArray("cases")
        assertTrue("expected at least 10 cases, got ${cases.length()}", cases.length() >= 10)

        val failures = mutableListOf<String>()
        PiperPlusG2p.create(targetCtx).use { g2p ->
            for (i in 0 until cases.length()) {
                val case = cases.getJSONObject(i)
                val text = case.getString("text")
                val expectSwedish = case.getBoolean("expect_contains_sv")
                val read = g2p.phonemize(text, defaultLatin).phonemeList
                val swedish = g2p.phonemize(text, "sv").phonemeList
                if ((read == swedish) != expectSwedish) {
                    failures += "$text: expect_contains_sv=$expectSwedish, $defaultLatin read $read, sv read $swedish"
                }
            }
        }
        assertEquals("Swedish LID drift", emptyList<String>(), failures)
    }
}
