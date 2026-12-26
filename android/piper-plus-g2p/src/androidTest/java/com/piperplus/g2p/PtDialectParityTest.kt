package com.piperplus.g2p

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * L4: Portuguese BR / EU dialect parity.
 *
 * Contract: docs/spec/pt-dialect-contract.toml (the Kotlin Android row of `[[consumers]]`).
 * Cases: tests/fixtures/g2p/pt_dialect_parity.json, the tokens the canonical
 * Python PortuguesePhonemizer gives for each word under BR and EU (synced
 * into androidTest assets by the syncG2pFixture Gradle task). Every runtime
 * has the same test. libpiper_plus returns the affricates tʃ / dʒ as one PUA
 * character, so the fixture side is mapped with `pua.json`. BR only: the
 * C API passes the language as the model's language id, and phonemizeText
 * cannot tell pt-PT from pt (both id 5) yet.
 */
@RunWith(AndroidJUnit4::class)
class PtDialectParityTest {

    private val ctx get() = InstrumentationRegistry.getInstrumentation().context
    private val targetCtx get() = InstrumentationRegistry.getInstrumentation().targetContext

    private fun asset(name: String): String =
        ctx.assets.open("g2p_fixtures/$name").bufferedReader().use { it.readText() }

    private fun check(language: String, key: String) {
        val cases = JSONObject(asset("pt_dialect_parity.json")).getJSONArray("test_cases")
        val pua = GoldenParity.parsePuaTable(asset("pua.json"))
        val failures = mutableListOf<String>()
        var checked = 0
        PiperPlusG2p.create(targetCtx).use { g2p ->
            for (i in 0 until cases.length()) {
                val case = cases.getJSONObject(i)
                val examples = case.getJSONArray("examples")
                for (j in 0 until examples.length()) {
                    val ex = examples.getJSONObject(j)
                    val word = ex.getString("word")
                    val tokens = ex.getJSONArray(key)
                    val want = (0 until tokens.length()).map { tokens.getString(it).let { t -> pua[t] ?: t } }
                    val got = g2p.phonemize(word, language).phonemeList
                    if (got != want) failures += "${case.getString("phenomenon")} / $word: got $got, want $want"
                    checked++
                }
            }
        }
        assertTrue("fixture has no examples", checked > 0)
        assertEquals("$language drift", emptyList<String>(), failures)
    }

    @Test
    fun brazilian_matches_fixture() = check("pt", "br")
}
