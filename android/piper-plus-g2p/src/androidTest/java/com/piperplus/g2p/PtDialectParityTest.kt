package com.piperplus.g2p

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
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
 * character, so the fixture side is mapped with `pua.json`. Each of the five
 * codes of `[language_codes]` goes through `PiperPlusG2p.phonemize`:
 * pt / pt-BR / pt-br read the BR tokens, pt-PT / pt-pt the EU ones, all with
 * the result language "pt" (Issue #1399). Another spelling is an unknown
 * language.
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
                    val result = g2p.phonemize(word, language)
                    assertEquals("$language result language", "pt", result.language)
                    val got = result.phonemeList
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

    @Test
    fun brazilian_pt_BR_matches_fixture() = check("pt-BR", "br")

    @Test
    fun brazilian_pt_br_matches_fixture() = check("pt-br", "br")

    @Test
    fun european_pt_PT_matches_fixture() = check("pt-PT", "eu")

    @Test
    fun european_pt_pt_matches_fixture() = check("pt-pt", "eu")

    @Test
    fun other_portuguese_spellings_are_unknown() {
        PiperPlusG2p.create(targetCtx).use { g2p ->
            for (code in listOf("PT-pt", "pt-Pt", "pt_PT")) {
                assertThrows(code, PiperPlusG2pException::class.java) {
                    g2p.phonemize("noite", code)
                }
            }
        }
    }
}
