package com.piperplus

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [PiperPlus.synthesizeStream] frees the engine when the flow stops before
 * the last chunk (issue #1416).
 *
 * The C API keeps the engine busy from `piper_plus_synth_start` until the
 * `piper_plus_synth_next` that returns the last chunk. A flow that stopped
 * earlier -- the collecting coroutine cancelled, `take(n)` / `first()` --
 * left it busy, and every later synthesis failed. [FakeEngine] keeps the same
 * busy rule as `src/cpp/piper_plus_c_api.cpp`, so these tests fail when the
 * flow does not call `nativeSynthCancel` on its way out.
 */
class PiperPlusStreamCancelTest {

    /** The C API iterator's busy rule, one chunk of 1 sample per sentence. */
    private class FakeEngine : PiperPlusBridge {
        var busy = false
        var sentences: List<String> = emptyList()
        var next = 0
        var cancels = 0
        var starts = 0

        override fun nativeSynthesize(handle: Long, text: String, speakerId: Int): ShortArray {
            if (busy) throw PiperPlusException("Engine is busy (synthesis in progress)")
            return shortArrayOf(1)
        }

        override fun nativeSynthStart(handle: Long, text: String, speakerId: Int): Int {
            if (busy) throw PiperPlusException("Engine is busy (synthesis in progress)")
            busy = true
            starts++
            sentences = text.split('.').map { it.trim() }.filter { it.isNotEmpty() }
            next = 0
            return SAMPLE_RATE
        }

        override fun nativeSynthNext(handle: Long, isLast: BooleanArray): ShortArray {
            if (!busy) throw PiperPlusException("synth_start() was not called or iterator already finished")
            val index = next++
            val last = next >= sentences.size
            isLast[0] = last
            if (last) busy = false
            return shortArrayOf(index.toShort())
        }

        override fun nativeSynthCancel(handle: Long) {
            cancels++
            busy = false
        }

        override fun nativeFree(handle: Long) = Unit
        override fun nativeSampleRate(handle: Long) = SAMPLE_RATE
        override fun nativeNumSpeakers(handle: Long) = 1
        override fun nativeNumLanguages(handle: Long) = 1
    }

    private val fake = FakeEngine()
    private val tts = PiperPlus.withBridge(handle = 1L, bridge = fake)

    @Test
    fun takeStopsTheFlowEarlyAndTheNextStreamRunsInFull() = runBlocking {
        val first = tts.synthesizeStream(MANY_SENTENCES).take(1).toList()
        assertEquals(1, first.size)
        assertEquals("the engine must be free after the flow stopped", false, fake.busy)
        assertEquals(1, fake.cancels)

        val all = tts.synthesizeStream(THREE_SENTENCES).toList()
        assertEquals(listOf(0, 1, 2), all.map { it[0].toInt() })
    }

    @Test
    fun firstStopsTheFlowEarlyAndOneShotSynthesisWorks() = runBlocking {
        tts.synthesizeStream(MANY_SENTENCES).first()
        assertEquals(false, fake.busy)
        assertEquals(1, tts.synthesize("Again.").size)
    }

    @Test
    fun cancellingTheCollectorFreesTheEngine() = runBlocking {
        val gotFirst = CompletableDeferred<Unit>()
        val job = launch {
            tts.synthesizeStream(MANY_SENTENCES).collect {
                gotFirst.complete(Unit)
                awaitCancellation()
            }
        }
        gotFirst.await()
        job.cancelAndJoin()

        assertEquals("the engine must be free after the collector was cancelled", false, fake.busy)
        assertEquals(1, fake.cancels)
        assertEquals(3, tts.synthesizeStream(THREE_SENTENCES).toList().size)
    }

    @Test
    fun aStreamCollectedToTheEndDoesNotCancel() = runBlocking {
        assertEquals(3, tts.synthesizeStream(THREE_SENTENCES).toList().size)
        assertEquals(0, fake.cancels)
        assertEquals(false, fake.busy)
    }

    @Test
    fun aFailedStartDoesNotCancelSomeoneElsesIterator() = runBlocking {
        fake.busy = true // as if the engine were busy for another reason
        val failure = runCatching { tts.synthesizeStream(THREE_SENTENCES).toList() }.exceptionOrNull()
        assertTrue(failure is PiperPlusException)
        assertEquals(0, fake.cancels)
        assertEquals(true, fake.busy)
    }

    private companion object {
        const val SAMPLE_RATE = 22050
        const val THREE_SENTENCES = "One. Two. Three."

        // flowOn(Dispatchers.IO) runs the producer ahead of the collector
        // through a buffer of 64 chunks. With more sentences than that the
        // producer cannot reach the last chunk before the flow is stopped, so
        // the early-stop tests do not depend on timing.
        val MANY_SENTENCES = (1..200).joinToString(" ") { "S$it." }
    }
}
