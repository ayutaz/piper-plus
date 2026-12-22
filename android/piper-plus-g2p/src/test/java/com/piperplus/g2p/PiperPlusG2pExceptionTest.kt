package com.piperplus.g2p

import java.io.IOException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

/** L1: contract checks for [PiperPlusG2pException]. */
class PiperPlusG2pExceptionTest {

    @Test
    fun `message is preserved`() {
        val ex = PiperPlusG2pException("dict not found")
        assertEquals("dict not found", ex.message)
    }

    @Test
    fun `is a RuntimeException so callers do not need checked-exception wiring`() {
        val ex: Throwable = PiperPlusG2pException("any")
        assertTrue(ex is RuntimeException)
    }

    @Test
    fun `cause defaults to null`() {
        val ex = PiperPlusG2pException("only message")
        assertNull(ex.cause)
    }

    @Test
    fun `cause is preserved when supplied`() {
        val origin = IOException("boom")
        val ex = PiperPlusG2pException("wrapped", origin)
        assertSame(origin, ex.cause)
        assertEquals("wrapped", ex.message)
    }

    // The JNI layer throws through JNIEnv::ThrowNew, which looks up the
    // `<init>(Ljava/lang/String;)V` constructor. A Kotlin default argument
    // alone emits only `(String, Throwable)` plus a synthetic overload, so
    // ART on API 24 raised NoSuchMethodError instead of this exception.
    @Test
    fun `JNI ThrowNew finds a public String-only constructor`() {
        val ctor = PiperPlusG2pException::class.java.getConstructor(String::class.java)
        val ex = ctor.newInstance("from JNI")
        assertEquals("from JNI", ex.message)
        assertNull(ex.cause)
    }

    @Test
    fun `String and Throwable constructor stays for binary compatibility`() {
        val origin = IOException("boom")
        val ctor = PiperPlusG2pException::class.java.getConstructor(
            String::class.java,
            Throwable::class.java,
        )
        val ex = ctor.newInstance("wrapped", origin)
        assertSame(origin, ex.cause)
    }
}
