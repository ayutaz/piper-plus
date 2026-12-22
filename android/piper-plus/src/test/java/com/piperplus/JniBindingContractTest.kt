package com.piperplus

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * JVM test (no native library): the Kotlin bridge, the JNI wrapper and the C
 * API header agree.
 *
 *   - Every `external fun` of [PiperPlusNative] has its
 *     `Java_com_piperplus_PiperPlusNative_<name>` export in piper_plus_jni.cpp,
 *     and every export has its `external fun`. A missing one is an
 *     UnsatisfiedLinkError only at the first call on a device.
 *   - [PiperPlus.setLanguage] reaches `piper_plus_set_language`, declared in
 *     src/cpp/piper_plus.h (Issue #1399: pt-PT / pt-pt read European
 *     Portuguese in synthesis).
 */
class JniBindingContractTest {

    private val moduleDir: File = File(System.getProperty("user.dir") ?: ".")

    private fun read(path: String): String = moduleDir.resolve(path).normalize().readText()

    private val kotlinBridge = read("src/main/java/com/piperplus/PiperPlusNative.kt")
    private val jni = read("src/main/cpp/piper_plus_jni.cpp")
    private val header = read("../../src/cpp/piper_plus.h")

    @Test
    fun `every external fun has a JNI export and back`() {
        val externals = Regex("""external\s+fun\s+(\w+)\s*\(""")
            .findAll(kotlinBridge).map { it.groupValues[1] }.toSortedSet()
        val exports = Regex("""Java_com_piperplus_PiperPlusNative_(\w+)\s*\(""")
            .findAll(jni).map { it.groupValues[1] }.toSortedSet()
        assertTrue("no external fun found", externals.isNotEmpty())
        assertEquals(externals, exports)
    }

    @Test
    fun `setLanguage reaches piper_plus_set_language`() {
        assertTrue(
            "PiperPlusNative.nativeSetLanguage(handle: Long, language: String?)",
            Regex("""external\s+fun\s+nativeSetLanguage\(\s*handle:\s*Long,\s*language:\s*String\?\s*\)""")
                .containsMatchIn(kotlinBridge),
        )
        val body = jni.substringAfter("Java_com_piperplus_PiperPlusNative_nativeSetLanguage(")
            .substringBefore("JNIEXPORT")
        assertTrue("the JNI export calls piper_plus_set_language", "piper_plus_set_language(" in body)
        assertTrue(
            "piper_plus.h declares piper_plus_set_language",
            Regex("""PIPER_PLUS_API\s+PiperPlusStatus\s+piper_plus_set_language\(""")
                .containsMatchIn(header),
        )
        // The public method: a nullable String (null clears the language).
        val method = PiperPlus::class.java.getMethod("setLanguage", String::class.java)
        assertEquals(Void.TYPE, method.returnType)
    }
}
