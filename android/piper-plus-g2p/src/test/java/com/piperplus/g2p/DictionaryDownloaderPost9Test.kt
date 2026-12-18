package com.piperplus.g2p

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.security.MessageDigest
import java.util.zip.GZIPOutputStream
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test

/**
 * L1: the post9 install path of [DictionaryDownloader] on a synthetic
 * sdist. The network fetch itself needs a Context and is not covered here;
 * the archive check, member selection and staging are (Issue #1083).
 */
class DictionaryDownloaderPost9Test {

    private lateinit var filesDir: File

    @Before
    fun setUp() {
        filesDir = Files.createTempDirectory("post9-test").toFile()
    }

    @After
    fun tearDown() {
        filesDir.deleteRecursively()
    }

    private val prefix = DictionaryDownloader.POST9_DICT_PREFIX

    private fun dictionaryEntries(): List<Pair<String, ByteArray>> =
        DictionaryDownloader.POST9_DICT_FILES.map { "$prefix$it" to "content of $it".toByteArray() }

    @Test
    fun `installs only the dictionary members`() {
        val entries = listOf(
            "pyopenjtalk_plus-0.4.1.post9/" to null,
            "pyopenjtalk_plus-0.4.1.post9/setup.py" to "print()".toByteArray(),
            prefix to null,
            "${prefix}extra.txt" to "not a dictionary file".toByteArray(),
        ) + dictionaryEntries()
        val archive = writeTarGz(entries)

        val dict = DictionaryDownloader.installPost9(archive, filesDir, sha256(archive))

        val dir = File(dict.absolutePath())
        assertEquals(File(filesDir, "pyopenjtalk_plus-0.4.1.post9").absolutePath, dir.absolutePath)
        assertEquals(
            DictionaryDownloader.POST9_DICT_FILES + ".complete",
            dir.list()!!.toSet(),
        )
        assertEquals("content of sys.dic", File(dir, "sys.dic").readText())
        assertFalse(File(filesDir, "pyopenjtalk_plus-0.4.1.post9.tmp").exists())
        assertNotNull(DictionaryDownloader.installedPost9(filesDir))
    }

    @Test
    fun `rejects an archive whose sha256 differs`() {
        val archive = writeTarGz(dictionaryEntries())

        val error = assertThrows(IOException::class.java) {
            DictionaryDownloader.installPost9(archive, filesDir, "0".repeat(64))
        }

        assertTrue(error.message!!.contains("sha256 mismatch"))
        assertEquals(0, filesDir.list()!!.size)
    }

    @Test
    fun `rejects an archive missing a dictionary file`() {
        val archive = writeTarGz(dictionaryEntries().filterNot { it.first.endsWith("sys.dic") })

        val error = assertThrows(IOException::class.java) {
            DictionaryDownloader.installPost9(archive, filesDir, sha256(archive))
        }

        assertTrue(error.message!!.contains("sys.dic"))
        assertEquals(0, filesDir.list()!!.size)
        assertNull(DictionaryDownloader.installedPost9(filesDir))
    }

    @Test
    fun `skips members outside the dictionary without writing them`() {
        val entries = listOf("../escape.txt" to "x".toByteArray()) + dictionaryEntries()
        val archive = writeTarGz(entries)

        DictionaryDownloader.installPost9(archive, filesDir, sha256(archive))

        assertFalse(File(filesDir.parentFile, "escape.txt").exists())
    }

    @Test
    fun `incomplete install is not reused and is replaced`() {
        val dir = File(filesDir, "pyopenjtalk_plus-0.4.1.post9").apply { mkdirs() }
        File(dir, ".complete").writeText("ok")
        File(dir, "sys.dic").writeText("stale")
        assertNull(DictionaryDownloader.installedPost9(filesDir))

        val archive = writeTarGz(dictionaryEntries())
        DictionaryDownloader.installPost9(archive, filesDir, sha256(archive))

        assertEquals("content of sys.dic", File(dir, "sys.dic").readText())
        assertNotNull(DictionaryDownloader.installedPost9(filesDir))
    }

    @Test
    fun `member selection keeps only the dictionary files`() {
        assertEquals("sys.dic", DictionaryDownloader.post9Member("${prefix}sys.dic"))
        assertEquals("COPYING", DictionaryDownloader.post9Member("${prefix}COPYING"))
        assertNull(DictionaryDownloader.post9Member(prefix))
        assertNull(DictionaryDownloader.post9Member("${prefix}sub/sys.dic"))
        assertNull(DictionaryDownloader.post9Member("other/pyopenjtalk/dictionary/sys.dic"))
    }

    @Test
    fun `the unpublished hugging face default routes to the post9 download`() {
        assertTrue(
            DictionaryDownloader.isUnpublishedDefault(
                "ayousanz/piper-plus-base",
                "open_jtalk_dic.tar",
                "open_jtalk_dic.tar.sha256",
            ),
        )
        assertFalse(
            DictionaryDownloader.isUnpublishedDefault(
                "someone/own-dictionary",
                "open_jtalk_dic.tar",
                "open_jtalk_dic.tar.sha256",
            ),
        )
    }

    @Test
    fun `pins the same post9 sdist as the other runtimes`() {
        assertTrue(DictionaryDownloader.POST9_URL.startsWith("https://files.pythonhosted.org/"))
        assertTrue(DictionaryDownloader.POST9_URL.endsWith("/pyopenjtalk_plus-0.4.1.post9.tar.gz"))
        assertEquals(64, DictionaryDownloader.POST9_SHA256.length)
    }

    /**
     * Opt-in check on the real sdist: set PIPER_PLUS_POST9_SDIST to a local
     * copy of [DictionaryDownloader.POST9_URL]. Skipped otherwise (no network
     * in L1).
     */
    @Test
    fun `installs the real post9 sdist when one is provided`() {
        val path = System.getenv("PIPER_PLUS_POST9_SDIST")
        assumeTrue("PIPER_PLUS_POST9_SDIST not set", !path.isNullOrEmpty())

        val dict = DictionaryDownloader.installPost9(File(path!!), filesDir)

        val dir = File(dict.absolutePath())
        assertEquals(DictionaryDownloader.POST9_DICT_FILES + ".complete", dir.list()!!.toSet())
        assertEquals(103_131_410L, File(dir, "sys.dic").length())
    }

    // ---- helpers -----------------------------------------------------------

    private fun writeTarGz(entries: List<Pair<String, ByteArray?>>): File {
        val tar = ByteArrayOutputStream()
        for ((name, data) in entries) {
            val isDir = data == null
            tar.write(header(name, data?.size ?: 0, if (isDir) '5' else '0'))
            if (data != null) {
                tar.write(data)
                tar.write(ByteArray((512 - data.size % 512) % 512))
            }
        }
        tar.write(ByteArray(1024))
        val file = File(filesDir.parentFile, "post9-${System.nanoTime()}.tar.gz")
        file.deleteOnExit()
        GZIPOutputStream(file.outputStream()).use { it.write(tar.toByteArray()) }
        return file
    }

    private fun header(name: String, size: Int, type: Char): ByteArray {
        val h = ByteArray(512)
        fun put(offset: Int, text: String) {
            val bytes = text.toByteArray(Charsets.US_ASCII)
            System.arraycopy(bytes, 0, h, offset, bytes.size)
        }
        require(name.length < 100)
        put(0, name)
        put(100, "0000644\u0000")
        put(108, "0000000\u0000")
        put(116, "0000000\u0000")
        put(124, "%011o\u0000".format(size))
        put(136, "00000000000\u0000")
        put(148, "        ")
        h[156] = type.code.toByte()
        put(257, "ustar\u000000")
        val checksum = h.sumOf { it.toInt() and 0xff }
        put(148, "%06o\u0000 ".format(checksum))
        return h
    }

    private fun sha256(file: File): String =
        MessageDigest.getInstance("SHA-256").digest(file.readBytes())
            .joinToString("") { "%02x".format(it) }
}
