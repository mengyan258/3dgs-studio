package com.cxkf.capture.plugin

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.ExifInterface
import app.tauri.plugin.JSObject
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.abs

/** One full-resolution candidate in memory. Camera buffers are released by
 * their caller immediately; JPEG encoding runs on a separate executor. */
internal class KeyframeSelector {
    data class Plane(val buffer: ByteBuffer, val rowStride: Int, val pixelStride: Int)
    data class Candidate(
        val width: Int,
        val height: Int,
        val rotation: Int,
        val geometry: JSObject,
        val nv21: ByteArray,
        val signature: IntArray,
        val score: Double,
        val receivedNs: Long,
        val depth: DepthPacket?,
    ) {
        fun writeJpeg(target: File) {
            target.outputStream().use { stream ->
                check(YuvImage(nv21, ImageFormat.NV21, width, height, null)
                    .compressToJpeg(Rect(0, 0, width, height), 95, stream)) { "关键帧编码失败" }
            }
            if (rotation != 0) {
                val orientation = when (rotation) {
                    90 -> ExifInterface.ORIENTATION_ROTATE_90
                    180 -> ExifInterface.ORIENTATION_ROTATE_180
                    else -> ExifInterface.ORIENTATION_ROTATE_270
                }
                ExifInterface(target.absolutePath).apply {
                    setAttribute(ExifInterface.TAG_ORIENTATION, orientation.toString())
                    saveAttributes()
                }
            }
        }
    }

    private var collecting = false
    private var lastOfferedNs = 0L
    private var firstCandidateNs = 0L
    private var lastAcceptedNs = 0L
    private var previousView: IntArray? = null
    private var previousSample: IntArray? = null
    private var best: Candidate? = null

    @Synchronized
    fun setCollecting(enabled: Boolean, reset: Boolean = false) {
        collecting = enabled
        if (!enabled || reset) {
            best = null
            previousSample = null
            lastOfferedNs = 0
            firstCandidateNs = 0
        }
        if (reset) {
            previousView = null
            lastAcceptedNs = 0
        }
    }

    @Synchronized
    fun offer(
        timestampNs: Long,
        width: Int,
        height: Int,
        rotation: Int,
        planes: List<Plane>,
        depth: (() -> DepthPacket?)? = null,
        calibration: () -> JSObject,
    ) {
        if (!collecting || timestampNs <= 0 || timestampNs - lastOfferedNs < 95_000_000L) return
        val receivedNs = android.os.SystemClock.elapsedRealtimeNanos()
        lastOfferedNs = timestampNs
        if (width % 2 != 0 || height % 2 != 0 || planes.size != 3) return
        val y = planes[0]
        // Pool small patches before comparison. A single pixel per cell is
        // very sensitive to autofocus, sensor noise and subpixel hand tremor.
        val cols = 72
        val rows = 64
        val luma = IntArray(cols * rows)
        val signature = IntArray(9 * 8)
        val base = y.buffer.position()
        val dx = width / (cols * 4)
        val dy = height / (rows * 4)
        for (row in 0 until rows) {
            val cy = (2 * row + 1) * height / (2 * rows)
            for (col in 0 until cols) {
                val cx = (2 * col + 1) * width / (2 * cols)
                var sum = 0
                for (sy in -1..1) {
                    val offset = base + (cy + sy * dy) * y.rowStride
                    for (sx in -1..1) {
                        sum += y.buffer.get(offset + (cx + sx * dx) * y.pixelStride).toInt() and 255
                    }
                }
                val level = (sum + 4) / 9
                luma[row * cols + col] = level
                signature[(row / 8) * 9 + col / 8] += level
            }
        }
        for (i in signature.indices) signature[i] = (signature[i] + 32) / 64
        val last = previousSample
        previousSample = signature
        if (last == null || difference(last, signature) > 18.0) return
        val clipped = luma.count { it <= 20 || it >= 237 }.toDouble() / luma.size
        if (clipped > 0.88) return
        val previous = previousView
        if (previous != null && !isNewView(previous, signature)) return
        if (timestampNs - lastAcceptedNs < 600_000_000L) return
        var edges = 0.0
        for (row in 1 until rows - 1) {
            for (col in 1 until cols - 1) {
                val i = row * cols + col
                edges += abs(4 * luma[i] - luma[i - 1] - luma[i + 1] - luma[i - cols] - luma[i + cols])
            }
        }
        val score = edges / ((cols - 2) * (rows - 2)) * (1 - clipped)
        if (score < 2.0 || score <= (best?.score ?: 0.0)) return
        val geometry = calibration().apply {
            put("timestampNs", timestampNs)
            put("width", width)
            put("height", height)
            put("rotationDegrees", rotation)
        }
        val bytes = copyNv21(width, height, planes)
        if (best == null) firstCandidateNs = timestampNs
        best = Candidate(width, height, rotation, geometry, bytes, signature, score, receivedNs, depth?.invoke())
    }

    @Synchronized
    fun take(): Candidate? {
        val candidate = best ?: return null
        if (!collecting || lastOfferedNs - firstCandidateNs < 220_000_000L) return null
        best = null
        previousView = candidate.signature
        lastAcceptedNs = candidate.geometry.getLong("timestampNs")
        return candidate
    }

    private fun difference(a: IntArray, b: IntArray): Double {
        val bias = (b.sum() - a.sum()).toDouble() / a.size
        var error = 0.0
        for (i in a.indices) error += abs(b[i] - a[i] - bias)
        return error / a.size
    }

    private fun isNewView(a: IntArray, b: IntArray): Boolean {
        if (difference(a, b) < 6.0) return false
        // Match the 9x8 horizontal gradient used in the final quality check.
        // Ignore weak sign flips from nearly flat regions.
        var flips = 0
        for (row in 0 until 8) {
            for (col in 0 until 8) {
                val i = row * 9 + col
                val before = a[i] - a[i + 1]
                val after = b[i] - b[i + 1]
                if ((before > 0) != (after > 0) && abs(before - after) >= 5) flips++
            }
        }
        return flips >= 6
    }

    private fun copyNv21(width: Int, height: Int, planes: List<Plane>): ByteArray {
        val out = ByteArray(width * height * 3 / 2)
        val y = planes[0]
        val yBuffer = y.buffer.duplicate()
        val yBase = yBuffer.position()
        for (row in 0 until height) {
            yBuffer.position(yBase + row * y.rowStride)
            yBuffer.get(out, row * width, width)
        }
        val u = planes[1]
        val v = planes[2]
        val uBase = u.buffer.position()
        val vBase = v.buffer.position()
        var output = width * height
        for (row in 0 until height / 2) {
            val uStart = uBase + row * u.rowStride
            val vStart = vBase + row * v.rowStride
            for (col in 0 until width / 2) {
                out[output++] = v.buffer.get(vStart + col * v.pixelStride)
                out[output++] = u.buffer.get(uStart + col * u.pixelStride)
            }
        }
        return out
    }
}
