package com.cxkf.capture.plugin

import android.graphics.Rect
import app.tauri.plugin.JSArray
import app.tauri.plugin.JSObject
import java.nio.ByteBuffer

internal fun sampleLuma(
    crop: Rect,
    buffer: ByteBuffer,
    rowStride: Int,
    pixelStride: Int,
    rotation: Int,
    nowUs: Long,
    pool: Boolean = false,
): JSObject {
    val size = minOf(crop.width(), crop.height())
    val left = crop.left + (crop.width() - size) / 2
    val top = crop.top + (crop.height() - size) / 2
    val side = 120
    val last = side - 1
    // Avoid aliasing fine texture into unrelated patches between 12 MP frames.
    val radius = if (pool) size / (side * 3) else 0
    val dx = radius * pixelStride
    val dy = radius * rowStride
    val luma = JSArray()
    for (y in 0 until side) {
        for (x in 0 until side) {
            val sx = when (rotation) {
                90 -> y
                180 -> last - x
                270 -> last - y
                else -> x
            }
            val sy = when (rotation) {
                90 -> last - x
                180 -> last - y
                270 -> x
                else -> y
            }
            val sourceX = left + (2 * sx + 1) * size / (2 * side)
            val sourceY = top + (2 * sy + 1) * size / (2 * side)
            val offset = buffer.position() + sourceY * rowStride + sourceX * pixelStride
            if (radius == 0) {
                luma.put(buffer.get(offset).toInt() and 0xff)
            } else {
                var sum = 0
                for (j in -1..1) {
                    val row = offset + j * dy
                    sum += buffer.get(row - dx).toInt() and 255
                    sum += buffer.get(row).toInt() and 255
                    sum += buffer.get(row + dx).toInt() and 255
                }
                luma.put((sum + 4) / 9)
            }
        }
    }
    return JSObject().apply {
        put("width", side)
        put("height", side)
        put("luma", luma)
        put("tUs", nowUs)
        val rotated = rotation == 90 || rotation == 270
        val width = if (rotated) crop.height() else crop.width()
        val height = if (rotated) crop.width() else crop.height()
        put("featureAspect", width.toDouble() / height)
    }
}
