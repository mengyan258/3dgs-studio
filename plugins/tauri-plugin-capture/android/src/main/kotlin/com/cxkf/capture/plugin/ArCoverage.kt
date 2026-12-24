package com.cxkf.capture.plugin

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.roundToInt

/** Per-tracking-segment estimates, confined to the AR render thread. A cloud ID
 * in the camera frustum is a visibility hint, not proof of surface coverage. */
internal class ArCoverage {
    data class Point(val id: Int, val xyz: FloatArray)
    data class Dot(val x: Float, val y: Float, val views: Int)
    data class Orbit(val rows: List<Int>, val current: Int, val sector: Int, val hint: String)
    private data class Observation(val points: List<Point>, val target: FloatArray?, val forward: FloatArray?)

    private val pending = linkedMapOf<Long, Observation>()
    private val observations = linkedMapOf<Int, MutableList<FloatArray>>()
    private val rings = IntArray(3)
    private var lastSector: Int? = null
    private var direction = 1

    fun reset() {
        observations.clear()
        pending.clear()
        rings.fill(0)
        lastSector = null
        direction = 1
    }

    fun remember(timestamp: Long, visible: List<Point>, target: FloatArray?, forward: FloatArray?) {
        // Multiple candidates may be discarded while encoding or verifying one frame.
        pending[timestamp] = Observation(visible, target, forward)
        if (pending.size > 96) pending.remove(pending.keys.first())
    }

    fun commit(timestamp: Long, position: FloatArray): FloatArray? {
        val seen = pending.remove(timestamp) ?: return null
        seen.target?.let { center ->
            val sector = sector(center, position)
            val row = row(center, position)
            rings[row] = rings[row] or (1 shl sector)
            lastSector?.let { previous ->
                val delta = (sector - previous + SECTORS) % SECTORS
                if (delta in 1..4) direction = 1
                if (delta >= SECTORS - 4) direction = -1
            }
            lastSector = sector
        }
        for (point in seen.points) {
            val origins = observations.getOrPut(point.id) { mutableListOf() }
            if (origins.size < 3 && origins.all { distinctView(it, position, point.xyz) }) {
                origins.add(position)
            }
        }
        while (observations.size > 6144) observations.remove(observations.keys.first())
        return seen.forward
    }

    private fun distinctView(a: FloatArray, b: FloatArray, point: FloatArray): Boolean {
        // Reject camera jitter and straight-in motion along the same viewing ray.
        var dot = 0f
        var lenA = 0f
        var lenB = 0f
        var baseline = 0f
        for (i in 0..2) {
            val x = a[i] - point[i]
            val y = b[i] - point[i]
            dot += x * y
            lenA += x * x
            lenB += y * y
            baseline += (x - y) * (x - y)
        }
        return baseline >= 0.01f && lenA > 0 && lenB > 0 &&
            dot < 0.9962f * kotlin.math.sqrt(lenA * lenB) // 5° between viewing rays
    }

    fun views(id: Int) = observations[id]?.size ?: 0

    /** Recommend a side-step toward a visible cluster of under-observed features.
     * No prediction is made for unseen rooms or blank regions. */
    fun spaceHint(dots: List<Dot>, width: Int, height: Int): String? {
        if (dots.size < 6 || observations.isEmpty()) return null
        var x = 0f
        var y = 0f
        var weight = 0
        for (p in dots) {
            val w = 3 - p.views
            x += p.x * w
            y += p.y * w
            weight += w
        }
        if (weight < 6) return null
        val dx = x / (weight * width) - 0.5f
        val dy = y / (weight * height) - 0.5f
        return when {
            abs(dy) > abs(dx) && dy < -0.12f -> "略抬镜头，侧移补拍上方"
            abs(dy) > abs(dx) && dy > 0.12f -> "略低镜头，侧移补拍下方"
            dx < -0.10f -> "向左侧移，补拍左侧"
            dx > 0.10f -> "向右侧移，补拍右侧"
            else -> "侧移补拍浅色区域"
        }
    }

    private fun sector(center: FloatArray, position: FloatArray): Int {
        val angle = atan2(position[0] - center[0], position[2] - center[2])
        return ((angle * SECTORS / (2 * PI)).roundToInt() + SECTORS) % SECTORS
    }

    private fun row(center: FloatArray, position: FloatArray): Int {
        val horizontal = hypot(position[0] - center[0], position[2] - center[2])
        val dy = position[1] - center[1]
        return when {
            dy > horizontal * 0.27f -> 0 // more than 15° above the point of aim
            dy < -horizontal * 0.27f -> 2
            else -> 1
        }
    }

    fun orbit(center: FloatArray, position: FloatArray, inView: Boolean): Orbit {
        val row = row(center, position)
        val sector = sector(center, position)
        val complete = (1 shl SECTORS) - 1
        val hint = when {
            !inView -> "让定位点回到画面"
            lastSector == null -> "对准主体，稳住手机"
            rings[row] != complete -> {
                fun missing(step: Int) = (1..SECTORS).first { k ->
                    val next = (sector + k * step + SECTORS) % SECTORS
                    rings[row] and (1 shl next) == 0
                }
                val step = if (missing(direction) <= missing(-direction)) direction else -direction
                if (step > 0) "向右绕拍" else "向左绕拍"
            }
            rings[1] != complete -> "回到平视高度补拍"
            rings[0] != complete -> "抬高手机俯拍"
            rings[2] != complete -> "降低手机仰拍"
            else -> "三圈已走过，检查细节"
        }
        return Orbit(rings.toList(), row, sector, hint)
    }

    companion object {
        const val SECTORS = 24
    }
}
