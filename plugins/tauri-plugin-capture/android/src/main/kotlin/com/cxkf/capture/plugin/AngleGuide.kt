package com.cxkf.capture.plugin

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.view.View
import kotlin.math.acos
import kotlin.math.roundToInt

/** Relative optical-axis rotation only. Roll and translation do not count as view changes. */
internal class AngleGuide(context: Context) : View(context), SensorEventListener {
    private val manager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val matrix = FloatArray(9)
    private val dp = resources.displayMetrics.density
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        strokeWidth = 2 * dp
    }
    private var ready = false
    private var reference: FloatArray? = null
    private var angle = 0

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        val sensor = manager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
            ?: manager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
        if (sensor != null) manager.registerListener(this, sensor, SensorManager.SENSOR_DELAY_UI)
    }

    override fun onDetachedFromWindow() {
        manager.unregisterListener(this)
        super.onDetachedFromWindow()
    }

    fun direction() = if (ready) floatArrayOf(matrix[2], matrix[5], matrix[8]) else null

    fun markShot(axis: FloatArray?) {
        reference = axis
        angle = 0
        invalidate()
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    override fun onSensorChanged(event: SensorEvent) {
        SensorManager.getRotationMatrixFromVector(matrix, event.values)
        val next = reference?.let {
            val dot = it[0] * matrix[2] + it[1] * matrix[5] + it[2] * matrix[8]
            Math.toDegrees(acos(dot.coerceIn(-1f, 1f).toDouble())).roundToInt()
        } ?: 0
        if (!ready || next != angle) invalidate()
        ready = true
        angle = next
    }

    override fun onDraw(canvas: Canvas) {
        val x = width / 2f
        val y = height / 2f
        val r = 20 * dp
        paint.style = Paint.Style.STROKE
        paint.color = Color.WHITE
        paint.setShadowLayer(3 * dp, 0f, dp, Color.BLACK)
        canvas.drawCircle(x, y, r, paint)
        canvas.drawPoint(x, y, paint)
        paint.clearShadowLayer()
        if (reference != null) {
            paint.color = if (angle > 15) Color.YELLOW else 0xFF77F4CB.toInt()
            canvas.drawArc(x-r, y-r, x+r, y+r, -90f, 24f * angle.coerceAtMost(15), false, paint)
        }
    }
}
