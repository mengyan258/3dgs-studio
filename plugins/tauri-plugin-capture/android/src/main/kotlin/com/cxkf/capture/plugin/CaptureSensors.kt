package com.cxkf.capture.plugin

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.os.Build
import app.tauri.plugin.JSObject
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import com.google.ar.core.ImageMetadata
import org.json.JSONArray
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Keep the Android reference enum. Only the GYROSCOPE reference is an IMU extrinsic. */
internal class LensCalibration(private val info: CameraCharacteristics) {
    val intrinsics = info.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
    fun attach(out: JSObject) {
        out.put("cameraRealtime", info.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) ==
            CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME)
        out.putVector("sensorIntrinsics", intrinsics, 5)
        if (Build.VERSION.SDK_INT >= 28) {
            out.putVector("distortion", info.get(CameraCharacteristics.LENS_DISTORTION), 5)
            val reference = info.get(CameraCharacteristics.LENS_POSE_REFERENCE)
            val rotation = info.get(CameraCharacteristics.LENS_POSE_ROTATION)
            val translation = info.get(CameraCharacteristics.LENS_POSE_TRANSLATION)
            if (reference != null && rotation?.size == 4 && translation?.size == 3 &&
                rotation.all { it.isFinite() } && translation.all { it.isFinite() }) {
                out.put("lensPoseReference", reference)
                out.putVector("lensRotationXyzw", rotation, 4)
                out.putVector("lensTranslationM", translation, 3)
            }
        }
    }
}

/** Match actual exposure results by timestamp. Never substitute a nearby request. */
internal class ExposureResults : CameraCaptureSession.CaptureCallback() {
    private val recent = linkedMapOf<Long, TotalCaptureResult>()

    @Synchronized
    override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
        val timestamp = result[CaptureResult.SENSOR_TIMESTAMP] ?: return
        recent[timestamp] = result
        if (recent.size > 64) recent.remove(recent.keys.first())
    }

    @Synchronized
    fun attach(timestamp: Long, out: JSObject) {
        val result = recent.remove(timestamp) ?: return
        out.put("exposureNs", result[CaptureResult.SENSOR_EXPOSURE_TIME]?.takeIf { it > 0 })
        out.put("iso", result[CaptureResult.SENSOR_SENSITIVITY]?.takeIf { it > 0 })
        out.put("aperture", result[CaptureResult.LENS_APERTURE]?.takeIf { it.isFinite() && it > 0 })
        out.put("focalMm", result[CaptureResult.LENS_FOCAL_LENGTH]?.takeIf { it.isFinite() && it > 0 })
        out.put("awbMode", result[CaptureResult.CONTROL_AWB_MODE])
        result[CaptureResult.COLOR_CORRECTION_GAINS]?.let {
            val gains = listOf(it.red, it.greenEven, it.greenOdd, it.blue)
            if (gains.all { v -> v.isFinite() && v > 0 }) out.put("gainsRggb", JSONArray(gains))
        }
        if (Build.VERSION.SDK_INT >= 28) {
            out.put("distortionCorrectionMode", result[CaptureResult.DISTORTION_CORRECTION_MODE])
            result[CaptureResult.LENS_DISTORTION]?.let { out.putVector("distortion", it, 5) }
        }
    }
}

internal fun JSObject.putVector(key: String, values: FloatArray?, size: Int) {
    if (values != null && values.size == size && values.all { it.isFinite() }) put(key, JSONArray(values.toList()))
}

internal fun arExposure(frame: Frame): JSObject {
    val out = JSObject()
    val info = runCatching { frame.imageMetadata }.getOrNull() ?: return out
    runCatching { info.getLong(ImageMetadata.SENSOR_EXPOSURE_TIME) }.getOrNull()?.takeIf { it > 0 }?.let { out.put("exposureNs", it) }
    runCatching { info.getInt(ImageMetadata.SENSOR_SENSITIVITY) }.getOrNull()?.takeIf { it > 0 }?.let { out.put("iso", it) }
    runCatching { info.getFloat(ImageMetadata.LENS_APERTURE) }.getOrNull()?.takeIf { it.isFinite() && it > 0 }?.let { out.put("aperture", it) }
    runCatching { info.getFloat(ImageMetadata.LENS_FOCAL_LENGTH) }.getOrNull()?.takeIf { it.isFinite() && it > 0 }?.let { out.put("focalMm", it) }
    runCatching { info.getByte(ImageMetadata.CONTROL_AWB_MODE) }.getOrNull()?.let { out.put("awbMode", it.toInt() and 255) }
    runCatching { info.getFloatArray(ImageMetadata.COLOR_CORRECTION_GAINS) }.getOrNull()
        ?.takeIf { it.all { v -> v > 0 } }?.let { out.putVector("gainsRggb", it, 4) }
    return out
}

internal data class DepthPacket(val description: JSObject, val bytes: ByteArray) {
    companion object {
        fun acquire(frame: Frame, w: Int, h: Int): DepthPacket? = runCatching {
            frame.acquireRawDepthImage16Bits().use { depth ->
                frame.acquireRawDepthConfidenceImage().use { confidence ->
                    val width = depth.width
                    val height = depth.height
                    if (width !in 1..2048 || height !in 1..2048 || depth.timestamp <= 0 ||
                        confidence.width != width || confidence.height != height ||
                        depth.timestamp != confidence.timestamp) return null
                    val uv = FloatArray(8)
                    frame.transformCoordinates2d(Coordinates2d.IMAGE_PIXELS,
                        floatArrayOf(0f, 0f, w.toFloat(), 0f, 0f, h.toFloat(), w.toFloat(), h.toFloat()),
                        Coordinates2d.TEXTURE_NORMALIZED, uv)
                    if (!uv.all { it.isFinite() }) return null
                    val bytes = ByteArray(width * height * 3)
                    var dst = 0
                    fun copy(plane: android.media.Image.Plane, stride: Int) {
                        val buf = plane.buffer.duplicate()
                        val base = buf.position()
                        for (y in 0 until height) {
                            val start = base + y * plane.rowStride
                            if (plane.pixelStride == stride) {
                                buf.position(start)
                                buf.get(bytes, dst, width * stride)
                                dst += width * stride
                            } else for (x in 0 until width) {
                                val offset = start + x * plane.pixelStride
                                repeat(stride) { bytes[dst++] = buf.get(offset + it) }
                            }
                        }
                    }
                    copy(depth.planes[0], 2)
                    copy(confidence.planes[0], 1)
                    DepthPacket(JSObject().apply {
                        put("width", width)
                        put("height", height)
                        put("timestampNs", depth.timestamp)
                        put("uv", JSONArray(uv.toList()))
                    }, bytes)
                }
            }
        }.getOrNull()
    }
}

/** Bounded windows ending at the selected frame. Sensor time is elapsedRealtimeNanos. */
internal class MotionRecorder(context: Context) : SensorEventListener {
    private val manager = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
    private data class Sample(val time: Long, val x: Float, val y: Float, val z: Float)
    private val accel = ArrayDeque<Sample>()
    private val gyro = ArrayDeque<Sample>()
    private var truncated = false
    private var active = false

    @Synchronized
    fun enable(enabled: Boolean) {
        if (active == enabled) return
        active = enabled
        if (!enabled) {
            manager?.unregisterListener(this)
            accel.clear()
            gyro.clear()
            truncated = false
            return
        }
        for (kind in listOf(Sensor.TYPE_ACCELEROMETER, Sensor.TYPE_GYROSCOPE)) {
            runCatching { manager?.getDefaultSensor(kind)?.let { manager.registerListener(this, it, 10_000) } }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    @Synchronized
    override fun onSensorChanged(event: SensorEvent) {
        if (!active || event.values.size < 3 || event.timestamp <= 0) return
        val queue = if (event.sensor.type == Sensor.TYPE_ACCELEROMETER) accel else gyro
        val (x, y, z) = event.values
        if (!x.isFinite() || !y.isFinite() || !z.isFinite() || event.timestamp <= (queue.lastOrNull()?.time ?: 0L)) return
        if (queue.size >= 4096) {
            queue.removeFirst()
            truncated = true
        }
        queue.addLast(Sample(event.timestamp, x, y, z))
    }

    @Synchronized
    fun drain(until: Long, depth: DepthPacket?): SensorPacket? {
        val data = ByteBuffer.allocate((accel.size + gyro.size) * 20).order(ByteOrder.LITTLE_ENDIAN)
        fun drainQueue(queue: ArrayDeque<Sample>): Int {
            val before = data.position()
            while (queue.isNotEmpty() && queue.first().time <= until) {
                val s = queue.removeFirst()
                data.putLong(s.time).putFloat(s.x).putFloat(s.y).putFloat(s.z)
            }
            return (data.position() - before) / 20
        }
        val description = JSObject().apply {
            put("accelCount", drainQueue(accel))
            put("gyroCount", drainQueue(gyro))
            put("imuTruncated", truncated)
            depth?.let { put("depth", it.description) }
        }
        if (data.position() == 0 && depth == null) return null
        truncated = false
        return SensorPacket(description, data.array().copyOf(data.position()), depth)
    }
}

internal class SensorPacket(val layout: JSObject, val imu: ByteArray, val depth: DepthPacket?) {
    fun write(target: File) {
        target.outputStream().use { stream ->
            stream.write(imu)
            depth?.let { stream.write(it.bytes) }
        }
    }
}
