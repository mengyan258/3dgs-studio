package com.cxkf.capture.plugin

import android.app.Activity
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageFormat
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.ExifInterface
import android.media.Image
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.os.SystemClock
import android.view.View
import app.tauri.plugin.JSObject
import com.google.ar.core.Anchor
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Camera
import com.google.ar.core.CameraConfigFilter
import com.google.ar.core.Config
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.Point
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.NotYetAvailableException
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.abs
import kotlin.math.hypot

internal class ArCaptureView private constructor(
    private val host: Activity,
    private val session: Session,
    private val orbit: Boolean,
) : GLSurfaceView(host), GLSurfaceView.Renderer {
    companion object {
        fun open(host: Activity, scene: String): ArCaptureView? {
            val apk = ArCoreApk.getInstance()
            if (apk.checkAvailability(host) != ArCoreApk.Availability.SUPPORTED_INSTALLED) return null
            if (apk.requestInstall(host, false) != ArCoreApk.InstallStatus.INSTALLED) return null
            val session = Session(host)
            try {
                val camera = session.getSupportedCameraConfigs(CameraConfigFilter(session))
                    .maxByOrNull { it.imageSize.width.toLong() * it.imageSize.height }
                // Keep full-resolution CameraX capture where spatial mode only offers VGA images.
                if (camera == null || maxOf(camera.imageSize.width, camera.imageSize.height) < 1280) {
                    session.close()
                    return null
                }
                session.cameraConfig = camera
                session.configure(Config(session).apply {
                    focusMode = Config.FocusMode.AUTO
                    planeFindingMode = Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL
                })
                session.resume()
                return ArCaptureView(host, session, scene == "object")
            } catch (error: Exception) {
                session.close()
                throw error
            }
        }
    }

    private data class Shot(val file: File, val requestedUs: Long, val callback: (Result<JSObject>) -> Unit)
    private data class SavedPose(val name: String, val position: FloatArray)
    private data class ProjectedMarker(val x: Float, val y: Float, val inView: Boolean)
    private data class Overlay(val subject: ProjectedMarker?, val next: ProjectedMarker?)

    private val worker = Executors.newSingleThreadExecutor()
    private val shot = AtomicReference<Shot?>(null)
    private val sample = AtomicReference<JSObject?>(null)
    private val pendingPose = AtomicReference<SavedPose?>(null)
    private val committed = AtomicReference<FloatArray?>(null)
    private val guidanceOverlay = AtomicReference(Overlay(null, null))
    @Volatile private var stopped = false
    @Volatile var failure: String? = null
        private set
    private var background: ArCameraBackground? = null
    private var surfaceWidth = 0
    private var surfaceHeight = 0
    private var surfaceRotation = -1
    private var geometryPending = true
    private var lastSampleUs = 0L
    private var anchor: Anchor? = null
    private val projection = FloatArray(16)
    private val viewMatrix = FloatArray(16)
    private val viewProjection = FloatArray(16)

    val markers = object : View(host) {
        private val density = resources.displayMetrics.density
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            textAlign = Paint.Align.CENTER
            strokeWidth = 2 * density
        }
        override fun onDraw(canvas: Canvas) {
            val state = guidanceOverlay.get()
            val center = width / 2f
            paint.style = Paint.Style.FILL
            paint.textSize = 16 * density
            paint.color = Color.WHITE
            val subject = state.subject
            if (subject?.inView == true) {
                paint.style = Paint.Style.STROKE
                canvas.drawCircle(subject.x, subject.y, 8 * density, paint)
            }
            val next = state.next
            if (next != null) {
                paint.color = 0xFF77F4CB.toInt()
                val x = next.x.coerceIn(24 * density, (width - 24 * density).coerceAtLeast(24 * density))
                val y = next.y.coerceIn(65 * density, (height - 24 * density).coerceAtLeast(65 * density))
                paint.style = Paint.Style.STROKE
                canvas.drawCircle(x, y, 17 * density, paint)
                paint.style = Paint.Style.FILL
                canvas.drawText(if (next.inView) "●" else if (x < center) "‹" else "›", x, y + 5 * density, paint)
            }
        }
    }

    init {
        setEGLContextClientVersion(2)
        setRenderer(this)
    }

    fun takeSample(): JSObject? = sample.getAndSet(null)

    fun capture(file: File, callback: (Result<JSObject>) -> Unit) {
        if (stopped || failure != null || !shot.compareAndSet(null,
                Shot(file, SystemClock.elapsedRealtimeNanos() / 1000, callback))) {
            callback(Result.failure(IllegalStateException("空间相机暂未就绪")))
        }
    }

    fun commit(name: String) {
        val saved = pendingPose.get() ?: return
        if (saved.name == name && pendingPose.compareAndSet(saved, null)) committed.set(saved.position)
    }

    fun stop() {
        stopped = true
        onPause()
        failPending("CAMERA_INTERRUPTED: 空间相机已关闭")
        anchor?.detach()
        anchor = null
        session.pause()
        worker.execute { session.close() }
        worker.shutdown()
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        try {
            background = ArCameraBackground().also { session.setCameraTextureName(it.texture) }
        } catch (error: Exception) {
            failure = error.message ?: "无法初始化 AR 预览"
        }
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        surfaceWidth = width
        surfaceHeight = height
        geometryPending = true
        GLES20.glViewport(0, 0, width, height)
    }

    override fun onDrawFrame(gl: GL10?) {
        if (stopped || failure != null || surfaceWidth == 0 || surfaceHeight == 0) return
        try {
            val rotation = display?.rotation ?: 0
            if (geometryPending || rotation != surfaceRotation) {
                session.setDisplayGeometry(rotation, surfaceWidth, surfaceHeight)
                surfaceRotation = rotation
                geometryPending = false
            }
            val frame = session.update()
            if (frame.timestamp == 0L) return
            background?.draw(frame)
            val camera = frame.camera
            val tracking = camera.trackingState == TrackingState.TRACKING
            val position = camera.pose.translation
            updateMarkers(frame, camera, tracking)
            val nowUs = SystemClock.elapsedRealtimeNanos() / 1000
            var request = shot.get()
            if (request != null && nowUs - request.requestedUs > 1_500_000) {
                failPending("尚未取得可用的空间相机图像")
                request = null
            }
            if (nowUs - lastSampleUs < 200_000 && request == null) return
            try {
                frame.acquireCameraImage().use { image ->
                    val imageRotation = imageRotation(frame)
                    if (nowUs - lastSampleUs >= 200_000) {
                        lastSampleUs = nowUs
                        val luma = image.planes[0]
                        sample.set(sampleLuma(image.cropRect, luma.buffer, luma.rowStride, luma.pixelStride, imageRotation, nowUs).apply {
                            put("spatialTracking", tracking)
                            committed.get()?.let { previous ->
                                val horizontal = hypot(position[0] - previous[0], position[2] - previous[2])
                                put("spatialDisplacementM", hypot(horizontal, position[1] - previous[1]).toDouble())
                            }
                        })
                    }
                    if (request != null && shot.compareAndSet(request, null)) {
                        saveImage(request, image, imageRotation, nowUs, if (tracking) position else null)
                    }
                }
            } catch (_: NotYetAvailableException) {
                // ARCore delivers CPU images separately. Try the next frame.
            }
        } catch (error: Exception) {
            failure = error.message ?: "空间相机中断"
            failPending("AR_PREVIEW_UNAVAILABLE: 空间相机中断")
        }
    }

    private fun failPending(message: String) {
        val pending = shot.getAndSet(null) ?: return
        host.runOnUiThread { pending.callback(Result.failure(IllegalStateException(message))) }
    }

    private fun imageRotation(frame: Frame): Int {
        val points = FloatArray(4)
        frame.transformCoordinates2d(Coordinates2d.IMAGE_NORMALIZED,
            floatArrayOf(0.4f, 0.5f, 0.6f, 0.5f), Coordinates2d.VIEW_NORMALIZED, points)
        val dx = points[2] - points[0]
        val dy = points[3] - points[1]
        return if (abs(dx) >= abs(dy)) {
            if (dx >= 0) 0 else 180
        } else {
            if (dy >= 0) 90 else 270
        }
    }

    private fun saveImage(request: Shot, image: Image, rotation: Int, timeUs: Long, position: FloatArray?) {
        val copied = runCatching { copyNv21(image) }
        val width = image.width
        val height = image.height
        worker.execute {
            val result = runCatching {
                check(!stopped) { "CAMERA_INTERRUPTED: 空间相机已关闭" }
                val bytes = copied.getOrThrow()
                request.file.outputStream().use {
                    check(YuvImage(bytes, ImageFormat.NV21, width, height, null)
                        .compressToJpeg(Rect(0, 0, width, height), 95, it)) { "空间取景照片编码失败" }
                }
                ExifInterface(request.file.absolutePath).apply {
                    val orientation = when (rotation) {
                        90 -> ExifInterface.ORIENTATION_ROTATE_90
                        180 -> ExifInterface.ORIENTATION_ROTATE_180
                        270 -> ExifInterface.ORIENTATION_ROTATE_270
                        else -> ExifInterface.ORIENTATION_NORMAL
                    }
                    setAttribute(ExifInterface.TAG_ORIENTATION, orientation.toString())
                    saveAttributes()
                }
                position?.let { pendingPose.set(SavedPose(request.file.name, it)) }
                JSObject().apply { put("tUs", timeUs); put("arCapture", true) }
            }
            host.runOnUiThread {
                if (stopped || result.isFailure) request.file.delete()
                request.callback(if (stopped) {
                    Result.failure(IllegalStateException("CAMERA_INTERRUPTED: 空间相机已关闭"))
                } else result)
            }
        }
    }

    private fun copyNv21(image: Image): ByteArray {
        require(image.format == ImageFormat.YUV_420_888)
        val width = image.width
        val height = image.height
        require(width % 2 == 0 && height % 2 == 0)
        val output = ByteArray(width * height * 3 / 2)
        val y = image.planes[0]
        val buffer = y.buffer.duplicate()
        val base = buffer.position()
        for (row in 0 until height) {
            buffer.position(base + row * y.rowStride)
            buffer.get(output, row * width, width)
        }
        val u = image.planes[1]
        val v = image.planes[2]
        val uBuffer = u.buffer
        val vBuffer = v.buffer
        var cursor = width * height
        for (row in 0 until height / 2) {
            for (column in 0 until width / 2) {
                output[cursor++] = vBuffer.get(vBuffer.position() + row * v.rowStride + column * v.pixelStride)
                output[cursor++] = uBuffer.get(uBuffer.position() + row * u.rowStride + column * u.pixelStride)
            }
        }
        return output
    }

    private fun updateMarkers(frame: Frame, camera: Camera, tracking: Boolean) {
        if (!tracking) {
            guidanceOverlay.set(Overlay(null, null))
            markers.postInvalidate()
            return
        }
        if (orbit && (anchor == null || anchor?.trackingState == TrackingState.STOPPED)) {
            anchor?.detach()
            anchor = frame.hitTest(surfaceWidth / 2f, surfaceHeight / 2f).firstOrNull { hit ->
                hit.distance in 0.25f..5f && when (val trackable = hit.trackable) {
                    is Plane -> trackable.isPoseInPolygon(hit.hitPose)
                    is Point -> trackable.orientationMode == Point.OrientationMode.ESTIMATED_SURFACE_NORMAL
                    else -> false
                }
            }?.createAnchor()
        }
        camera.getProjectionMatrix(projection, 0, 0.05f, 100f)
        camera.getViewMatrix(viewMatrix, 0)
        Matrix.multiplyMM(viewProjection, 0, projection, 0, viewMatrix, 0)

        val center = anchor?.takeIf { it.trackingState == TrackingState.TRACKING }?.pose?.translation
        val previous = committed.get()
        val next = if (previous != null && center != null) {
            // Keep the next angular viewpoint relative to the last committed camera position.
            val x = previous[0] - center[0]
            val z = previous[2] - center[2]
            val angle = Math.toRadians(15.0)
            val c = kotlin.math.cos(angle).toFloat()
            val s = kotlin.math.sin(angle).toFloat()
            project(floatArrayOf(center[0] + x * c - z * s, previous[1], center[2] + x * s + z * c))
        } else null
        guidanceOverlay.set(Overlay(center?.let(::project), next))
        markers.postInvalidate()
    }

    private fun project(world: FloatArray): ProjectedMarker {
        val clip = FloatArray(4)
        Matrix.multiplyMV(clip, 0, viewProjection, 0, floatArrayOf(world[0], world[1], world[2], 1f), 0)
        val inFront = clip[3] > 0.05f
        val scale = abs(clip[3]).coerceAtLeast(0.05f)
        val x = clip[0] / scale
        val y = clip[1] / scale
        val depth = clip[2] / scale
        return ProjectedMarker(
            (x + 1) * surfaceWidth / 2f,
            (1 - y) * surfaceHeight / 2f,
            inFront && x in -1f..1f && y in -1f..1f && depth in -1f..1f,
        )
    }
}
