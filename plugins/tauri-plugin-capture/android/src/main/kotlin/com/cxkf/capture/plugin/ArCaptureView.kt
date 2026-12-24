package com.cxkf.capture.plugin

import android.app.Activity
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.os.SystemClock
import android.view.View
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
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
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.abs
import kotlin.math.hypot

internal class ArCaptureView private constructor(
    private val host: Activity,
    private val session: Session,
    scene: String,
    private val keyframes: KeyframeSelector,
    val depthEnabled: Boolean,
) : GLSurfaceView(host), GLSurfaceView.Renderer {
    val cameraId: String = session.cameraConfig.cameraId
    private val orbit = scene == "object"
    private val space = scene != "free" && !orbit

    companion object {
        private val trackingSegments = java.util.concurrent.atomic.AtomicInteger()
        fun open(host: Activity, scene: String, keyframes: KeyframeSelector, depth: Boolean): ArCaptureView? {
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
                val useDepth = depth && session.isDepthModeSupported(Config.DepthMode.RAW_DEPTH_ONLY)
                val config = Config(session).apply {
                    if (useDepth) depthMode = Config.DepthMode.RAW_DEPTH_ONLY
                    focusMode = Config.FocusMode.AUTO
                    planeFindingMode = Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL
                }
                val depthEnabled = try {
                    session.configure(config)
                    useDepth
                } catch (error: Exception) {
                    if (!useDepth) throw error
                    config.depthMode = Config.DepthMode.DISABLED
                    session.configure(config)
                    false
                }
                session.resume()
                return ArCaptureView(host, session, scene, keyframes, depthEnabled)
            } catch (error: Exception) {
                session.close()
                throw error
            }
        }
    }

    private data class ProjectedMarker(val x: Float, val y: Float, val inView: Boolean)
    private data class LinkAnchor(val anchor: Anchor, val label: String, val index: Int)
    private var nextLink = 0
    private data class LinkRequest(val label: String, val complete: (String?) -> Unit)
    private data class ProjectedLink(val marker: ProjectedMarker, val label: String)
    private data class Shot(val position: FloatArray, val forward: FloatArray?)
    private data class Overlay(
        val subject: ProjectedMarker? = null,
        val orbitProgress: ArCoverage.Orbit? = null,
        val points: List<ArCoverage.Dot> = emptyList(),
        val hint: String? = null,
        val links: List<ProjectedLink> = emptyList(),
        val waypoints: List<Shot> = emptyList(),
        val linkPositions: List<FloatArray> = emptyList(),
        val currentPos: FloatArray? = null,
        val currentFwdXZ: FloatArray? = null,
        val loopClosureReady: Boolean = false,
    )

    private val worker = Executors.newSingleThreadExecutor()
    private val sample = AtomicReference<JSObject?>(null)
    private val committed = AtomicReference<FloatArray?>(null)
    private val waypoints = mutableListOf<Shot>()
    private val linkAnchors = mutableListOf<LinkAnchor>()
    private val pendingLink = AtomicReference<LinkRequest?>(null)
    @Volatile private var maxDistFromStartM = 0f
    private val guidanceOverlay = AtomicReference(Overlay())
    private val coverage = ArCoverage()
    private var cloud = emptyList<ArCoverage.Point>()
    private var lastCloudNs = 0L
    private var lastOverlayNs = 0L
    private var waypointSnapshot: List<Shot> = emptyList()
    @Volatile private var collecting = false
    @Volatile private var stopped = false
    @Volatile var failure: String? = null
        private set
    private var background: ArCameraBackground? = null
    private var surfaceWidth = 0
    private var surfaceHeight = 0
    private var surfaceRotation = -1
    private var geometryPending = true
    private var lastSampleUs = 0L
    private var lastImageUs = 0L
    private var wasTracking = false
    @Volatile private var trackingSegment = 0
    private var anchor: Anchor? = null
    private val projection = FloatArray(16)
    private val viewMatrix = FloatArray(16)
    private val viewProjection = FloatArray(16)

    val markers = object : View(host) {
        private val density = resources.displayMetrics.density
        private var contentLeft = 0f
        private var contentTop = 0f
        private var contentRight = 0f
        private var contentBottom = 0f
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            textAlign = Paint.Align.CENTER
            strokeWidth = 2 * density
        }
        override fun onDraw(canvas: Canvas) {
            val state = guidanceOverlay.get()
            val insets = ViewCompat.getRootWindowInsets(this)?.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            contentLeft = (insets?.left ?: 0) + 12 * density
            contentTop = (insets?.top ?: 0) + 66 * density
            contentRight = width - (insets?.right ?: 0) - 12 * density
            contentBottom = height - (insets?.bottom ?: 0) - (if (width >= 620 * density && width > height) 70 else 120) * density
            for (dot in state.points) {
                if (dot.y !in contentTop..contentBottom ||
                    dot.x > contentRight - 165 * density && dot.y < contentTop + 140 * density) continue
                paint.style = Paint.Style.FILL
                paint.color = when (dot.views) {
                    0 -> 0xDDFFFFFF.toInt()
                    1, 2 -> 0xFFFCD34D.toInt()
                    else -> 0xFF77F4CB.toInt()
                }
                paint.alpha = 58
                canvas.drawCircle(dot.x, dot.y, 9 * density, paint)
                paint.alpha = 235
                canvas.drawCircle(dot.x, dot.y, 2.5f * density, paint)
            }
            paint.style = Paint.Style.FILL
            paint.textSize = 15 * density
            paint.color = Color.WHITE
            val subject = state.subject
            if (subject?.inView == true) {
                // The fixed reticle is in the WebView. Only draw its tracked 3D point here.
                paint.color = 0xBB07100F.toInt()
                canvas.drawCircle(subject.x, subject.y, 5 * density, paint)
                paint.color = 0xFF77F4CB.toInt()
                canvas.drawCircle(subject.x, subject.y, 3 * density, paint)
            }
            // Space mode: projected link-point anchors (doorways, corners).
            for (link in state.links) {
                val m = link.marker
                val x = m.x.coerceIn(contentLeft + 16 * density, maxOf(contentLeft + 16 * density, contentRight - 16 * density))
                val y = m.y.coerceIn(contentTop + 24 * density, maxOf(contentTop + 24 * density, contentBottom - 14 * density))
                paint.color = 0xFFFCD34D.toInt()
                paint.style = Paint.Style.STROKE
                canvas.drawCircle(x, y, 14 * density, paint)
                paint.style = Paint.Style.FILL
                canvas.drawText(if (m.inView) "◆" else if (x < width / 2f) "‹" else "›", x, y + 5 * density, paint)
                paint.textSize = 11 * density
                canvas.drawText(link.label, x, y - 18 * density, paint)
                paint.textSize = 15 * density
            }
            // Space mode: 2D top-down footprint minimap (waypoints + current pose + link anchors).
            if (!orbit && state.currentPos != null && (state.waypoints.isNotEmpty() ||
                    state.linkPositions.isNotEmpty() || state.points.isNotEmpty())) {
                drawMinimap(canvas, state)
            }
            state.orbitProgress?.let { drawOrbit(canvas, it) }
            val hint = if (state.loopClosureReady) "接近起点，补拍闭合" else state.hint
            if (hint != null) {
                paint.textSize = 11 * density
                val w = paint.measureText(hint) + 20 * density
                val top = if (orbit && state.orbitProgress != null) contentTop + 65 * density else contentTop
                val left = if (orbit) contentLeft else (contentLeft + contentRight - w) / 2f
                if (orbit || left >= contentLeft + 165 * density) {
                    paint.style = Paint.Style.FILL
                    paint.color = 0xD907100F.toInt()
                    canvas.drawRoundRect(RectF(left, top, left + w, top + 24 * density), 12 * density, 12 * density, paint)
                    paint.color = 0xFFFDE49B.toInt()
                    canvas.drawText(hint, left + w / 2, top + 16 * density, paint)
                }
            }
        }

        private fun drawOrbit(canvas: Canvas, progress: ArCoverage.Orbit) {
            val left = contentLeft
            val top = contentTop
            paint.style = Paint.Style.FILL
            paint.color = 0xCC07100F.toInt()
            canvas.drawRoundRect(RectF(left, top, left + 133 * density, top + 60 * density), 10 * density, 10 * density, paint)
            paint.textSize = 10 * density
            for ((row, mask) in progress.rows.withIndex()) {
                val y = top + (14 + 16 * row) * density
                paint.color = if (progress.current == row) 0xFF77F4CB.toInt() else Color.WHITE
                canvas.drawText("高平低"[row].toString(), left + 12 * density, y + 3 * density, paint)
                for (i in 0 until ArCoverage.SECTORS) {
                    paint.color = when {
                        i == progress.sector && row == progress.current -> 0xFFFCD34D.toInt()
                        mask and (1 shl i) != 0 -> 0xFF77F4CB.toInt()
                        else -> 0x55FFFFFF
                    }
                    val x = left + (23 + i * 4.4f) * density
                    canvas.drawRoundRect(x, y - 4 * density, x + 3 * density, y + 4 * density, density, density, paint)
                }
            }
        }

        private fun drawMinimap(canvas: Canvas, state: Overlay) {
            val legend = if (state.points.isNotEmpty()) 19 * density else 0f
            val size = minOf(112 * density, contentBottom - contentTop - legend)
            if (size < 60 * density) return
            val left = contentLeft
            val top = contentTop
            val rect = RectF(left, top, left + size, top + size + legend)
            paint.style = Paint.Style.FILL
            paint.color = 0xAA07100F.toInt()
            canvas.drawRoundRect(rect, 14 * density, 14 * density, paint)
            paint.style = Paint.Style.STROKE
            paint.color = 0x559AEBD2.toInt()
            paint.strokeWidth = 1.2f * density
            canvas.drawRoundRect(rect, 14 * density, 14 * density, paint)
            paint.strokeWidth = 2 * density
            if (legend > 0) {
                paint.style = Paint.Style.FILL
                paint.textSize = minOf(10 * density, size / 11f)
                for (i in 0..2) {
                    paint.color = when (i) {
                        0 -> Color.WHITE
                        1 -> 0xFFFCD34D.toInt()
                        else -> 0xFF77F4CB.toInt()
                    }
                    val label = when (i) { 0 -> "待拍"; 1 -> "补拍"; else -> "多角度" }
                    canvas.drawText(label, left + (i + 0.5f) * size / 3, top + size + 10 * density, paint)
                }
            }

            val pts = mutableListOf<FloatArray>()
            state.waypoints.mapTo(pts) { it.position }
            pts.addAll(state.linkPositions)
            state.currentPos?.let { pts.add(it) }
            if (pts.isEmpty()) return

            val minX = pts.minOf { it[0] }
            val maxX = pts.maxOf { it[0] }
            val minZ = pts.minOf { it[2] }
            val maxZ = pts.maxOf { it[2] }
            val span = maxOf(maxX - minX, maxZ - minZ, 2.0f) * 1.25f
            val midX = (minX + maxX) / 2f
            val midZ = (minZ + maxZ) / 2f
            val inner = size - 20 * density
            fun mapX(wx: Float) = left + size / 2f + (wx - midX) / span * inner
            fun mapY(wz: Float) = top + size / 2f + (wz - midZ) / span * inner

            // Waypoint polyline
            if (state.waypoints.size >= 2) {
                val path = Path()
                state.waypoints.forEachIndexed { idx, shot ->
                    val p = shot.position
                    val px = mapX(p[0])
                    val py = mapY(p[2])
                    if (idx == 0) path.moveTo(px, py) else path.lineTo(px, py)
                }
                paint.style = Paint.Style.STROKE
                paint.color = 0x8877F4CB.toInt()
                canvas.drawPath(path, paint)
            }
            // Waypoint dots
            val stride = (state.waypoints.size + 15) / 16
            state.waypoints.forEachIndexed { idx, shot ->
                val p = shot.position
                val px = mapX(p[0])
                val py = mapY(p[2])
                val forward = shot.forward
                if (forward != null && idx % stride == 0) {
                    paint.color = 0xBB77F4CB.toInt()
                    canvas.drawLine(px, py, px + forward[0] * 7 * density, py + forward[1] * 7 * density, paint)
                }
                if (idx == 0) {
                    paint.style = Paint.Style.STROKE
                    paint.color = if (state.loopClosureReady) 0xFFFCD34D.toInt() else Color.WHITE
                    canvas.drawCircle(px, py, 5 * density, paint)
                } else {
                    paint.style = Paint.Style.FILL
                    paint.color = 0xFF77F4CB.toInt()
                    canvas.drawCircle(px, py, 2.5f * density, paint)
                }
            }
            // Link-point anchors (amber diamonds)
            paint.style = Paint.Style.FILL
            paint.color = 0xFFFCD34D.toInt()
            for (lp in state.linkPositions) {
                val px = mapX(lp[0])
                val py = mapY(lp[2])
                val d = 4 * density
                val diamond = Path().apply {
                    moveTo(px, py - d)
                    lineTo(px + d, py)
                    lineTo(px, py + d)
                    lineTo(px - d, py)
                    close()
                }
                canvas.drawPath(diamond, paint)
            }
            // Current camera position + heading tick
            state.currentPos?.let { cur ->
                val cx = mapX(cur[0])
                val cy = mapY(cur[2])
                state.currentFwdXZ?.let { fwd ->
                    paint.style = Paint.Style.STROKE
                    paint.color = Color.WHITE
                    canvas.drawLine(cx, cy, cx + fwd[0] * 10 * density, cy + fwd[1] * 10 * density, paint)
                }
                paint.style = Paint.Style.FILL
                paint.color = Color.WHITE
                canvas.drawCircle(cx, cy, 3.5f * density, paint)
            }
        }
    }

    init {
        setEGLContextClientVersion(2)
        setRenderer(this)
    }

    fun takeSample(): JSObject? = sample.getAndSet(null)

    fun setCollecting(enabled: Boolean) {
        collecting = enabled
    }

    fun requestLinkAnchor(label: String, complete: (String?) -> Unit) {
        val request = LinkRequest(label.ifBlank { "连接点" }, complete)
        if (stopped || failure != null || !pendingLink.compareAndSet(null, request)) {
            complete("空间跟踪暂未就绪")
            return
        }
        markers.postDelayed({
            if (pendingLink.compareAndSet(request, null)) complete("空间跟踪未就绪，请稳住后再试")
        }, 1_500)
    }

    fun commit(position: FloatArray, segment: Int, timestampNs: Long = 0) {
        if (segment != trackingSegment || stopped) return
        queueEvent {
            if (stopped || !wasTracking || segment != trackingSegment) return@queueEvent
            committed.set(position)
            val forward = coverage.commit(timestampNs, position)
            if (waypoints.size >= 1024) {
                // Bound path drawing cost during long walks. Keep the start and the recent leg.
                val older = waypoints.take(512).filterIndexed { index, _ -> index % 2 == 0 }
                waypoints.subList(0, 512).clear()
                waypoints.addAll(0, older)
            }
            waypoints.add(Shot(position, forward))
            waypointSnapshot = waypoints.toList()
            val dist = distance(position, waypoints.first().position).toFloat()
            if (dist > maxDistFromStartM) maxDistFromStartM = dist
        }
    }
    fun stop() {
        stopped = true
        onPause()

        anchor?.detach()
        anchor = null
        synchronized(linkAnchors) {
            linkAnchors.forEach { runCatching { it.anchor.detach() } }
            linkAnchors.clear()
        }
        pendingLink.getAndSet(null)?.complete?.invoke("扫描已结束")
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
            if (tracking && !wasTracking) {
                trackingSegment = trackingSegments.incrementAndGet()
                committed.set(null)
                waypoints.clear()
                waypointSnapshot = emptyList()
                maxDistFromStartM = 0f
                coverage.reset()
                cloud = emptyList()
                lastCloudNs = 0L
                lastOverlayNs = 0L
                anchor?.detach()
                anchor = null
            }
            wasTracking = tracking
            val position = camera.pose.translation
            updateMarkers(frame, camera, tracking)
            val nowUs = SystemClock.elapsedRealtimeNanos() / 1000
            if (nowUs - lastImageUs < 95_000) return
            lastImageUs = nowUs
            try {
                frame.acquireCameraImage().use { image ->
                    val imageRotation = imageRotation(frame)
                    val synced = frame.androidCameraTimestamp == image.timestamp
                    val depth = if (depthEnabled && synced && tracking) {
                        { DepthPacket.acquire(frame, image.width, image.height) }
                    } else null
                    keyframes.offer(image.timestamp, image.width, image.height, imageRotation, image.planes.map {
                        KeyframeSelector.Plane(it.buffer, it.rowStride, it.pixelStride)
                    }, depth) {
                        val geometry = JSObject()
                        geometry.put("spatialTracking", tracking)
                        if (tracking && synced) {
                            committed.get()?.let { previous ->
                                geometry.put("spatialDisplacementM", distance(position, previous))
                            }
                        }
                        val metadata = if (synced) arExposure(frame) else JSObject()
                        geometry.put("metadata", metadata)
                        val intrinsics = camera.imageIntrinsics
                        val dimensions = intrinsics.imageDimensions
                        val focal = intrinsics.focalLength
                        val principal = intrinsics.principalPoint
                        if (dimensions[0] == image.width && dimensions[1] == image.height &&
                            focal.all { it.isFinite() && it > 0 } &&
                            principal[0] >= 0 && principal[0] < image.width &&
                            principal[1] >= 0 && principal[1] < image.height
                        ) {
                            geometry.put("intrinsicsFxFyCxCy", org.json.JSONArray(focal.toList() + principal.toList()))
                            if (tracking && synced) {
                                if (orbit) lockSubject(frame)
                                val target = anchor?.takeIf { it.trackingState == TrackingState.TRACKING }
                                    ?.pose?.translation?.takeIf { project(it).inView }
                                coverage.remember(image.timestamp, cloud.filter { project(it.xyz).inView },
                                    target, forwardXZ(camera))
                                synchronized(linkAnchors) {
                                    linkAnchors.lastOrNull()?.takeIf { it.anchor.trackingState == TrackingState.TRACKING }?.let {
                                        val xyz = it.anchor.pose.translation
                                        if (xyz.all { v -> v.isFinite() }) {
                                            metadata.putVector("linkTranslationM", xyz, 3)
                                            metadata.put("linkIndex", it.index)
                                        }
                                    }
                                }
                                val q = camera.pose.rotationQuaternion
                                geometry.put("arcorePose", JSObject().apply {
                                    put("trackingSegment", trackingSegment)
                                    put("translationM", org.json.JSONArray(position.toList()))
                                    put("quaternionWxyz", org.json.JSONArray(listOf(q[3], q[0], q[1], q[2])))
                                })
                            }
                        }
                        geometry
                    }
                    if (nowUs - lastSampleUs >= 200_000) {
                        lastSampleUs = nowUs
                        val luma = image.planes[0]
                        sample.set(sampleLuma(image.cropRect, luma.buffer, luma.rowStride, luma.pixelStride, imageRotation, nowUs).apply {
                            val size = minOf(image.cropRect.width(), image.cropRect.height())
                            val x = image.cropRect.exactCenterX() - size / 2f
                            val y = image.cropRect.exactCenterY() - size / 2f
                            val corners = FloatArray(8)
                            frame.transformCoordinates2d(
                                Coordinates2d.IMAGE_PIXELS,
                                floatArrayOf(x, y, x + size, y, x, y + size, x + size, y + size),
                                Coordinates2d.VIEW_NORMALIZED, corners,
                            )
                            val xs = listOf(corners[0], corners[2], corners[4], corners[6])
                            val ys = listOf(corners[1], corners[3], corners[5], corners[7])
                            if (corners.all { it.isFinite() }) {
                                put("featureRect", org.json.JSONArray(
                                    listOf(xs.min(), ys.min(), xs.max(), ys.max())
                                ))
                            }
                            put("spatialTracking", tracking)
                            if (tracking) committed.get()?.let { previous ->
                                put("spatialDisplacementM", distance(position, previous))
                            }
                        })
                    }

                }
            } catch (_: NotYetAvailableException) {
                // ARCore delivers CPU images separately. Try the next frame.
            }
        } catch (error: Exception) {
            failure = error.message ?: "空间相机中断"

        }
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

    private fun distance(a: FloatArray, b: FloatArray) =
        hypot(hypot(a[0] - b[0], a[2] - b[2]), a[1] - b[1]).toDouble()

    private fun forwardXZ(camera: Camera): FloatArray? {
        val z = camera.pose.zAxis
        val length = hypot(z[0], z[2])
        if (length < 0.1f) return null
        return floatArrayOf(-z[0] / length, -z[2] / length)
    }

    // Lock only after collection actually starts, never on an arbitrary preview at launch.
    private fun lockSubject(frame: Frame) {
        if (anchor != null && anchor?.trackingState != TrackingState.STOPPED) return
        if (anchor != null) {
            anchor?.detach()
            coverage.reset()
        }
        anchor = runCatching {
            frame.hitTest(surfaceWidth / 2f, surfaceHeight / 2f).firstOrNull { hit ->
                hit.distance in 0.25f..5f && when (val trackable = hit.trackable) {
                    is Plane -> trackable.isPoseInPolygon(hit.hitPose)
                    is Point -> trackable.orientationMode == Point.OrientationMode.ESTIMATED_SURFACE_NORMAL
                    else -> false
                }
            }?.createAnchor()
        }.getOrNull()
    }

    private fun readCloud(frame: Frame): List<ArCoverage.Point> {
        // ARCore may temporarily have no cloud or deliver an older estimate.
        // Never keep a native buffer beyond this frame or interrupt image capture.
        return try {
            frame.acquirePointCloud().use { snapshot ->
                if (frame.timestamp - snapshot.timestamp !in 0L..250_000_000L) return emptyList()
                val points = snapshot.points
                val ids = snapshot.ids
                val count = minOf(points.remaining() / 4, ids.remaining())
                val result = ArrayList<ArCoverage.Point>(minOf(count, 384))
                for (i in 0 until count step maxOf(1, (count + 383) / 384)) {
                    val base = points.position() + i * 4
                    if (points[base + 3] !in 0.4f..1f) continue
                    val xyz = floatArrayOf(points[base], points[base + 1], points[base + 2])
                    if (xyz.all { it.isFinite() }) result.add(ArCoverage.Point(ids[ids.position() + i], xyz))
                }
                result
            }
        } catch (_: Exception) {
            emptyList()
        }
    }

    private fun surfaceDots(): List<ArCoverage.Dot> {
        if (cloud.isEmpty()) return emptyList()
        // At most one dot per screen cell, chosen consistently as the view moves.
        val cells = arrayOfNulls<ArCoverage.Dot>(12 * 9)
        for (point in cloud) {
            val p = project(point.xyz)
            if (!p.inView) continue
            val x = (p.x * 12 / surfaceWidth).toInt().coerceIn(0, 11)
            val y = (p.y * 9 / surfaceHeight).toInt().coerceIn(0, 8)
            if (y == 0 || y == 8) continue
            val index = y * 12 + x
            if (cells[index] == null) cells[index] = ArCoverage.Dot(p.x, p.y, coverage.views(point.id))
        }
        return cells.filterNotNull()
    }

    private fun updateMarkers(frame: Frame, camera: Camera, tracking: Boolean) {
        if (!tracking) {
            guidanceOverlay.set(Overlay())
            markers.postInvalidate()
            return
        }
        pendingLink.getAndSet(null)?.let { request ->
            val placed = runCatching {
                frame.hitTest(surfaceWidth / 2f, surfaceHeight / 2f).firstOrNull { hit ->
                    hit.distance in 0.25f..8f && when (val trackable = hit.trackable) {
                        is Plane -> trackable.isPoseInPolygon(hit.hitPose)
                        is Point -> trackable.orientationMode == Point.OrientationMode.ESTIMATED_SURFACE_NORMAL
                        else -> false
                    }
                }?.createAnchor()
            }.getOrNull()
            if (placed != null) {
                synchronized(linkAnchors) {
                    if (linkAnchors.size >= 12) {
                        runCatching { linkAnchors.removeAt(0).anchor.detach() }
                    }
                    linkAnchors.add(LinkAnchor(placed, request.label, ++nextLink))
                }
            }
            host.runOnUiThread {
                request.complete(if (placed == null) "未找到可定位表面，请对准有纹理的墙面或门框再试" else null)
            }
        }
        camera.getProjectionMatrix(projection, 0, 0.05f, 100f)
        camera.getViewMatrix(viewMatrix, 0)
        Matrix.multiplyMM(viewProjection, 0, projection, 0, viewMatrix, 0)
        if (!collecting) {
            cloud = emptyList()
            lastCloudNs = 0L
        } else if (space && frame.timestamp - lastCloudNs >= 100_000_000L) {
            cloud = readCloud(frame)
            lastCloudNs = frame.timestamp
        }
        if (frame.timestamp - lastOverlayNs < 48_000_000L) return
        lastOverlayNs = frame.timestamp

        val center = anchor?.takeIf { collecting && it.trackingState == TrackingState.TRACKING }?.pose?.translation
        val subject = center?.let(::project)

        val links = mutableListOf<ProjectedLink>()
        val linkPositions = mutableListOf<FloatArray>()
        synchronized(linkAnchors) {
            linkAnchors.removeAll { it.anchor.trackingState == TrackingState.STOPPED }
            for (item in linkAnchors) {
                if (item.anchor.trackingState == TrackingState.TRACKING) {
                    val pos = item.anchor.pose.translation
                    linkPositions.add(pos.copyOf())
                    links.add(ProjectedLink(project(pos), item.label))
                }
            }
        }
        val wpSnapshot = waypointSnapshot
        val curPos = camera.pose.translation.copyOf()
        val progress = center?.let { coverage.orbit(it, curPos, subject?.inView == true) }
        val dots = surfaceDots()
        val loopReady = collecting && space && wpSnapshot.size >= 4 && maxDistFromStartM >= 1.5f &&
            distance(curPos, wpSnapshot.first().position) <= 0.9
        val hint = if (orbit && collecting) {
            progress?.hint ?: "对准主体，缓慢侧移定位"
        } else coverage.spaceHint(dots, surfaceWidth, surfaceHeight)
        guidanceOverlay.set(
            Overlay(
                subject = subject,
                orbitProgress = progress,
                points = dots,
                hint = hint,
                links = links,
                waypoints = wpSnapshot,
                linkPositions = linkPositions,
                currentPos = curPos,
                currentFwdXZ = forwardXZ(camera),
                loopClosureReady = loopReady,
            )
        )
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
