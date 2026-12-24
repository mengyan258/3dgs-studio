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
    private val orbit: Boolean,
    private val keyframes: KeyframeSelector,
    val depthEnabled: Boolean,
) : GLSurfaceView(host), GLSurfaceView.Renderer {
    val cameraId: String = session.cameraConfig.cameraId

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
                return ArCaptureView(host, session, scene == "object", keyframes, depthEnabled)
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
    private data class Overlay(
        val subject: ProjectedMarker?,
        val next: ProjectedMarker?,
        val links: List<ProjectedLink> = emptyList(),
        val waypoints: List<FloatArray> = emptyList(),
        val linkPositions: List<FloatArray> = emptyList(),
        val currentPos: FloatArray? = null,
        val currentFwdXZ: FloatArray? = null,
        val loopClosureReady: Boolean = false,
    )

    private val worker = Executors.newSingleThreadExecutor()
    private val sample = AtomicReference<JSObject?>(null)
    private val committed = AtomicReference<FloatArray?>(null)
    private val waypoints = mutableListOf<FloatArray>()
    private val linkAnchors = mutableListOf<LinkAnchor>()
    private val pendingLink = AtomicReference<LinkRequest?>(null)
    @Volatile private var maxDistFromStartM = 0f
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
    private var lastImageUs = 0L
    private var wasTracking = false
    @Volatile private var trackingSegment = 0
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
            paint.textSize = 15 * density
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
            // Space mode: projected link-point anchors (doorways, corners).
            for (link in state.links) {
                val m = link.marker
                val x = m.x.coerceIn(28 * density, (width - 28 * density).coerceAtLeast(28 * density))
                val y = m.y.coerceIn(48 * density, (height - 28 * density).coerceAtLeast(48 * density))
                paint.color = 0xFFFCD34D.toInt()
                paint.style = Paint.Style.STROKE
                canvas.drawCircle(x, y, 14 * density, paint)
                paint.style = Paint.Style.FILL
                canvas.drawText(if (m.inView) "◆" else if (x < center) "‹" else "›", x, y + 5 * density, paint)
                paint.textSize = 11 * density
                canvas.drawText(link.label, x, y - 18 * density, paint)
                paint.textSize = 15 * density
            }
            // Space mode: 2D top-down footprint minimap (waypoints + current pose + link anchors).
            if (!orbit && state.currentPos != null && (state.waypoints.isNotEmpty() || state.linkPositions.isNotEmpty())) {
                drawMinimap(canvas, state)
            }
            // Space mode: loop closure hint near the starting position.
            if (!orbit && state.loopClosureReady) {
                val msg = "接近起点 · 建议补拍闭合"
                paint.textSize = 12 * density
                val tw = paint.measureText(msg)
                val pillW = tw + 24 * density
                val pillH = 28 * density
                val left = (width - pillW) / 2f
                val top = 12 * density
                paint.style = Paint.Style.FILL
                paint.color = 0xCCFCD34D.toInt()
                canvas.drawRoundRect(RectF(left, top, left + pillW, top + pillH), pillH / 2f, pillH / 2f, paint)
                paint.color = 0xFF0A1412.toInt()
                canvas.drawText(msg, width / 2f, top + pillH * 0.68f, paint)
            }
        }

        private fun drawMinimap(canvas: Canvas, state: Overlay) {
            val size = 112 * density
            val pad = 12 * density
            val left = pad
            val top = pad
            val rect = RectF(left, top, left + size, top + size)
            paint.style = Paint.Style.FILL
            paint.color = 0xAA07100F.toInt()
            canvas.drawRoundRect(rect, 14 * density, 14 * density, paint)
            paint.style = Paint.Style.STROKE
            paint.color = 0x559AEBD2.toInt()
            paint.strokeWidth = 1.2f * density
            canvas.drawRoundRect(rect, 14 * density, 14 * density, paint)
            paint.strokeWidth = 2 * density

            val pts = mutableListOf<FloatArray>()
            pts.addAll(state.waypoints)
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
                state.waypoints.forEachIndexed { idx, p ->
                    val px = mapX(p[0])
                    val py = mapY(p[2])
                    if (idx == 0) path.moveTo(px, py) else path.lineTo(px, py)
                }
                paint.style = Paint.Style.STROKE
                paint.color = 0x8877F4CB.toInt()
                canvas.drawPath(path, paint)
            }
            // Waypoint dots
            state.waypoints.forEachIndexed { idx, p ->
                val px = mapX(p[0])
                val py = mapY(p[2])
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

    fun commit(position: FloatArray, segment: Int) {
        if (segment != trackingSegment || stopped) return
        committed.set(position)
        synchronized(waypoints) {
            waypoints.add(position)
            val start = waypoints.first()
            val dist = hypot(hypot(position[0] - start[0], position[2] - start[2]), position[1] - start[1])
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
        synchronized(waypoints) {
            waypoints.clear()
            maxDistFromStartM = 0f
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
                synchronized(waypoints) {
                    waypoints.clear()
                    maxDistFromStartM = 0f
                }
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
                            committed.get()?.let { previous ->
                                val horizontal = hypot(position[0] - previous[0], position[2] - previous[2])
                                put("spatialDisplacementM", hypot(horizontal, position[1] - previous[1]).toDouble())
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
        val wpSnapshot = synchronized(waypoints) { waypoints.map { it.copyOf() } }
        val curPos = camera.pose.translation.copyOf()
        val zAxis = camera.pose.zAxis
        // Forward direction in ARCore is -Z.
        val fx = -zAxis[0]
        val fz = -zAxis[2]
        val flen = hypot(fx, fz).coerceAtLeast(1e-4f)
        val curFwdXZ = floatArrayOf(fx / flen, fz / flen)
        val loopReady = !orbit && wpSnapshot.size >= 4 && maxDistFromStartM >= 1.5f && run {
            val start = wpSnapshot.first()
            hypot(hypot(curPos[0] - start[0], curPos[2] - start[2]), curPos[1] - start[1]) <= 0.9f
        }
        guidanceOverlay.set(
            Overlay(
                subject = center?.let(::project),
                next = next,
                links = links,
                waypoints = wpSnapshot,
                linkPositions = linkPositions,
                currentPos = curPos,
                currentFwdXZ = curFwdXZ,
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
