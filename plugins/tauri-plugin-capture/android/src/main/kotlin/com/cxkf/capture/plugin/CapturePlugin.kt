package com.cxkf.capture.plugin

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.util.Size
import android.hardware.Sensor
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.net.Uri
import android.os.Build
import android.os.SystemClock
import android.provider.DocumentsContract
import android.provider.Settings
import android.view.Gravity
import android.view.ViewGroup
import android.webkit.WebView
import android.widget.Button
import android.widget.FrameLayout
import android.widget.TextView
import androidx.activity.result.ActivityResult
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import app.tauri.annotation.ActivityCallback
import app.tauri.annotation.Command
import app.tauri.annotation.Permission
import app.tauri.annotation.PermissionCallback
import app.tauri.annotation.TauriPlugin
import app.tauri.plugin.Invoke
import app.tauri.plugin.JSArray
import app.tauri.plugin.JSObject
import app.tauri.plugin.Plugin
import com.google.ar.core.ArCoreApk
import com.google.zxing.BarcodeFormat
import com.google.zxing.BinaryBitmap
import com.google.zxing.DecodeHintType
import com.google.zxing.MultiFormatReader
import com.google.zxing.PlanarYUVLuminanceSource
import com.google.zxing.common.HybridBinarizer
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.roundToInt
import kotlin.concurrent.thread

@TauriPlugin(permissions = [Permission(strings = [Manifest.permission.CAMERA], alias = "camera")])
class CapturePlugin(private val host: Activity) : Plugin(host) {
    private val main = ContextCompat.getMainExecutor(host)
    private var web: WebView? = null
    private var view: PreviewView? = null
    private var arView: ArCaptureView? = null
    private var ghostView: android.widget.ImageView? = null
    private var previewLayer: FrameLayout? = null
    private var previewExecutor: ExecutorService? = null
    private var previewSample: AtomicReference<JSObject?>? = null
    private var scanOverlay: FrameLayout? = null
    private var scanExecutor: ExecutorService? = null
    private var pendingScanInvoke: Invoke? = null
    private var provider: ProcessCameraProvider? = null
    private var boundCamera: Camera? = null
    private val keyframes = KeyframeSelector()
    private val motion = MotionRecorder(host)
    private var exposures: ExposureResults? = null
    private var lens: LensCalibration? = null

    private fun readLens(id: String): LensCalibration? = runCatching {
        LensCalibration((host.getSystemService(Context.CAMERA_SERVICE) as CameraManager).getCameraCharacteristics(id))
    }.getOrNull()
    private var selectedCameraId: String? = null
    private var aeLocked: Boolean = false
    private var awbLocked: Boolean = false
    private var generation = 0
    private var encodingKeyframe = false

    override fun load(webView: WebView) { web = webView }

    private val prefs by lazy {
        host.getSharedPreferences("capture_plugin_prefs", Context.MODE_PRIVATE)
    }

    private fun permitted() = ContextCompat.checkSelfPermission(
        host, Manifest.permission.CAMERA
    ) == PackageManager.PERMISSION_GRANTED

    private fun permissionState(): String = when {
        permitted() -> {
            prefs.edit().putBoolean("camera_denied", false).apply()
            "granted"
        }
        prefs.getBoolean("camera_denied", false) -> "denied"
        else -> "notDetermined"
    }

    private fun usableStorageBytes(): Long {
        val files = host.filesDir.usableSpace
        val cache = host.cacheDir.usableSpace
        return minOf(files, cache)
    }

    private fun hardwareLevelName(level: Int?): String = when (level) {
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY -> "legacy"
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED -> "limited"
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_FULL -> "full"
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_3 -> "level3"
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_EXTERNAL -> "external"
        else -> "unknown"
    }

    private fun probeHardwareProfile(): Pair<JSObject, Map<String, Boolean>> {
        val lenses = JSArray()
        var anyIntrinsics = false
        var anyDepthOutput = false
        try {
            val cm = host.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            for (id in cm.cameraIdList) {
                val ch = cm.getCameraCharacteristics(id)
                val facing = when (ch.get(CameraCharacteristics.LENS_FACING)) {
                    CameraCharacteristics.LENS_FACING_BACK -> "back"
                    CameraCharacteristics.LENS_FACING_FRONT -> "front"
                    CameraCharacteristics.LENS_FACING_EXTERNAL -> "external"
                    else -> "unknown"
                }
                val focalArr = JSArray()
                val focals = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                focals?.forEach { focalArr.put(it.toDouble()) }
                val phys = ch.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                val active = ch.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
                val caps = ch.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
                val depthSupported = caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_DEPTH_OUTPUT)
                val isLogical = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA)
                } else false
                if (focals != null && focals.isNotEmpty() && phys != null && phys.width > 0f) {
                    anyIntrinsics = true
                }
                if (depthSupported) anyDepthOutput = true
                lenses.put(JSObject().apply {
                    put("cameraId", id)
                    put("facing", facing)
                    put("hardwareLevel", hardwareLevelName(ch.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)))
                    put("focalLengthsMm", focalArr)
                    if (phys != null) {
                        put("sensorWidthMm", phys.width.toDouble())
                        put("sensorHeightMm", phys.height.toDouble())
                    }
                    if (active != null) {
                        put("activeArrayWidth", active.width())
                        put("activeArrayHeight", active.height())
                    }
                    put("aeLockAvailable", ch.get(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE) == true)
                    put("awbLockAvailable", ch.get(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE) == true)
                    put("depthOutputSupported", depthSupported)
                    put("isLogicalMultiCamera", isLogical)
                })
            }
        } catch (_: Exception) {
            // Keep honest empty lens list if CameraManager cannot be queried.
        }

        val sm = host.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
        val hasAccel = sm?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER) != null
        val hasGyro = sm?.getDefaultSensor(Sensor.TYPE_GYROSCOPE) != null
        val hasRotVec = sm?.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR) != null

        val arcoreAvailability = runCatching {
            ArCoreApk.getInstance().checkAvailability(host)
        }.getOrNull()

        val arcoreDepthStatus = when {
            anyDepthOutput -> "camera2_depth_output_detected_unverified"
            arcoreAvailability?.isSupported == true -> "arcore_depth_unverified"
            else -> "unavailable"
        }

        val arcoreReason = when (arcoreAvailability) {
            ArCoreApk.Availability.SUPPORTED_INSTALLED -> ""
            ArCoreApk.Availability.SUPPORTED_NOT_INSTALLED -> "尚未安装 ARCore 服务，请先安装后再开启"
            ArCoreApk.Availability.SUPPORTED_APK_TOO_OLD -> "ARCore 服务版本过低，请先更新后再开启"
            ArCoreApk.Availability.UNSUPPORTED_DEVICE_NOT_CAPABLE -> "当前设备硬件不支持 ARCore，无法开启"
            ArCoreApk.Availability.UNKNOWN_CHECKING -> "正在检测 ARCore 支持状态，请稍后再试"
            else -> "当前设备不支持 ARCore，已锁定为标准相机模式"
        }

        val profile = JSObject().apply {
            put("lenses", lenses)
            put("hasAccelerometer", hasAccel)
            put("hasGyroscope", hasGyro)
            put("hasRotationVector", hasRotVec)
            put("arcoreClassPresent", true)
            if (arcoreAvailability != null) put("arcoreAvailability", arcoreAvailability.name)
            put("arcoreReason", arcoreReason)
            put("arcoreDepthStatus", arcoreDepthStatus)
            put("previewAnalysisSupported", true)
        }
        val flags = mapOf(
            "intrinsics" to anyIntrinsics,
            "imu" to (hasAccel || hasGyro),
            "depth" to anyDepthOutput,
            "arcore" to (arcoreAvailability == ArCoreApk.Availability.SUPPORTED_INSTALLED),
        )
        return profile to flags
    }

    private fun keyframeCalibration(image: ImageProxy, calibration: FloatArray?): JSObject {
        val metadata = JSObject().apply {
            putVector("sensorToBuffer", FloatArray(9).also { image.imageInfo.sensorToBufferTransformMatrix.getValues(it) }, 9)
        }
        val result = JSObject().apply { put("metadata", metadata) }
        if (calibration == null || calibration.size < 5 || kotlin.math.abs(calibration[4]) > 0.001f) return result
        val cx = calibration[2]
        val cy = calibration[3]
        val points = floatArrayOf(cx, cy, cx + calibration[0], cy, cx, cy + calibration[1])
        image.imageInfo.sensorToBufferTransformMatrix.mapPoints(points)
        val fx = points[2] - points[0]
        val fy = points[5] - points[1]
        if (points.all { it.isFinite() } && fx > 0 && fy > 0 &&
            kotlin.math.abs(points[3] - points[1]) < 0.01f && kotlin.math.abs(points[4] - points[0]) < 0.01f &&
            points[0] >= 0 && points[0] < image.width && points[1] >= 0 && points[1] < image.height
        ) {
            result.put("intrinsicsFxFyCxCy", org.json.JSONArray(listOf(fx, fy, points[0], points[1])))
        }
        return result
    }

    @Command
    fun getCapabilities(invoke: Invoke) {
        val hasCamera = host.packageManager.hasSystemFeature(PackageManager.FEATURE_CAMERA_ANY)
        val (profile, flags) = probeHardwareProfile()
        fun capability(ok: Boolean, reason: String) = JSObject().apply {
            put("available", ok)
            if (!ok) put("reason", reason)
        }
        invoke.resolve(JSObject().apply {
            put("platform", "android")
            put("tier", if (hasCamera) "photoOnly" else "unsupported")
            put("cameraPermission", permissionState())
            put("photoCapture", capability(hasCamera, "设备无可用相机"))
            put("videoCapture", capability(false, "当前仅支持照片"))
            put(
                "cameraIntrinsics",
                capability(
                    flags["intrinsics"] == true,
                    "未检测到 Camera2 物理焦距/传感器尺寸参数"
                )
            )
            put(
                "imu",
                capability(
                    flags["imu"] == true,
                    "设备未提供加速度计或陀螺仪"
                )
            )
            put(
                "spatialTracking",
                capability(
                    flags["arcore"] == true,
                    profile.optString("arcoreReason").ifBlank {
                        "当前无法使用 ARCore，仍可使用视觉引导和自动拍摄"
                    }
                )
            )
            put(
                "depth",
                capability(
                    arView?.depthEnabled == true,
                    if (flags["arcore"] == true) "开启深度后在 AR 取景时检测" else "需要 ARCore"
                )
            )
            put("fileExport", capability(true, ""))
            put("hardwareVerified", false)
            put("hardwareProfile", profile)
        })
    }

    @Command
    @OptIn(ExperimentalCamera2Interop::class)
    fun setCaptureLocks(invoke: Invoke) {
        host.runOnUiThread {
            val cam = boundCamera ?: return@runOnUiThread invoke.reject("请先启动相机预览")
            val args = invoke.getArgs()
            val lockAe = args.getBoolean("aeLocked", aeLocked)
            val lockAwb = args.getBoolean("awbLocked", awbLocked)
            try {
                val opts = CaptureRequestOptions.Builder()
                    .setCaptureRequestOption(CaptureRequest.CONTROL_AE_LOCK, lockAe)
                    .setCaptureRequestOption(CaptureRequest.CONTROL_AWB_LOCK, lockAwb)
                    .build()
                Camera2CameraControl.from(cam.cameraControl).setCaptureRequestOptions(opts)
                aeLocked = lockAe
                awbLocked = lockAwb
                invoke.resolve(JSObject().apply {
                    put("aeLocked", aeLocked)
                    put("awbLocked", awbLocked)
                })
            } catch (error: Exception) {
                invoke.reject("设置曝光/白平衡锁定失败: " + error.message)
            }
        }
    }

    @Command
    fun setScreenOrientation(invoke: Invoke) {
        host.runOnUiThread {
            val mode = invoke.getArgs().optString("mode", "unspecified")
            host.requestedOrientation = when (mode) {
                "landscape" -> android.content.pm.ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
                "portrait" -> android.content.pm.ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
                else -> android.content.pm.ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
            }
            invoke.resolve()
        }
    }

    @Command
    fun placeLinkAnchor(invoke: Invoke) {
        host.runOnUiThread {
            val ar = arView ?: return@runOnUiThread invoke.reject("仅在 AR 空间模式下支持放置空间锚点")
            val label = invoke.getArgs().optString("label", "连接点")
            ar.requestLinkAnchor(label) { error ->
                if (error == null) invoke.resolve() else invoke.reject(error)
            }
        }
    }

    @Command
    fun setGhostOverlay(invoke: Invoke) {
        host.runOnUiThread {
            val target = ghostView
            val args = invoke.getArgs()
            val visible = args.optBoolean("visible", false)
            if (target == null || !visible) {
                target?.visibility = android.view.View.GONE
                target?.setImageBitmap(null)
                return@runOnUiThread invoke.resolve()
            }
            val rawPath = args.optString("path", "")
            val alpha = args.optDouble("alpha", 0.35).toFloat().coerceIn(0.1f, 0.85f)
            if (rawPath.isBlank()) {
                target.visibility = android.view.View.GONE
                return@runOnUiThread invoke.resolve()
            }
            try {
                val file = File(rawPath).canonicalFile
                val allowedRoot = File(host.applicationInfo.dataDir, "capture/cache/thumbs").canonicalFile
                if (!file.path.startsWith(allowedRoot.path + File.separator) || !file.isFile) {
                    return@runOnUiThread invoke.reject("无效的残影缓存路径")
                }
                val bmp = android.graphics.BitmapFactory.decodeFile(file.absolutePath)
                    ?: return@runOnUiThread invoke.reject("无法解码残影缩略图")
                target.setImageBitmap(bmp)
                target.alpha = alpha
                target.visibility = android.view.View.VISIBLE
                invoke.resolve()
            } catch (error: Exception) {
                invoke.reject("设置残影失败: " + error.message)
            }
        }
    }

    @Command
    fun openAppSettings(invoke: Invoke) {
        try {
            val intent = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
                data = Uri.fromParts("package", host.packageName, null)
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            host.startActivity(intent)
            invoke.resolve()
        } catch (error: Exception) {
            invoke.reject("无法打开系统设置: " + error.message)
        }
    }

    @Command
    fun availableSpace(invoke: Invoke) = invoke.resolveObject(usableStorageBytes())

    @Command
    fun requestCameraPermission(invoke: Invoke) {
        if (permitted()) cameraPermissionResult(invoke)
        else requestPermissionForAlias("camera", invoke, "cameraPermissionResult")
    }

    @PermissionCallback
    fun cameraPermissionResult(invoke: Invoke) {
        val granted = permitted()
        prefs.edit().putBoolean("camera_denied", !granted).apply()
        invoke.resolveObject(if (granted) "granted" else "denied")
    }

    private fun releaseCamera() {
        generation++
        motion.enable(false)
        exposures = null
        lens = null
        keyframes.setCollecting(false, reset = true)
        boundCamera = null
        arView?.let {
            val parent = it.parent as? ViewGroup
            it.stop()
            parent?.removeView(it.markers)
            parent?.removeView(it)
        }
        arView = null
        provider?.unbindAll()
        provider = null
        view?.let { (it.parent as? ViewGroup)?.removeView(it) }
        view = null
        previewExecutor?.shutdown()
        previewExecutor = null
        previewSample = null
        ghostView?.let {
            it.setImageBitmap(null)
            (it.parent as? ViewGroup)?.removeView(it)
        }
        ghostView = null
        previewLayer?.let { (it.parent as? ViewGroup)?.removeView(it) }
        previewLayer = null
        web?.setBackgroundColor(Color.BLACK)
        scanOverlay?.let { (it.parent as? ViewGroup)?.removeView(it) }
        scanOverlay = null
        scanExecutor?.shutdownNow()
        scanExecutor = null
        pendingScanInvoke?.let {
            pendingScanInvoke = null
            it.reject("SCAN_CANCELLED")
        }
    }

    override fun onPause(activity: AppCompatActivity) = releaseCamera()
    override fun onDestroy(activity: AppCompatActivity) {
        releaseCamera()
        web = null
    }

    @Command
    fun stopPreview(invoke: Invoke) {
        host.runOnUiThread {
            releaseCamera()
            invoke.resolve()
        }
    }

    // The camera is underneath the transparent scanner page; the WebView owns all controls.
    @OptIn(ExperimentalCamera2Interop::class)
    @Command
    fun startPreview(invoke: Invoke) {
        host.runOnUiThread {
            val browser = web ?: return@runOnUiThread invoke.reject("网页尚未就绪")
            if (!permitted()) return@runOnUiThread invoke.reject("相机权限未开启")
            val parent = host.findViewById<FrameLayout>(android.R.id.content)
            val origin = IntArray(2)
            val offset = IntArray(2)
            browser.getLocationInWindow(origin)
            parent.getLocationInWindow(offset)
            val args = invoke.getArgs()
            fun px(key: String, size: Int) =
                (args.getDouble(key).coerceIn(0.0, 1.0) * size).roundToInt()
            val bounds = FrameLayout.LayoutParams(px("width", browser.width), px("height", browser.height))
            bounds.leftMargin = origin[0] - offset[0] + px("left", browser.width)
            bounds.topMargin = origin[1] - offset[1] + px("top", browser.height)
            val visualOnly = args.optBoolean("visualOnly")

            val activeAr = arView
            if (activeAr != null && !visualOnly && activeAr.failure == null) {
                activeAr.layoutParams = bounds
                activeAr.markers.layoutParams = FrameLayout.LayoutParams(bounds)
                return@runOnUiThread invoke.resolve(previewStatus("ar", true))
            }
            if (view != null && boundCamera != null) {
                view?.layoutParams = bounds
                ghostView?.layoutParams = FrameLayout.LayoutParams(bounds)
                return@runOnUiThread invoke.resolve(previewStatus("visual", previewSample != null))
            }

            releaseCamera()
            val token = generation
            val layer = FrameLayout(host).also {
                parent.addView(it, 0, FrameLayout.LayoutParams(-1, -1))
                previewLayer = it
                browser.setBackgroundColor(Color.TRANSPARENT)
            }
            if (!visualOnly) {
                val supported = runCatching {
                    ArCoreApk.getInstance().checkAvailability(host) == ArCoreApk.Availability.SUPPORTED_INSTALLED
                }.getOrDefault(false)
                if (supported) {
                    val ar = runCatching { ArCaptureView.open(host, args.optString("sceneKind"), keyframes, args.optBoolean("depth")) }.getOrNull()
                    if (ar != null) {
                        arView = ar
                        lens = readLens(ar.cameraId)
                        layer.addView(ar, bounds)
                        layer.addView(ar.markers, FrameLayout.LayoutParams(bounds))
                        return@runOnUiThread invoke.resolve(previewStatus("ar", true))
                    }
                }
            }
            val future = ProcessCameraProvider.getInstance(host)
            future.addListener({
                if (token != generation) {
                    invoke.reject("取景已结束")
                } else try {
                    val cameras = future.get()
                    provider = cameras
                    val selector = when {
                        cameras.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA) -> CameraSelector.DEFAULT_BACK_CAMERA
                        cameras.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA) -> CameraSelector.DEFAULT_FRONT_CAMERA
                        else -> throw IllegalStateException("设备未检测到可用摄像头")
                    }
                    val finder = PreviewView(host).apply {
                        implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                        scaleType = PreviewView.ScaleType.FILL_CENTER
                    }
                    view = finder
                    layer.addView(finder, bounds)
                    ghostView = android.widget.ImageView(host).apply {
                        scaleType = android.widget.ImageView.ScaleType.CENTER_CROP
                        alpha = 0.35f
                        visibility = android.view.View.GONE
                        isClickable = false
                        isFocusable = false
                    }.also { layer.addView(it, FrameLayout.LayoutParams(bounds)) }
                    val preview = Preview.Builder().build()
                    preview.setSurfaceProvider(finder.surfaceProvider)
                    val analysisBuilder = ImageAnalysis.Builder()
                    val results = ExposureResults()
                    androidx.camera.camera2.interop.Camera2Interop.Extender(analysisBuilder)
                        .setSessionCaptureCallback(results)
                    exposures = results
                    val analysis = analysisBuilder
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setTargetRotation(browser.display?.rotation ?: 0)
                        .setResolutionSelector(ResolutionSelector.Builder()
                            .setResolutionStrategy(ResolutionStrategy(
                                Size(1920, 1440), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                            )).build())
                        .build()
                    val executor = Executors.newSingleThreadExecutor()
                    val sample = AtomicReference<JSObject?>(null)
                    previewExecutor = executor
                    previewSample = sample
                    val calibration = AtomicReference<FloatArray?>(null)
                    var lastSampleUs = 0L
                    analysis.setAnalyzer(executor) { image ->
                        try {
                            val nowUs = SystemClock.elapsedRealtimeNanos() / 1000
                            keyframes.offer(image.imageInfo.timestamp, image.width, image.height,
                                image.imageInfo.rotationDegrees, image.planes.map {
                                    KeyframeSelector.Plane(it.buffer, it.rowStride, it.pixelStride)
                                }) { keyframeCalibration(image, calibration.get()) }
                            if (nowUs - lastSampleUs >= 200_000) {
                                lastSampleUs = nowUs
                                val plane = image.planes[0]
                                sample.set(sampleLuma(image.cropRect, plane.buffer, plane.rowStride,
                                    plane.pixelStride, image.imageInfo.rotationDegrees, nowUs))
                            }
                        } finally {
                            image.close()
                        }
                    }
                    boundCamera = cameras.bindToLifecycle(host as LifecycleOwner, selector, preview, analysis)
                    boundCamera?.let {
                        val info = Camera2CameraInfo.from(it.cameraInfo)
                        lens = readLens(info.cameraId)
                        calibration.set(lens?.intrinsics)
                    }
                    invoke.resolve(previewStatus("visual", true))
                } catch (error: Exception) {
                    releaseCamera()
                    invoke.reject("启动相机失败: " + error.message)
                }
            }, main)
        }
    }

    private fun previewStatus(mode: String, supportsAuto: Boolean) = JSObject().apply {
        put("mode", mode)
        put("supportsAuto", supportsAuto)
        put("depthEnabled", arView?.depthEnabled == true)
    }

    @Command
    fun getPreviewSample(invoke: Invoke) {
        host.runOnUiThread {
            val ar = arView
            if (ar?.failure != null) return@runOnUiThread invoke.reject("AR_PREVIEW_UNAVAILABLE")
            val sample = if (ar != null) {
                ar.takeSample()
            } else {
                previewSample?.getAndSet(null)
            }
            invoke.resolve(sample ?: JSObject())
        }
    }

    @Command
    fun commitArCapture(invoke: Invoke) {
        host.runOnUiThread {
            val args = invoke.getArgs()
            val translation = args.getJSONArray("translationM")
            arView?.commit(FloatArray(3) { translation.getDouble(it).toFloat() }, args.getInt("trackingSegment"))
            invoke.resolve()
        }
    }

    @Command
    fun requestArService(invoke: Invoke) {
        host.runOnUiThread {
            try {
                val apk = ArCoreApk.getInstance()
                if (!apk.checkAvailability(host).isSupported) {
                    return@runOnUiThread invoke.reject("设备暂不可用 AR 服务")
                }
                invoke.resolveObject(apk.requestInstall(host, true).name)
            } catch (error: Exception) {
                invoke.reject("无法启用 AR 服务: " + error.message)
            }
        }
    }

    // Rust allocates a fresh cache name for every operation. No arbitrary filesystem paths.
    private fun cacheFile(invoke: Invoke, suffix: String): File {
        val name = invoke.getArgs().getString("fileName")
        require(name.endsWith(suffix) && name.removeSuffix(suffix).matches(Regex("[0-9a-f-]{36}")))
        return File(host.cacheDir, name)
    }

    @Command
    fun setKeyframeCollection(invoke: Invoke) {
        host.runOnUiThread {
            val enabled = invoke.getArgs().getBoolean("enabled")
            motion.enable(enabled && invoke.getArgs().optBoolean("imu"))
            keyframes.setCollecting(enabled)
            invoke.resolve()
        }
    }

    @Command
    fun takeKeyframe(invoke: Invoke) {
        host.runOnUiThread {
            if (!permitted()) {
                releaseCamera()
                return@runOnUiThread invoke.reject("PERMISSION_REVOKED: 相机权限已撤回")
            }
            if (usableStorageBytes() < 64L * 1024 * 1024) {
                releaseCamera()
                return@runOnUiThread invoke.reject("NO_SPACE: 剩余存储空间不足")
            }
            val candidate = if (encodingKeyframe) null else keyframes.take()
            if (candidate == null) return@runOnUiThread invoke.resolve()
            val target = cacheFile(invoke, ".jpg")
            val token = generation
            val metadata = candidate.geometry.optJSONObject("metadata") as? JSObject
                ?: JSObject().also { candidate.geometry.put("metadata", it) }
            val timestamp = candidate.geometry.getLong("timestampNs")
            runCatching { lens?.attach(metadata) }
            runCatching { exposures?.attach(timestamp, metadata) }
            val cutoff = if (metadata.optBoolean("cameraRealtime")) timestamp else candidate.receivedNs
            metadata.put("receivedElapsedNs", candidate.receivedNs)
            val packet = motion.drain(cutoff, candidate.depth)
            val attachment = File(target.parentFile, target.nameWithoutExtension + ".bin")
            encodingKeyframe = true

            thread(name = "CaptureKeyframe") {
                val encoded = runCatching {
                    candidate.writeJpeg(target)
                    if (packet != null) {
                        runCatching { packet.write(attachment) }
                            .onSuccess { metadata.put("samples", packet.layout) }
                            .onFailure { attachment.delete() }
                    }
                }
                host.runOnUiThread completed@ {
                    encodingKeyframe = false
                    if (token != generation || encoded.isFailure) {
                        target.delete()
                        attachment.delete()
                        invoke.reject(encoded.exceptionOrNull()?.message ?: "CAMERA_INTERRUPTED: 取景已中断")
                        return@completed
                    }
                    invoke.resolve(JSObject().apply {
                        put("tUs", candidate.geometry.getLong("timestampNs") / 1000)
                        put("geometry", candidate.geometry)
                    })
                }
            }
        }
    }

    @Command
    fun scanQrCode(invoke: Invoke) {
        host.runOnUiThread {
            if (!permitted()) {
                return@runOnUiThread invoke.reject("PERMISSION_REVOKED: 请先授予相机权限再扫码配对")
            }
            releaseCamera()
            val token = generation
            pendingScanInvoke = invoke
            val future = ProcessCameraProvider.getInstance(host)
            future.addListener({
                if (token != generation) {
                    return@addListener
                }
                try {
                    val cameras = future.get()
                    provider = cameras
                    val selector = when {
                        cameras.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA) -> CameraSelector.DEFAULT_BACK_CAMERA
                        cameras.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA) -> CameraSelector.DEFAULT_FRONT_CAMERA
                        else -> throw IllegalStateException("设备未检测到可用摄像头")
                    }
                    val parent = host.findViewById<FrameLayout>(android.R.id.content)
                    val overlay = FrameLayout(host).apply {
                        setBackgroundColor(Color.BLACK)
                        layoutParams = FrameLayout.LayoutParams(
                            FrameLayout.LayoutParams.MATCH_PARENT,
                            FrameLayout.LayoutParams.MATCH_PARENT
                        )
                    }
                    val finder = PreviewView(host).apply {
                        implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                        scaleType = PreviewView.ScaleType.FILL_CENTER
                        layoutParams = FrameLayout.LayoutParams(
                            FrameLayout.LayoutParams.MATCH_PARENT,
                            FrameLayout.LayoutParams.MATCH_PARENT
                        )
                    }
                    val hint = TextView(host).apply {
                        text = "请对准 3DGS Studio 桌面端的一次性配对二维码"
                        setTextColor(Color.WHITE)
                        textSize = 15f
                        setBackgroundColor(Color.argb(150, 15, 23, 42))
                        setPadding(36, 20, 36, 20)
                        layoutParams = FrameLayout.LayoutParams(
                            FrameLayout.LayoutParams.WRAP_CONTENT,
                            FrameLayout.LayoutParams.WRAP_CONTENT,
                            Gravity.TOP or Gravity.CENTER_HORIZONTAL
                        ).apply { topMargin = 140 }
                    }
                    val cancelBtn = Button(host).apply {
                        text = "取消扫码"
                        setOnClickListener { releaseCamera() }
                        layoutParams = FrameLayout.LayoutParams(
                            FrameLayout.LayoutParams.WRAP_CONTENT,
                            FrameLayout.LayoutParams.WRAP_CONTENT,
                            Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
                        ).apply { bottomMargin = 120 }
                    }
                    overlay.addView(finder)
                    overlay.addView(hint)
                    overlay.addView(cancelBtn)
                    parent.addView(overlay)
                    scanOverlay = overlay

                    val executor = Executors.newSingleThreadExecutor()
                    scanExecutor = executor
                    val reader = MultiFormatReader().apply {
                        setHints(mapOf(DecodeHintType.POSSIBLE_FORMATS to listOf(BarcodeFormat.QR_CODE)))
                    }
                    val resolved = AtomicBoolean(false)

                    val preview = Preview.Builder().build()
                    preview.setSurfaceProvider(finder.surfaceProvider)
                    val analysis = ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()
                    analysis.setAnalyzer(executor) { image: ImageProxy ->
                        try {
                            if (resolved.get() || token != generation) return@setAnalyzer
                            val yPlane = image.planes[0]
                            val buffer = yPlane.buffer
                            val bytes = ByteArray(buffer.remaining())
                            buffer.get(bytes)
                            val rowStride = yPlane.rowStride
                            val w = image.width
                            val h = image.height
                            val source = PlanarYUVLuminanceSource(bytes, rowStride, h, 0, 0, w, h, false)
                            val bitmap = BinaryBitmap(HybridBinarizer(source))
                            val text = reader.decodeWithState(bitmap).text
                            if (text != null && resolved.compareAndSet(false, true)) {
                                host.runOnUiThread {
                                    if (token != generation) return@runOnUiThread
                                    val cb = pendingScanInvoke
                                    pendingScanInvoke = null
                                    releaseCamera()
                                    cb?.resolve(JSObject().apply { put("raw", text) })
                                }
                            }
                        } catch (_: Exception) {
                            // No QR code found in this frame; keep scanning.
                        } finally {
                            reader.reset()
                            image.close()
                        }
                    }
                    cameras.bindToLifecycle(host as LifecycleOwner, selector, preview, analysis)
                } catch (error: Exception) {
                    val cb = pendingScanInvoke
                    pendingScanInvoke = null
                    releaseCamera()
                    cb?.reject("启动扫码相机失败: " + error.message)
                }
            }, main)
        }
    }

    @Command
    fun exportPackage(invoke: Invoke) {
        val intent = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "application/octet-stream"
            putExtra(Intent.EXTRA_TITLE, invoke.getArgs().getString("label"))
        }
        startActivityForResult(invoke, intent, "onDestination")
    }

    @ActivityCallback
    fun onDestination(invoke: Invoke, result: ActivityResult) {
        val uri = result.data?.data
        if (result.resultCode != Activity.RESULT_OK || uri == null) {
            invoke.reject("EXPORT_CANCELLED")
            return
        }
        thread(name = "CaptureExport") {
            try {
                val source = cacheFile(invoke, ".gsCapture")
                val out = host.contentResolver.openOutputStream(uri, "wt") ?: error("无法打开目标文件（可能为只读位置）")
                out.use { stream ->
                    source.inputStream().use { input ->
                        check(input.copyTo(stream) == source.length()) { "写入不完整，请检查目标存储空间" }
                    }
                    stream.flush()
                }
                invoke.resolve()
            } catch (error: Exception) {
                runCatching { DocumentsContract.deleteDocument(host.contentResolver, uri) }
                invoke.reject("交付采集包失败: " + error.message)
            }
        }
    }
}
