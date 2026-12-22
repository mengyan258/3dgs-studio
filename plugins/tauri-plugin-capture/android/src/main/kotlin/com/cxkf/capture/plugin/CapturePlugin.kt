package com.cxkf.capture.plugin

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.os.SystemClock
import android.view.ViewGroup
import android.webkit.WebView
import android.widget.FrameLayout
import androidx.activity.result.ActivityResult
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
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
import app.tauri.plugin.JSObject
import app.tauri.plugin.Plugin
import java.io.File
import kotlin.math.roundToInt
import kotlin.concurrent.thread

@TauriPlugin(permissions = [Permission(strings = [Manifest.permission.CAMERA], alias = "camera")])
class CapturePlugin(private val host: Activity) : Plugin(host) {
    private val main = ContextCompat.getMainExecutor(host)
    private var web: WebView? = null
    private var view: PreviewView? = null
    private var provider: ProcessCameraProvider? = null
    private var shutter: ImageCapture? = null
    private var generation = 0
    private var takingPhoto = false

    override fun load(webView: WebView) { web = webView }

    private fun permitted() = ContextCompat.checkSelfPermission(
        host, Manifest.permission.CAMERA
    ) == PackageManager.PERMISSION_GRANTED

    @Command
    fun getCapabilities(invoke: Invoke) {
        val hasCamera = host.packageManager.hasSystemFeature(PackageManager.FEATURE_CAMERA_ANY)
        fun capability(ok: Boolean, reason: String) = JSObject().apply {
            put("available", ok)
            if (!ok) put("reason", reason)
        }
        invoke.resolve(JSObject().apply {
            put("platform", "android")
            put("tier", if (hasCamera) "photoOnly" else "unsupported")
            put("cameraPermission", if (permitted()) "granted" else "notDetermined")
            put("photoCapture", capability(hasCamera, "设备无可用相机"))
            put("videoCapture", capability(false, "当前仅支持照片"))
            put("cameraIntrinsics", capability(false, "未标定"))
            put("imu", capability(false, "未启用惯性传感器"))
            put("spatialTracking", capability(false, "未启用 AR 追踪"))
            put("depth", capability(false, "未启用深度采集"))
            put("fileExport", capability(true, ""))
            put("hardwareVerified", false)
        })
    }

    @Command
    fun availableSpace(invoke: Invoke) = invoke.resolveObject(host.filesDir.usableSpace)

    @Command
    fun requestCameraPermission(invoke: Invoke) {
        if (permitted()) cameraPermissionResult(invoke)
        else requestPermissionForAlias("camera", invoke, "cameraPermissionResult")
    }

    @PermissionCallback
    fun cameraPermissionResult(invoke: Invoke) {
        invoke.resolveObject(if (permitted()) "granted" else "denied")
    }

    private fun releaseCamera() {
        generation++
        shutter = null
        provider?.unbindAll()
        provider = null
        view?.let { (it.parent as? ViewGroup)?.removeView(it) }
        view = null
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

    // Match the React viewfinder's viewport fractions, leaving the WebView controls accessible.
    @Command
    fun startPreview(invoke: Invoke) {
        host.runOnUiThread {
            releaseCamera()
            val token = generation
            val browser = web ?: return@runOnUiThread invoke.reject("网页尚未就绪")
            if (!permitted()) return@runOnUiThread invoke.reject("相机权限未开启")
            val future = ProcessCameraProvider.getInstance(host)
            future.addListener({
                if (token != generation) {
                    invoke.reject("取景已结束")
                } else try {
                    val cameras = future.get()
                    provider = cameras
                    val selector = if (cameras.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA))
                        CameraSelector.DEFAULT_BACK_CAMERA else CameraSelector.DEFAULT_FRONT_CAMERA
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
                    val finder = PreviewView(host).apply {
                        implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                        scaleType = PreviewView.ScaleType.FIT_CENTER
                    }
                    view = finder
                    parent.addView(finder, bounds)
                    val preview = Preview.Builder().build()
                    preview.setSurfaceProvider(finder.surfaceProvider)
                    val capture = ImageCapture.Builder()
                        .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
                        .build()
                    cameras.bindToLifecycle(host as LifecycleOwner, selector, preview, capture)
                    shutter = capture
                    invoke.resolve()
                } catch (error: Exception) {
                    releaseCamera()
                    invoke.reject("启动相机失败: " + error.message)
                }
            }, main)
        }
    }

    // Rust allocates a fresh cache name for every operation. No arbitrary filesystem paths.
    private fun cacheFile(invoke: Invoke, suffix: String): File {
        val name = invoke.getArgs().getString("fileName")
        require(name.endsWith(suffix) && name.removeSuffix(suffix).matches(Regex("[0-9a-f-]{36}")))
        return File(host.cacheDir, name)
    }

    @Command
    fun capturePhoto(invoke: Invoke) {
        host.runOnUiThread {
            val camera = shutter ?: return@runOnUiThread invoke.reject("请重新打开取景")
            if (takingPhoto) return@runOnUiThread invoke.reject("上一张照片正在保存")
            if (!permitted() || host.filesDir.usableSpace < 64L * 1024 * 1024) {
                releaseCamera()
                return@runOnUiThread invoke.reject("相机权限不可用或剩余空间不足 64 MB，已停止取景")
            }
            try {
                val output = ImageCapture.OutputFileOptions.Builder(cacheFile(invoke, ".jpg")).build()
                view?.display?.let { camera.targetRotation = it.rotation }
                val timestamp = SystemClock.elapsedRealtimeNanos() / 1000
                takingPhoto = true
                camera.takePicture(output, main, object : ImageCapture.OnImageSavedCallback {
                    override fun onImageSaved(result: ImageCapture.OutputFileResults) {
                        takingPhoto = false
                        invoke.resolve(JSObject().apply { put("tUs", timestamp) })
                    }
                    override fun onError(error: ImageCaptureException) {
                        takingPhoto = false
                        invoke.reject("拍照失败: " + error.message)
                    }
                })
            } catch (error: Exception) {
                takingPhoto = false
                invoke.reject(error.message)
            }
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
                val out = host.contentResolver.openOutputStream(uri, "wt") ?: error("无法打开目标文件")
                out.use { stream ->
                    source.inputStream().use { input ->
                        check(input.copyTo(stream) == source.length()) { "写入不完整" }
                    }
                }
                invoke.resolve()
            } catch (error: Exception) {
                invoke.reject("交付采集包失败: " + error.message)
            }
        }
    }
}
