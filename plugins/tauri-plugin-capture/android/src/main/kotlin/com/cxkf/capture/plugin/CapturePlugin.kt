package com.cxkf.capture.plugin

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import androidx.core.content.ContextCompat
import org.json.JSONObject

/**
 * Android CameraX / Camera2 plugin skeleton for 3DGS Capture (CAP-P2-01 / CAP-P3-01).
 *
 * Design notes:
 * - Basic photo capture only requests CAMERA permission; no location, mic or network needed.
 * - ARCore is probed strictly at runtime; devices without Google services stay usable in photoOnly tier.
 * - Full-resolution JPEGs are written to private temporary files and only file IDs/stats cross to JS.
 * - On pause, screen lock, incoming call, permission revoke or low storage, stop accepting frames
 *   and release the camera immediately.
 *
 * Status: source scaffold committed; Android SDK / physical device build & C08-C12 tests not yet executed.
 */
class CapturePlugin(private val activity: Activity) {

    fun getCapabilities(): JSONObject {
        val granted = ContextCompat.checkSelfPermission(
            activity,
            Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED

        val arcoreState = probeArCoreRuntime()
        val hasCamera = activity.packageManager.hasSystemFeature(PackageManager.FEATURE_CAMERA_ANY)

        return JSONObject().apply {
            put("platform", "android")
            put("tier", if (hasCamera) "photoOnly" else "unsupported")
            put("cameraPermission", if (granted) "granted" else "notDetermined")
            put("photoCapture", capability(hasCamera, if (hasCamera) null else "设备无可用相机"))
            put("videoCapture", capability(hasCamera, "首版仅启用照片模式"))
            put("cameraIntrinsics", capability(false, "待真机标定验证"))
            put("imu", capability(false, "首版基础包不包含传感器轨迹"))
            put("spatialTracking", capability(arcoreState.first, arcoreState.second))
            put("depth", capability(false, "待真机验证深度 API 可用性"))
            put("fileExport", capability(true, null))
            put("hardwareVerified", false)
        }
    }

    private fun probeArCoreRuntime(): Pair<Boolean, String?> {
        return try {
            Class.forName("com.google.ar.core.ArCoreApk")
            Pair(false, "检测到 ARCore 类，但尚未完成真机追踪与标定验证")
        } catch (_: Throwable) {
            Pair(false, "当前设备无 ARCore / Google 服务，已自动降级为基础拍照模式")
        }
    }

    private fun capability(available: Boolean, reason: String?): JSONObject =
        JSONObject().apply {
            put("available", available)
            put("reason", reason)
        }
}
