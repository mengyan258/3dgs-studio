import Foundation
import AVFoundation

/**
 * iOS / iPadOS AVFoundation plugin skeleton for 3DGS Capture (CAP-P2-01 / CAP-P3-01).
 *
 * Design notes:
 * - Basic photo capture only requests NSCameraUsageDescription; no location, mic or network needed.
 * - ARKit / LiDAR are checked at runtime; devices without LiDAR remain fully usable in photoOnly tier.
 * - Full-resolution JPEGs are written to private temporary files and never streamed over JS bridge.
 * - Releases AVCaptureSession immediately on backgrounding, lock, interruption or permission revocation.
 *
 * Status: source scaffold committed; macOS / Xcode build & physical iOS device C08-C12 tests not yet executed.
 */
public final class CapturePlugin {
    public init() {}

    public func getCapabilities() -> [String: Any] {
        let authStatus = AVCaptureDevice.authorizationStatus(for: .video)
        let permission: String
        switch authStatus {
        case .authorized:
            permission = "granted"
        case .denied:
            permission = "denied"
        case .restricted:
            permission = "restricted"
        default:
            permission = "notDetermined"
        }

        let hasCamera = AVCaptureDevice.default(for: .video) != nil
        var hasLiDAR = false
        #if canImport(ARKit)
        if #available(iOS 13.4, *) {
            // Runtime check placeholder; enabled only after hardware verification.
            hasLiDAR = false
        }
        #endif

        return [
            "platform": "ios",
            "tier": hasCamera ? "photoOnly" : "unsupported",
            "cameraPermission": permission,
            "photoCapture": ["available": hasCamera, "reason": hasCamera ? NSNull() : "设备无可用相机"],
            "videoCapture": ["available": hasCamera, "reason": "首版仅启用照片模式"],
            "cameraIntrinsics": ["available": false, "reason": "待真机标定验证"],
            "imu": ["available": false, "reason": "首版基础包不包含传感器轨迹"],
            "spatialTracking": ["available": false, "reason": "待 macOS/Xcode 与真机 ARKit 验证"],
            "depth": ["available": hasLiDAR, "reason": hasLiDAR ? NSNull() : "当前设备无 LiDAR 或未验证"],
            "fileExport": ["available": true, "reason": NSNull()],
            "hardwareVerified": false,
        ]
    }
}
