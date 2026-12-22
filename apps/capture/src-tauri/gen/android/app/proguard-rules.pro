# ProGuard / R8 keep rules for 3DGS Capture Release builds.

# Tauri Android plugin reflection targets (commands, permission & activity callbacks).
-keep class com.cxkf.capture.plugin.CapturePlugin {
    public <init>(android.app.Activity);
    public void *(app.tauri.plugin.Invoke);
    public void *(app.tauri.plugin.Invoke, androidx.activity.result.ActivityResult);
    public void load(android.webkit.WebView);
}
-keepattributes *Annotation*
-keepclassmembers class * {
    @app.tauri.annotation.Command *;
    @app.tauri.annotation.PermissionCallback *;
    @app.tauri.annotation.ActivityCallback *;
    @app.tauri.annotation.TauriPlugin *;
}

# Preserve ZXing QR code reader types used reflectively/directly.
-keep class com.google.zxing.** { *; }

# Keep stack trace line numbers for crash diagnosis.
-keepattributes SourceFile,LineNumberTable
