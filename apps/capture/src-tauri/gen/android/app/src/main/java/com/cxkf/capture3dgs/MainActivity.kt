package com.cxkf.capture3dgs

import android.os.Bundle
import android.webkit.WebView
import androidx.activity.OnBackPressedCallback
import androidx.activity.enableEdgeToEdge

class MainActivity : TauriActivity() {
  override fun onCreate(savedInstanceState: Bundle?) {
    enableEdgeToEdge()
    super.onCreate(savedInstanceState)
  }

  override fun onWebViewCreate(webView: WebView) {
    super.onWebViewCreate(webView)
    // Keep web controls aligned with the native camera overlay. The gallery
    // zooms individual photos inside the page.
    webView.settings.setSupportZoom(false)
    webView.settings.builtInZoomControls = false

    onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
      override fun handleOnBackPressed() {
        // React handles in-app navigation and cancels the event when it does.
        webView.evaluateJavascript(
          "window.dispatchEvent(new Event('capture:back', { cancelable: true }))"
        ) { unhandled ->
          if (unhandled != "true" || isFinishing || isDestroyed) return@evaluateJavascript
          // Keep the root activity alive on older Android versions. Destroying
          // the WebView while the native event loop exits can crash on EMUI.
          if (isTaskRoot && moveTaskToBack(true)) return@evaluateJavascript
          isEnabled = false
          try {
            onBackPressedDispatcher.onBackPressed()
          } finally {
            isEnabled = true
          }
        }
      }
    })
  }
}
