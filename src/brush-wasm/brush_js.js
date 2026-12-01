/* @ts-self-types="./brush_js.d.ts" */
import * as wasm from "./brush_js_bg.wasm";
import { __wbg_set_wasm } from "./brush_js_bg.js";

__wbg_set_wasm(wasm);
wasm.__wbindgen_start();
export {
    BrushApp, BrushMessage, BrushMessageKind, BrushSplatBuffers, BrushSplats, IntoUnderlyingByteSource, IntoUnderlyingSink, IntoUnderlyingSource, Training
} from "./brush_js_bg.js";
