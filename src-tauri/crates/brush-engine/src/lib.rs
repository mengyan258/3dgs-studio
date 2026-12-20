pub mod controller;
pub mod dataset_probe;
pub mod engine;
pub mod events;
pub mod export;
pub mod session;
pub mod snapshot;

pub use controller::{ControlAck, PreviewFetchResult, PreviewUpdateRequest};
pub use dataset_probe::{DatasetProbeReport, ProbedView, probe_dataset_views};
pub use engine::{BrushEngine, EventSink, probe_native_device};
pub use events::{
    EngineError, EngineEvent, EngineMetricSnapshot, EngineStateSnapshot, EngineStatus,
    NativeDeviceInfo, SessionTelemetry, StageMemorySample,
};
pub use export::{ExportMetadata, export_splats_to_ply_atomic};
pub use session::{TrainRequest, build_train_stream_config};
pub use snapshot::{
    COORD_SYSTEM_Y_DOWN, DEFAULT_PREVIEW_MAX_BYTES, DEFAULT_PREVIEW_MAX_HZ,
    DEFAULT_PREVIEW_MAX_POINTS, DecodedPreviewFrame, EncodedPreviewFrame, FLAG_HAS_UP_AXIS,
    FLAG_MIN_SCALE_BAKED, FLAG_OPACITY_IS_RAW, FLAG_QUAT_IS_XYZW, FLAG_RENDER_MODE_MIP,
    FLAG_SCALE_IS_LOG, FLAG_SH_INTERLEAVED_RGB, PREVIEW_HEADER_BYTES, PREVIEW_MAGIC,
    PREVIEW_PROTOCOL_VERSION, PreviewConfig, PreviewFrameHeader, PreviewSampleCache,
    decode_preview_frame, encode_preview_frame_parts, sample_splats_for_preview,
};
