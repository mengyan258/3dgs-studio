//! Large-scene block training and hierarchical streaming foundation modules.

pub mod analysis_preview;
pub mod analysis_progress;
pub mod block_supervision;
pub mod canonical_hash;
pub mod coarse_baseline;
pub mod colmap_observations;
pub mod commands;
pub mod dataset_materializer;
pub mod dataset_split;
pub mod delivery;
pub mod delivery_commands;
mod fusion;
pub mod pack;
mod pack_build;
pub mod pack_commands;
mod pack_transfer;
pub mod geometry_frame;
pub mod partition;
#[cfg(feature = "brush-native")]
pub mod queue_orchestrator;
mod queue_revision;
pub mod queue_store;
mod seam_preview;
mod trial_confirmation;
pub mod trial_calibration;
