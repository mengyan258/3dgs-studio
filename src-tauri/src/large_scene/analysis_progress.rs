use serde::Serialize;

#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(
    tag = "stage",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum AnalysisProgress {
    ReadingGeometry,
    CheckingProjection,
    PreparingImages {
        completed: usize,
        total: usize,
    },
    SplittingDataset,
    Partitioning,
    PreparingMaskReference,
    CheckingBlockViews {
        block: usize,
        blocks: usize,
        completed: usize,
        total: usize,
    },
    WritingBlockMasks {
        block: usize,
        blocks: usize,
        completed: usize,
        total: usize,
    },
    BuildingPreview,
}

impl AnalysisProgress {
    pub(super) fn is_intermediate_count(&self) -> bool {
        match *self {
            Self::PreparingImages { completed, total }
            | Self::CheckingBlockViews {
                completed, total, ..
            }
            | Self::WritingBlockMasks {
                completed, total, ..
            } => completed > 0 && completed < total,
            _ => false,
        }
    }
}
