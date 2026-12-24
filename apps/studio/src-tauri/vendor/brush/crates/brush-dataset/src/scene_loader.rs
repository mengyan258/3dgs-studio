use std::sync::Arc;

use brush_async::Actor;
use burn::tensor::TensorData;
use rand::{SeedableRng, seq::SliceRandom};
use tokio::sync::{Mutex, mpsc};

use crate::{
    config::LoadDatasetConfig,
    scene::{Scene, SceneBatch, SceneView, view_to_packed_data_with_weight_sum},
};

/// Shared cache of GPU-ready scene batches. Each slot holds at most one
/// batch; once the running total passes `budget_bytes`, new batches bypass
/// the cache and just get re-decoded + re-packed on every visit.
///
/// Caching the packed batch (instead of the decoded `DynamicImage`) skips
/// the per-hit decode → premultiply → repack work. Cached buffers are put
/// behind a refcount first (see `share_packed`), so a hit doesn't copy the
/// pixels either: it hands out a view of the same allocation.
struct BatchCache {
    slots: Vec<Option<Arc<SceneBatch>>>,
    used_bytes: u64,
    budget_bytes: u64,
}

impl BatchCache {
    fn new(n_views: usize, budget_bytes: u64) -> Self {
        Self {
            slots: vec![None; n_views],
            used_bytes: 0,
            budget_bytes,
        }
    }

    fn get(&self, index: usize) -> Option<Arc<SceneBatch>> {
        self.slots[index].clone()
    }

    /// Whether `insert` would take this batch: nothing cached for the view
    /// yet, and it still fits the budget. Checked before caching so the
    /// packed bytes only get shared when they're actually going to be kept.
    ///
    /// Tracks exact bytes: rounding to whole MB let sub-MB images slip in
    /// for free and bypass the budget entirely.
    fn admits(&self, index: usize, batch: &SceneBatch) -> bool {
        self.slots[index].is_none() && batch.packed_bytes() <= self.budget_bytes - self.used_bytes
    }

    fn insert(&mut self, index: usize, batch: Arc<SceneBatch>) {
        if !self.admits(index, &batch) {
            return;
        }
        self.used_bytes += batch.packed_bytes();
        self.slots[index] = Some(batch);
    }
}

pub struct SceneLoader {
    rx: mpsc::Receiver<SceneBatch>,
    cache: Arc<Mutex<BatchCache>>,
    eval: Option<Scene>,
    eval_offset: usize,
    // Owns the loader actor threads. Dropping cancels them; their
    // senders then drop, the channel closes, and `next_batch` returns.
    _actors: Vec<Actor>,
}

impl SceneLoader {
    pub fn new(scene: &Scene, seed: u64, config: &LoadDatasetConfig) -> Self {
        Self::with_eval(scene, None, seed, config)
    }

    /// Give validation its own slots under the same host memory limit. Training
    /// workers still draw exclusively from the training views.
    pub fn with_eval(
        scene: &Scene,
        eval: Option<Scene>,
        seed: u64,
        config: &LoadDatasetConfig,
    ) -> Self {
        // Prefetch buffer: at most 4 batches ahead of the trainer.
        // Two tasks per actor share this buffer so one task's I/O can
        // overlap with the other's decode + GPU upload.
        let (tx, rx) = mpsc::channel(4);

        // Fan out only as many loaders as we have real parallelism.
        // Wasm shares one JS event loop, so extra actors just add
        // contention without overlapping I/O.
        let n_actors = if cfg!(target_family = "wasm") {
            1
        } else {
            std::thread::available_parallelism().map_or(8, |p| p.get())
        };
        const TASKS_PER_ACTOR: usize = 2;

        let views = scene.views.clone();
        let cache = Arc::new(Mutex::new(BatchCache::new(
            views.len() + eval.as_ref().map_or(0, |s| s.views.len()),
            config.max_scene_batch_cache_size,
        )));

        let mut task_idx: u64 = 0;
        let actors: Vec<Actor> = (0..n_actors)
            .map(|i| {
                let actor = Actor::new(&format!("dataloader-{i}"));
                for _ in 0..TASKS_PER_ACTOR {
                    let views = views.clone();
                    let cache = cache.clone();
                    let tx = tx.clone();
                    let task_seed = seed.wrapping_add(task_idx);
                    task_idx += 1;
                    actor
                        .run(move || run_loader(views, cache, tx, task_seed))
                        .detach();
                }
                actor
            })
            .collect();

        Self {
            rx,
            cache,
            eval,
            eval_offset: views.len(),
            _actors: actors,
        }
    }

    pub fn eval_scene(&self) -> Option<&Scene> {
        self.eval.as_ref()
    }

    /// Load in validation order. A hit shares the packed pixels, not a GPU tensor.
    pub async fn eval_batch(&self, index: usize) -> image::ImageResult<(SceneBatch, bool)> {
        let view = self
            .eval_scene()
            .and_then(|scene| scene.views.get(index))
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
        load_batch(view, &self.cache, self.eval_offset + index).await
    }

    pub async fn next_batch(&mut self) -> SceneBatch {
        self.rx
            .recv()
            .await
            .expect("Scene loader channel closed unexpectedly")
    }
}

async fn load_batch(
    view: &SceneView,
    cache: &Mutex<BatchCache>,
    index: usize,
) -> image::ImageResult<(SceneBatch, bool)> {
    if let Some(cached) = cache.lock().await.get(index) {
        return Ok((cached.as_ref().clone(), true));
    }
    let raw = view.image.load().await?;
    let alpha_mode = view.image.alpha_mode();
    let (img_packed, has_alpha, alpha_weight_sum) =
        view_to_packed_data_with_weight_sum(raw, alpha_mode);
    let mut batch = SceneBatch {
        img_packed,
        has_alpha,
        alpha_mode,
        alpha_weight_sum,
        camera: view.camera,
    };
    let mut cache = cache.lock().await;
    if cache.admits(index, &batch) {
        batch.img_packed = share_packed(batch.img_packed);
        cache.insert(index, Arc::new(batch.clone()));
    }
    Ok((batch, false))
}

async fn run_loader(
    views: Arc<Vec<crate::scene::SceneView>>,
    cache: Arc<Mutex<BatchCache>>,
    tx: mpsc::Sender<SceneBatch>,
    seed: u64,
) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut shuffled: Vec<usize> = Vec::new();

    loop {
        if shuffled.is_empty() {
            shuffled = (0..views.len()).collect();
            shuffled.shuffle(&mut rng);
        }
        let index = shuffled.pop().expect("Need at least one view in dataset");
        let view = &views[index];

        let (batch, _) = load_batch(view, &cache, index)
            .await
            .expect("Scene loader failed to load an image");

        if tx.send(batch).await.is_err() {
            break;
        }
        brush_async::yield_now().await;
    }
}

/// Move the packed pixels behind a refcount, so cloning the batch out of the
/// cache doesn't copy them. Uploading to the GPU is unaffected: that copies
/// into a staging buffer either way.
fn share_packed(data: TensorData) -> TensorData {
    let (bytes, shape, dtype) = data.into_parts();
    TensorData::from_bytes(bytes.shared(), shape, dtype)
}
