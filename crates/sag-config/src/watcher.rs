use std::path::{Path, PathBuf};
use std::sync::Arc;

use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use parking_lot::Mutex;

use crate::store::ConfigStore;
use crate::types::ConfigError;

/// Hot-reload filesystem watcher for `.ron` configuration files.
///
/// File events are queued on the OS watcher thread into a mutex-protected
/// buffer and applied synchronously on the simulation/main thread via
/// [`ConfigWatcher::drain_reloads`].
pub struct ConfigWatcher {
    _watcher: RecommendedWatcher,
    pending: Arc<Mutex<Vec<PathBuf>>>,
}

impl ConfigWatcher {
    /// Starts watching `configs_dir` for `.ron` file changes.
    pub fn new(configs_dir: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let pending = Arc::new(Mutex::new(Vec::<PathBuf>::new()));
        let queue_ref = Arc::clone(&pending);

        let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
            let Ok(event) = res else {
                return;
            };
            if !matches!(event.kind, EventKind::Create(_) | EventKind::Modify(_)) {
                return;
            }

            let mut queue = queue_ref.lock();
            for path in event.paths {
                if path.extension().and_then(|e| e.to_str()) == Some("ron")
                    && !queue.contains(&path)
                {
                    queue.push(path);
                }
            }
        })
        .map_err(notify_to_config_err)?;

        watcher
            .watch(configs_dir.as_ref(), RecursiveMode::NonRecursive)
            .map_err(notify_to_config_err)?;

        Ok(Self {
            _watcher: watcher,
            pending,
        })
    }

    /// Manually queues a `.ron` file path for reload on the next [`drain_reloads`](Self::drain_reloads).
    pub fn queue_path(&self, path: PathBuf) {
        if path.extension().and_then(|e| e.to_str()) == Some("ron") {
            let mut queue = self.pending.lock();
            if !queue.contains(&path) {
                queue.push(path);
            }
        }
    }

    /// Drains all queued `.ron` changes and reloads them into `store`.
    ///
    /// Returns the list of successfully reloaded config names in deterministic order.
    /// Malformed or transient file read failures are logged via `tracing::warn`
    /// without aborting the remaining reloads.
    pub fn drain_reloads(&self, store: &mut ConfigStore) -> Vec<String> {
        let mut paths = {
            let mut queue = self.pending.lock();
            std::mem::take(&mut *queue)
        };

        if paths.is_empty() {
            return Vec::new();
        }

        paths.sort();
        paths.dedup();

        let mut reloaded = Vec::with_capacity(paths.len());
        for path in paths {
            match store.reload_file(&path) {
                Ok(name) => {
                    if !reloaded.contains(&name) {
                        reloaded.push(name);
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        path = %path.display(),
                        error = %err,
                        "Failed to hot-reload config file"
                    );
                }
            }
        }

        reloaded
    }
}

fn notify_to_config_err(err: notify::Error) -> ConfigError {
    ConfigError::Io(std::io::Error::new(std::io::ErrorKind::Other, err))
}
