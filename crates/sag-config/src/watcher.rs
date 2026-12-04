use std::path::{Path, PathBuf};
use std::sync::Arc;

use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use parking_lot::Mutex;
use sag_kernel::hash_bytes_u64;

use crate::store::ConfigStore;
use crate::types::ConfigError;

/// Hot-reload filesystem watcher for `.ron` configuration files (recursive, with self-save suppression).
///
/// File events are queued on the OS watcher thread into a mutex-protected
/// buffer and applied synchronously on the simulation/main thread via
/// [`ConfigWatcher::drain_reloads`].
pub struct ConfigWatcher {
    _watcher: RecommendedWatcher,
    pending: Arc<Mutex<Vec<PathBuf>>>,
}

impl ConfigWatcher {
    /// Starts watching `configs_dir` recursively for `.ron` file changes.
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
                let is_temp = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'));
                if !is_temp
                    && path.extension().and_then(|e| e.to_str()) == Some("ron")
                    && !queue.contains(&path)
                {
                    queue.push(path);
                }
            }
        })
        .map_err(notify_to_config_err)?;

        watcher
            .watch(configs_dir.as_ref(), RecursiveMode::Recursive)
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

    /// Drains all queued `.ron` changes and reloads them into `store`, skipping self-saved files
    /// whose on-disk BLAKE3 hash matches `store`'s last atomic write.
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

        let written_hashes = store.last_written_hashes();
        let mut reloaded = Vec::with_capacity(paths.len());
        for path in paths {
            // Suppress redundant self-reload when the file content matches our own atomic save.
            if let Ok(bytes) = std::fs::read(&path) {
                let disk_hash = hash_bytes_u64(&bytes);
                let canon = std::fs::canonicalize(&path).ok();
                let mut map = written_hashes.lock();
                let matched_raw = map.get(&path).copied() == Some(disk_hash);
                let matched_canon = canon
                    .as_ref()
                    .is_some_and(|c| map.get(c).copied() == Some(disk_hash));
                if matched_raw || matched_canon {
                    // Retain the hash entry so duplicate OS `Modify` notifications from a single
                    // atomic rename (common on Windows `ReadDirectoryChangesW`) are all suppressed.
                    continue;
                }
                // External edit changed on-disk bytes: clear stale self-save suppression hash.
                map.remove(&path);
                if let Some(c) = canon {
                    map.remove(&c);
                }
            }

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
    ConfigError::Io(std::io::Error::other(err))
}
