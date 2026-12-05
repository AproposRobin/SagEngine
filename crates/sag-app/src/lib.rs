//! `sag_app` — Shared runtime library backing both the `sag-app` CLI/headless/shipping binary
//! and the double-clickable `Sagittarius` desktop GUI application.

pub mod engine;
pub mod headless;
#[cfg(feature = "net")]
pub mod pie_net;
pub mod project_scaffold;
#[cfg(feature = "render")]
pub mod windowed;
