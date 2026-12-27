//! Foreign scene and texture format adapters: glTF (glb), USD, MaterialX,
//! and KTX2 import/export plus their wire helpers.
//!
//! These modules translate external formats into the scene model and
//! [`super::renderer`] packets; the scene model itself lives in the sibling
//! `scene`, `mesh`, `material`, and `namespace` modules.

pub(crate) mod glb;
pub(crate) mod ktx2;
pub(crate) mod materialx;
pub(crate) mod usd;
pub(crate) mod usd_export;
