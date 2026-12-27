//! OpenUSD layer model, codecs, and stage facade — the `oa::usd` domain.
//!
//! This module owns USD semantics with no render, runtime, or viewer types:
//!
//! - [`UsdLayer`]/[`UsdSpec`]/[`UsdValue`] — the `Sdf`-lite spec model.
//! - [`parse_usda`]/[`emit_usda`] — `#usda` ASCII layer codec.
//! - [`parse_usdc`]/[`write_usdc`] — `PXR-USDC` crate binary codec.
//! - [`UsdzPackage`]/[`write_usdz`] — uncompressed, 64-byte-aligned USDZ
//!   archives.
//! - [`compose_layer`] — sublayers, references/payloads, and variant
//!   selection (layer → flattened layer, resolver-injected).
//! - [`Stage`]/[`Prim`] — the open/save/inspect/edit facade.
//! - [`skel`] — `UsdSkel` skeleton/clip authoring adapter.
//!
//! `render::io::usd` is the domain adapter that evaluates a composed layer into
//! render assets.

mod author;
pub mod compose;
pub mod model;
pub mod skel;
mod stage;
pub mod usda;
pub mod usdc;
pub mod usdz;

pub use author::unique_prim_name;
pub use compose::{LayerResolver, compose_layer};
pub use model::{ListOpKind, UsdLayer, UsdListOp, UsdReference, UsdSpec, UsdSpecType, UsdValue};
pub use skel::SkelClipChannels;
pub use stage::{Prim, Stage};
pub use usda::{emit_usda, parse_usda};
pub use usdc::{parse_usdc, write_usdc};
pub use usdz::{UsdzPackage, write_usdz};

pub(crate) use usdz::normalize_entry_path;

#[cfg(test)]
#[path = "../../../test/rs/lib/usd/usda_unit.rs"]
mod usda_unit;
