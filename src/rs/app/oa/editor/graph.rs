//! Node-graph document and domain types for the editor's node canvases.
//!
//! The document is domain-agnostic: a [`types::NodeDomain`] registers node
//! descriptors and connection rules; material graphs are the first domain.
//! Ported from the C++ editor's `Editor/Backend/DocumentModel` and
//! `OaEditorNodeTypeDesc` registry — see `Docs/OaEditorNode.md`.

pub(in crate::editor) mod doc;
pub(in crate::editor) mod emit;
pub(in crate::editor) mod material;
// MaterialX import/export mapping — exercised by tests; its file-open
// entry point lands with the editor's file dialog.
#[allow(dead_code)]
pub(in crate::editor) mod mtlx;
pub(in crate::editor) mod types;
