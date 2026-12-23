//! Rendering, texture, mesh, material, scene, camera, and presentation
//! contracts.
//!
//! This namespace intentionally exposes no placeholder renderer or presenter.
//! Stateful rendering and presentation types are admitted only with explicit
//! runtime ownership, synchronization, failure, and lifecycle behavior.

mod anim_scene;
mod camera;
pub(crate) mod gi;
mod glb;
mod ktx2;
mod light;
mod material;
mod materialx;
mod mesh;
mod namespace;
pub(crate) mod renderer;
mod scene;
mod shadow_cascade;
mod streamer;
mod texture;
mod usd;
mod usd_export;

pub use anim_scene::{SceneAnimation, SceneSkeleton, SkinnedMeshBind};
pub use camera::{Camera, CameraFilmback, CameraProjection};
#[cfg(feature = "viewer")]
#[doc(hidden)]
pub use glb::SceneUndoSnapshot;
pub use glb::{GlbAsset, GlbDisplayMode, GlbScene, decode_glb, decode_gltf, load_glb, load_gltf};
pub use ktx2::{KTX2_MAGIC, Ktx2Format, Ktx2Image};
pub use light::{EnvironmentLight, EnvironmentLightType, PhysicalSkyLight, StudioSkyLight};
pub use material::{
	AlphaMode, FlatColorMaterial, Material, MaterialId, SurfaceMaterial, TextureHandle, UnlitMaterial,
};
pub use materialx::{decode_materialx, encode_materialx};
pub use mesh::{
	Aabb, compute_bounds, create_cube, create_fullscreen_quad, create_quad, flip_uvs_y, scale,
	transform, translate,
};
pub use namespace::{
	NamespaceDeleteMode, ROOT_NAMESPACE, SceneNamespaces, display_namespace, join_namespace,
	namespace_depth, namespace_is_same_or_descendant, normalize_namespace, parent_namespace,
	rewrite_namespace_prefix, short_namespace, split_namespace, validate_namespace_segment,
};
pub use renderer::{
	CanvasGridFrame, DepthOfFieldFocusMode, RenderFrame, Renderer, RendererConfig, SceneGridConfig,
	ScenePostConfig, ToneMappingMode,
};
pub(crate) use scene::move_scene_node;
pub use scene::{
	MeshData, MeshVertex, Scene, SceneCamera, SceneDrawPacket, SceneHit, SceneLight, SceneMaterial,
	SceneMesh, SceneMeshId, SceneNode, SceneNodeId, SceneProjection, compile_scene,
	compile_scene_packets, pick_node, validate_scene,
};
pub use streamer::{
	DEFAULT_PLACEHOLDER_MAX_EDGE, DEFAULT_STREAM_BUDGET_BYTES, MipStreamStatus, MipStreamer,
	StreamedTexture,
};
pub(crate) use texture::texture_from_matrix;
pub use texture::{
	Texture, blit, clear, save_texture_file, texture_from_file, texture_from_file_on,
	texture_from_image, texture_from_ktx2, texture_from_ktx2_file_on, texture_from_ktx2_on,
	texture_from_rgba8, texture_from_rgba8_on,
};
#[doc(hidden)]
#[doc(hidden)]
pub use usd::evaluate_xform;
pub use usd::{decode_usda, decode_usdc, decode_usdz, load_usd};
pub use usd::{evaluate_usd_layer, load_usd_preview, load_usd_preview_stage};
pub use usd_export::export_usda_string;
#[cfg(feature = "viewer")]
pub use usd_export::{ExportImage, MaterialExtras, export_usd_file};
