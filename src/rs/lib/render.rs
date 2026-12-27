//! Rendering, texture, mesh, material, scene, camera, and presentation
//! contracts.
//!
//! This namespace intentionally exposes no placeholder renderer or presenter.
//! Stateful rendering and presentation types are admitted only with explicit
//! runtime ownership, synchronization, failure, and lifecycle behavior.

mod anim_scene;
mod camera;
mod io;
mod light;
mod material;
mod mesh;
mod namespace;
pub(crate) mod renderer;
mod scene;
mod streamer;
mod texture;

pub use anim_scene::{SceneAnimation, SceneSkeleton, SkinnedMeshBind};
pub use camera::{Camera, CameraFilmback, CameraProjection};
#[cfg(feature = "viewer")]
#[doc(hidden)]
pub use io::glb::SceneUndoSnapshot;
pub use io::glb::{
	SceneAsset, SceneDisplayMode, SceneModel, decode_glb, decode_gltf, load_glb, load_gltf,
};
pub use io::ktx2::{KTX2_MAGIC, Ktx2Format, Ktx2Image};
pub use io::materialx::{
	MaterialXGraph, MaterialXInput, MaterialXInputValue, MaterialXNode, decode_materialx,
	decode_materialx_graph, encode_materialx, encode_materialx_graph,
};
#[doc(hidden)]
#[doc(hidden)]
pub use io::usd::evaluate_xform;
pub use io::usd::{decode_usda, decode_usdc, decode_usdz, load_usd};
pub use io::usd::{evaluate_usd_layer, load_usd_preview, load_usd_preview_stage};
pub use io::usd_export::export_usda_string;
#[cfg(feature = "viewer")]
pub use io::usd_export::{ExportImage, MaterialExtras, export_usd_file};
pub use light::{EnvironmentLight, EnvironmentLightType, PhysicalSkyLight, StudioSkyLight};
pub use material::{
	AlphaMode, FlatColorMaterial, MATERIAL_GRAPH_TEXTURE_SLOTS, Material, MaterialGraphTexture,
	MaterialId, MaterialShader, SurfaceMaterial, TextureHandle, UnlitMaterial,
};
pub use mesh::{
	Aabb, compute_bounds, create_cone, create_cube, create_cylinder, create_fullscreen_quad,
	create_plane, create_poly_cube, create_quad, create_sphere, create_torus, flip_uvs_y, scale,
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
