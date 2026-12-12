//! Rendering, texture, mesh, material, scene, camera, and presentation
//! contracts.
//!
//! This namespace intentionally exposes no placeholder renderer or presenter.
//! Stateful rendering and presentation types are admitted only with explicit
//! runtime ownership, synchronization, failure, and lifecycle behavior.

mod camera;
mod glb;
mod material;
mod mesh;
pub(crate) mod renderer;
mod scene;
mod texture;

pub use camera::{Camera, CameraProjection};
pub use glb::{GlbAsset, GlbDisplayMode, GlbScene, decode_glb, decode_gltf, load_glb, load_gltf};
pub use material::{
	AlphaMode, FlatColorMaterial, Material, MaterialId, SurfaceMaterial, TextureHandle, UnlitMaterial,
};
pub use mesh::{
	Aabb, compute_bounds, create_cube, create_fullscreen_quad, create_quad, flip_uvs_y, scale,
	transform, translate,
};
pub use renderer::{
	CanvasGridFrame, RenderFrame, Renderer, RendererConfig, SceneGridConfig, ScenePostConfig,
};
pub use scene::{
	MeshData, MeshVertex, Scene, SceneDrawPacket, SceneMaterial, SceneMesh, SceneMeshId, SceneNode,
	SceneNodeId, compile_scene, compile_scene_packets, validate_scene,
};
pub(crate) use texture::texture_from_matrix;
pub use texture::{
	Texture, blit, clear, save_texture_file, texture_from_file, texture_from_file_on,
	texture_from_image, texture_from_rgba8, texture_from_rgba8_on,
};
