//! External contracts for Render values and operations.

#[macro_use]
#[path = "../support/test_vk.rs"]
mod test_vk_fixture;

#[path = "render/test_glb.rs"]
mod glb;

#[path = "render/test_ktx2.rs"]
mod ktx2;

#[path = "render/test_material.rs"]
mod material;

#[path = "render/test_materialx.rs"]
mod materialx;

#[path = "render/test_mesh.rs"]
mod mesh;

#[path = "render/test_presenter.rs"]
mod presenter;

#[path = "render/test_scene.rs"]
mod scene;

#[path = "render/test_texture.rs"]
mod texture;

#[path = "render/test_ui.rs"]
mod ui;

#[path = "render/test_usd.rs"]
mod usd;

#[path = "render/test_viewer.rs"]
mod viewer;
