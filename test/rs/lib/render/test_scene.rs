//! External contracts for scene picking and camera view rays.
//!
//! Covers: pick_node, Camera::try_view_ray.

use oa::{
	Transform,
	render::{
		Camera, MeshData, Scene, SceneMesh, SceneMeshId, SceneNode, SceneNodeId, create_cube, pick_node,
	},
	vlm::{INVERSE_TOLERANCE, Ray, Vec3, Viewport},
};

fn cube_mesh() -> MeshData {
	create_cube(2.0).expect("create_cube")
}

fn node(id: u64, mesh: u64, transform: Transform, visible: bool) -> SceneNode {
	SceneNode {
		id: SceneNodeId(id),
		name: format!("node{id}"),
		parent: SceneNodeId(0),
		mesh: SceneMeshId(mesh),
		material: None,
		local_transform: transform,
		visible,
	}
}

fn single_cube_scene() -> Scene {
	Scene {
		stage_root: None,
		texture_paths: Vec::new(),
		meshes: vec![SceneMesh {
			id: SceneMeshId(1),
			name: "cube".into(),
			data: cube_mesh(),
		}],
		materials: vec![],
		nodes: vec![node(1, 1, Transform::new(), true)],
		cameras: Vec::new(),
		lights: Vec::new(),
		default_camera: None,
	}
}

fn ray(x: f32, y: f32, z: f32, dx: f32, dy: f32, dz: f32) -> Ray {
	Ray::try_new(
		Vec3 { x, y, z },
		Vec3 {
			x: dx,
			y: dy,
			z: dz,
		},
	)
	.expect("valid ray")
}

// ── pick_node ─────────────────────────────────────────────────────────────────

#[test]
fn pick_hits_cube_front_face() {
	let scene = single_cube_scene();
	// Cube is 2×2×2 centered at origin: the +Z face sits at z = 1.
	let hit = pick_node(
		&scene,
		ray(0.0, 0.0, 5.0, 0.0, 0.0, -1.0),
		INVERSE_TOLERANCE,
	)
	.expect("front-face hit");
	assert_eq!(hit.node, 0);
	assert!((hit.distance - 4.0).abs() < 1e-5, "{}", hit.distance);
	assert!((hit.point.z - 1.0).abs() < 1e-5, "{:?}", hit.point);
	assert!(hit.point.x.abs() < 1e-5 && hit.point.y.abs() < 1e-5);
}

#[test]
fn pick_misses_empty_space() {
	let scene = single_cube_scene();
	assert!(pick_node(&scene, ray(0.0, 0.0, 5.0, 0.0, 1.0, 0.0), INVERSE_TOLERANCE).is_none());
	// Grazes past the cube's +X side.
	assert!(
		pick_node(
			&scene,
			ray(5.0, 0.0, 5.0, 0.0, 0.0, -1.0),
			INVERSE_TOLERANCE
		)
		.is_none()
	);
}

#[test]
fn pick_rejects_hits_behind_the_origin() {
	let scene = single_cube_scene();
	assert!(pick_node(&scene, ray(0.0, 0.0, 5.0, 0.0, 0.0, 1.0), INVERSE_TOLERANCE).is_none());
}

#[test]
fn pick_returns_the_nearest_node() {
	let mut scene = single_cube_scene();
	// Second cube translated further down -Z; the front cube must win.
	let mut far = Transform::new();
	far.set_position(Vec3 {
		x: 0.0,
		y: 0.0,
		z: -4.0,
	});
	scene.nodes.push(node(2, 1, far, true));
	let hit = pick_node(
		&scene,
		ray(0.0, 0.0, 5.0, 0.0, 0.0, -1.0),
		INVERSE_TOLERANCE,
	)
	.expect("nearest hit");
	assert_eq!(hit.node, 0);
	assert!((hit.distance - 4.0).abs() < 1e-5, "{}", hit.distance);
}

#[test]
fn pick_respects_node_translation() {
	let mut scene = single_cube_scene();
	let mut offset = Transform::new();
	offset.set_position(Vec3 {
		x: 0.0,
		y: 0.0,
		z: -2.0,
	});
	scene.nodes[0].local_transform = offset;
	// The +Z face now sits at z = -1: 6 units from the origin.
	let hit = pick_node(
		&scene,
		ray(0.0, 0.0, 5.0, 0.0, 0.0, -1.0),
		INVERSE_TOLERANCE,
	)
	.expect("translated hit");
	assert!((hit.distance - 6.0).abs() < 1e-5, "{}", hit.distance);
	assert!((hit.point.z + 1.0).abs() < 1e-5, "{:?}", hit.point);
}

#[test]
fn pick_scales_distances_in_world_units() {
	let mut scene = single_cube_scene();
	// Double the cube along Z: the +Z face moves to z = 2.
	let mut scaled = Transform::new();
	scaled.set_scale(Vec3 {
		x: 1.0,
		y: 1.0,
		z: 2.0,
	});
	scene.nodes[0].local_transform = scaled;
	let hit = pick_node(
		&scene,
		ray(0.0, 0.0, 5.0, 0.0, 0.0, -1.0),
		INVERSE_TOLERANCE,
	)
	.expect("scaled hit");
	assert!((hit.distance - 3.0).abs() < 1e-5, "{}", hit.distance);
	assert!((hit.point.z - 2.0).abs() < 1e-5, "{:?}", hit.point);
}

#[test]
fn pick_skips_invisible_nodes() {
	let scene = Scene {
		stage_root: None,
		texture_paths: Vec::new(),
		default_camera: None,
		meshes: vec![SceneMesh {
			id: SceneMeshId(1),
			name: "cube".into(),
			data: cube_mesh(),
		}],
		materials: vec![],
		nodes: vec![node(1, 1, Transform::new(), false)],
		cameras: Vec::new(),
		lights: Vec::new(),
	};
	assert!(
		pick_node(
			&scene,
			ray(0.0, 0.0, 5.0, 0.0, 0.0, -1.0),
			INVERSE_TOLERANCE
		)
		.is_none()
	);
}

#[test]
fn pick_skips_nodes_hidden_by_parent() {
	let mut scene = single_cube_scene();
	// Parent group node (no mesh) hidden; the cube is its child.
	scene.nodes[0].parent = SceneNodeId(9);
	scene.nodes.push(SceneNode {
		id: SceneNodeId(9),
		name: "group".into(),
		parent: SceneNodeId(0),
		mesh: SceneMeshId(0),
		material: None,
		local_transform: Transform::new(),
		visible: false,
	});
	assert!(
		pick_node(
			&scene,
			ray(0.0, 0.0, 5.0, 0.0, 0.0, -1.0),
			INVERSE_TOLERANCE
		)
		.is_none()
	);
}

#[test]
fn pick_reports_barycentric_and_triangle() {
	let scene = single_cube_scene();
	// Aim slightly right of center through the +Z face; whichever of the
	// face's two triangles is hit, the barycentric weights stay in [0, 1].
	let hit = pick_node(
		&scene,
		ray(0.3, -0.2, 5.0, 0.0, 0.0, -1.0),
		INVERSE_TOLERANCE,
	)
	.expect("barycentric hit");
	assert!(hit.barycentric.x >= 0.0 && hit.barycentric.y >= 0.0);
	assert!(hit.barycentric.x + hit.barycentric.y <= 1.0 + 1e-6);
	assert!(hit.triangle < 12);
}

#[test]
fn pick_uses_cached_blas_bvh_for_high_poly_mesh() {
	// 12x16 subdivided UV sphere = 384 triangles (> MESH_BVH_THRESHOLD),
	// exercising cached per-mesh BLAS BVH construction, cache hits, and
	// front-to-back node pruning.
	let stacks = 12usize;
	let slices = 16usize;
	let mut vertices = Vec::new();
	let mut indices = Vec::new();
	for s in 0..=stacks {
		let phi = std::f32::consts::PI * (s as f32 / stacks as f32);
		let y = phi.cos();
		let r = phi.sin();
		for k in 0..=slices {
			let theta = std::f32::consts::TAU * (k as f32 / slices as f32);
			let pos = Vec3 {
				x: r * theta.cos(),
				y,
				z: r * theta.sin(),
			};
			vertices.push(oa::render::MeshVertex {
				position: pos,
				normal: pos,
				uv: oa::vlm::Vec2 { x: 0.0, y: 0.0 },
				color: oa::vlm::Vec4 {
					x: 1.0,
					y: 1.0,
					z: 1.0,
					w: 1.0,
				},
			});
		}
	}
	let ring = (slices + 1) as u32;
	for s in 0..stacks as u32 {
		for k in 0..slices as u32 {
			let i0 = s * ring + k;
			let i1 = i0 + 1;
			let i2 = i0 + ring;
			let i3 = i2 + 1;
			indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
		}
	}
	let mut sphere = MeshData {
		vertices,
		indices,
		..MeshData::default()
	};
	oa::render::compute_bounds(&mut sphere);
	assert!(sphere.indices.len() / 3 >= 64);
	let mut back_tr = Transform::new();
	back_tr.set_position(Vec3 {
		x: 0.0,
		y: 0.0,
		z: -3.0,
	});
	let scene = Scene {
		meshes: vec![SceneMesh {
			id: SceneMeshId(1),
			name: "sphere".into(),
			data: sphere,
		}],
		nodes: vec![
			node(1, 1, Transform::new(), true),
			node(2, 1, back_tr, true),
		],
		..Scene::default()
	};
	// First ray builds BLAS BVH; second ray reuses cached BVH and must agree identically.
	let r = ray(0.15, -0.1, 5.0, 0.0, 0.0, -1.0);
	let hit1 = pick_node(&scene, r, INVERSE_TOLERANCE).expect("front sphere hit");
	let hit2 = pick_node(&scene, r, INVERSE_TOLERANCE).expect("cached front sphere hit");
	assert_eq!(hit1.node, 0);
	assert_eq!(hit1.triangle, hit2.triangle);
	assert!((hit1.distance - hit2.distance).abs() < 1e-6);
	// Sphere radius 1 at origin: surface hit from z=5 at (0.15,-0.1) is near z = sqrt(1 - 0.0325) ~= 0.9836.
	assert!((hit1.point.z - (1.0f32 - 0.15 * 0.15 - 0.1 * 0.1).sqrt()).abs() < 0.05);
	// Off-sphere miss.
	assert!(
		pick_node(
			&scene,
			ray(2.0, 0.0, 5.0, 0.0, 0.0, -1.0),
			INVERSE_TOLERANCE
		)
		.is_none()
	);
	// Ray from behind hits back sphere (node 1) first.
	let back_hit = pick_node(
		&scene,
		ray(0.0, 0.0, -8.0, 0.0, 0.0, 1.0),
		INVERSE_TOLERANCE,
	)
	.expect("back hit");
	assert_eq!(back_hit.node, 1);
}

// ── Camera::try_view_ray ──────────────────────────────────────────────────────

fn viewport() -> Viewport {
	Viewport {
		x: 0.0,
		y: 0.0,
		width: 100.0,
		height: 100.0,
		min_depth: 0.0,
		max_depth: 1.0,
	}
}

#[test]
fn view_ray_center_pixel_points_at_target() {
	// Camera at (0,0,5) looking at the origin down -Z.
	let camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 5.0,
		},
		Vec3::default(),
		60.0,
		1.0,
		0.1,
		100.0,
	);
	let ray = camera
		.try_view_ray(viewport(), 50.0, 50.0, INVERSE_TOLERANCE)
		.expect("center ray");
	assert!((ray.direction.z + 1.0).abs() < 1e-5, "{:?}", ray.direction);
	assert!(ray.direction.x.abs() < 1e-5 && ray.direction.y.abs() < 1e-5);
	// The ray passes through the origin.
	let t = (Vec3::default() - ray.origin).dot(ray.direction);
	let nearest = ray.point_at(t);
	assert!(nearest.length() < 1e-4, "{:?}", nearest);
}

#[test]
fn view_ray_tilts_toward_viewport_corners() {
	let camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 5.0,
		},
		Vec3::default(),
		60.0,
		1.0,
		0.1,
		100.0,
	);
	let top_left = camera
		.try_view_ray(viewport(), 0.0, 0.0, INVERSE_TOLERANCE)
		.expect("corner ray");
	// Top-left pixel: x tilts left, y tilts up.
	assert!(top_left.direction.x < -0.1);
	assert!(top_left.direction.y > 0.1);
	assert!(top_left.direction.z < -0.5);
}

#[test]
fn view_ray_orthographic_offsets_origin_not_direction() {
	// Ortho cameras produce parallel rays: direction is always forward and
	// the origin slides across the image plane.
	let mut camera = Camera::new_orthographic(4.0, 4.0, 0.1, 100.0);
	camera.set_position(Vec3 {
		x: 0.0,
		y: 0.0,
		z: 5.0,
	});
	camera.look_at(Vec3::default());
	let center = camera
		.try_view_ray(viewport(), 50.0, 50.0, INVERSE_TOLERANCE)
		.expect("ortho center");
	assert!((center.direction.z + 1.0).abs() < 1e-5);
	let corner = camera
		.try_view_ray(viewport(), 0.0, 0.0, INVERSE_TOLERANCE)
		.expect("ortho corner");
	assert!((corner.direction.z + 1.0).abs() < 1e-5);
	// Top-left pixel of a 4×4 ortho box maps to x = -2, y = +2: the
	// rasterized image has world-up at the top of the framebuffer.
	assert!((corner.origin.x + 2.0).abs() < 1e-4, "{:?}", corner.origin);
	assert!((corner.origin.y - 2.0).abs() < 1e-4, "{:?}", corner.origin);
}

#[test]
fn view_ray_rejects_invalid_viewport() {
	let camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 5.0,
		},
		Vec3::default(),
		60.0,
		1.0,
		0.1,
		100.0,
	);
	let empty = Viewport {
		width: 0.0,
		..viewport()
	};
	assert!(
		camera
			.try_view_ray(empty, 50.0, 50.0, INVERSE_TOLERANCE)
			.is_none()
	);
}

#[test]
fn pick_parallel_top_down_bvh_for_dense_mesh() {
	// 80x80 grid = 12,800 triangles (> 8192 parallel BVH threshold), exercising
	// both parallel triangle-bounds computation and parallel top-down subtree
	// construction with deterministic flat-array stitching.
	let grid = 80usize;
	let mut vertices = Vec::with_capacity((grid + 1) * (grid + 1));
	let mut indices = Vec::with_capacity(grid * grid * 6);
	for iy in 0..=grid {
		let y = -1.0 + 2.0 * (iy as f32 / grid as f32);
		for ix in 0..=grid {
			let x = -1.0 + 2.0 * (ix as f32 / grid as f32);
			vertices.push(oa::render::MeshVertex {
				position: Vec3 { x, y, z: 0.0 },
				normal: Vec3 {
					x: 0.0,
					y: 0.0,
					z: 1.0,
				},
				uv: oa::vlm::Vec2 { x: 0.0, y: 0.0 },
				color: oa::vlm::Vec4 {
					x: 1.0,
					y: 1.0,
					z: 1.0,
					w: 1.0,
				},
			});
		}
	}
	let stride = (grid + 1) as u32;
	for iy in 0..grid as u32 {
		for ix in 0..grid as u32 {
			let v00 = iy * stride + ix;
			let v10 = v00 + 1;
			let v01 = v00 + stride;
			let v11 = v01 + 1;
			indices.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
		}
	}
	let mut mesh = MeshData {
		vertices,
		indices,
		..MeshData::default()
	};
	oa::render::compute_bounds(&mut mesh);
	let scene = Scene {
		meshes: vec![SceneMesh {
			id: SceneMeshId(1),
			name: "dense_plane".into(),
			data: mesh,
		}],
		nodes: vec![node(1, 1, Transform::new(), true)],
		..Scene::default()
	};
	for (ox, oy) in [(0.0, 0.0), (-0.73, 0.41), (0.62, -0.58)] {
		let hit = pick_node(&scene, ray(ox, oy, 3.0, 0.0, 0.0, -1.0), INVERSE_TOLERANCE)
			.expect("dense parallel BVH ray hit");
		assert_eq!(hit.node, 0);
		assert!((hit.distance - 3.0).abs() < 1e-4, "dist={}", hit.distance);
	}
	assert!(
		pick_node(
			&scene,
			ray(2.5, 0.0, 3.0, 0.0, 0.0, -1.0),
			INVERSE_TOLERANCE
		)
		.is_none()
	);
}
