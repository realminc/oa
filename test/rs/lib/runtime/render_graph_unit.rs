use std::collections::BTreeMap;

use super::device::logical::image::{TransientAttachmentPool, TransientImageSpec};
use super::graph::executable::QueueAffinity;
use super::graph::render_graph::{
	ImageAccess, ImageSubresourceKey, RenderGraphPlan, RenderPassDesc,
};
use super::{DeviceSelection, RuntimeBuilder, RuntimeRequirements, TimelineWait};

fn test_device_selection() -> DeviceSelection {
	std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.and_then(|v| v.parse::<usize>().ok())
		.map_or(DeviceSelection::Automatic, DeviceSelection::Index)
}

#[test]
#[ignore = "requires a Vulkan graphics device (validated on Intel Iris Xe with VK_LAYER_KHRONOS_validation)"]
fn transient_attachment_pool_aliases_vram_and_executes_render_graph_barriers() {
	let runtime = RuntimeBuilder::new()
		.devices(test_device_selection())
		.requirements(RuntimeRequirements::default().graphics())
		.build()
		.expect("build graphics runtime");
	let handle = runtime.handle();
	let device = handle.device();

	// 5 disjoint/partially overlapping transient scene attachments mirroring a
	// real frame: shadow depth (pass 0..=1), pick ID (1..=2), SSAO raw (2..=3),
	// SSAO blur (3..=4), bloom temp (4..=5).
	let color_usage = vk::ImageUsageFlags::from_raw(
		vk::ImageUsageFlagBits::COLOR_ATTACHMENT_BIT.as_raw()
			| vk::ImageUsageFlagBits::SAMPLED_BIT.as_raw()
			| vk::ImageUsageFlagBits::TRANSFER_DST_BIT.as_raw()
			| vk::ImageUsageFlagBits::TRANSFER_SRC_BIT.as_raw(),
	);
	let depth_usage = vk::ImageUsageFlags::from_raw(
		vk::ImageUsageFlagBits::DEPTH_STENCIL_ATTACHMENT_BIT.as_raw()
			| vk::ImageUsageFlagBits::SAMPLED_BIT.as_raw()
			| vk::ImageUsageFlagBits::TRANSFER_DST_BIT.as_raw(),
	);
	let specs = [
		TransientImageSpec {
			width: 1024,
			height: 1024,
			format: vk::Format::D32_SFLOAT,
			usage: depth_usage,
			aspect: vk::ImageAspectFlags::from_raw(vk::ImageAspectFlagBits::DEPTH_BIT.as_raw()),
			mip_levels: 1,
			samples: vk::SampleCountFlags::from_raw(vk::SampleCountFlagBits::_1_BIT.as_raw()),
			first_pass: 0,
			last_pass: 1,
		},
		TransientImageSpec {
			width: 1024,
			height: 1024,
			format: vk::Format::R32_UINT,
			usage: color_usage,
			aspect: vk::ImageAspectFlags::from_raw(vk::ImageAspectFlagBits::COLOR_BIT.as_raw()),
			mip_levels: 1,
			samples: vk::SampleCountFlags::from_raw(vk::SampleCountFlagBits::_1_BIT.as_raw()),
			first_pass: 1,
			last_pass: 2,
		},
		TransientImageSpec {
			width: 1024,
			height: 1024,
			format: vk::Format::R16G16B16A16_SFLOAT,
			usage: color_usage,
			aspect: vk::ImageAspectFlags::from_raw(vk::ImageAspectFlagBits::COLOR_BIT.as_raw()),
			mip_levels: 1,
			samples: vk::SampleCountFlags::from_raw(vk::SampleCountFlagBits::_1_BIT.as_raw()),
			first_pass: 2,
			last_pass: 3,
		},
		TransientImageSpec {
			width: 1024,
			height: 1024,
			format: vk::Format::R16G16B16A16_SFLOAT,
			usage: color_usage,
			aspect: vk::ImageAspectFlags::from_raw(vk::ImageAspectFlagBits::COLOR_BIT.as_raw()),
			mip_levels: 1,
			samples: vk::SampleCountFlags::from_raw(vk::SampleCountFlagBits::_1_BIT.as_raw()),
			first_pass: 3,
			last_pass: 4,
		},
		TransientImageSpec {
			width: 1024,
			height: 1024,
			format: vk::Format::R16G16B16A16_SFLOAT,
			usage: color_usage,
			aspect: vk::ImageAspectFlags::from_raw(vk::ImageAspectFlagBits::COLOR_BIT.as_raw()),
			mip_levels: 1,
			samples: vk::SampleCountFlags::from_raw(vk::SampleCountFlagBits::_1_BIT.as_raw()),
			first_pass: 4,
			last_pass: 5,
		},
	];

	let pool = TransientAttachmentPool::new(&device, &specs).expect("allocate VMA aliased pool");
	assert!(pool.unaliased_bytes() > 0);
	assert!(pool.aliased_bytes() < pool.unaliased_bytes());
	let saved_pct = pool.saved_bytes() * 100 / pool.unaliased_bytes();
	assert!(
		saved_pct >= 40,
		"expected >= 40% transient VRAM savings from VMA aliasing, got {saved_pct}% ({} -> {} bytes across {} pool(s))",
		pool.unaliased_bytes(),
		pool.aliased_bytes(),
		pool.pool_count(),
	);

	// Compile a render graph over two disjoint color attachments in the pool
	// (attachment 2 in pass 0..=1, attachment 4 in pass 2..=3) plus one dead pass.
	let (img_a, _) = pool.attachment(2);
	let (img_b, _) = pool.attachment(4);
	let dead_img = 0xDEAD_BEEFu64;
	let passes = vec![
		RenderPassDesc {
			name: "clear_a",
			queue: QueueAffinity::Compute,
			reads: vec![],
			writes: vec![(
				ImageSubresourceKey::color(img_a.as_raw(), 0, 1),
				ImageAccess::transfer_dst(true),
			)],
			side_effect: false,
		},
		RenderPassDesc {
			name: "dead_unused",
			queue: QueueAffinity::Compute,
			reads: vec![],
			writes: vec![(
				ImageSubresourceKey::color(dead_img, 0, 1),
				ImageAccess::compute_storage_write(true),
			)],
			side_effect: false,
		},
		RenderPassDesc {
			name: "read_a_final",
			queue: QueueAffinity::Compute,
			reads: vec![(
				ImageSubresourceKey::color(img_a.as_raw(), 0, 1),
				ImageAccess::sampled_read(vk::PipelineStageFlags2::from_raw(
					vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT.as_raw(),
				)),
			)],
			writes: vec![],
			side_effect: true,
		},
		RenderPassDesc {
			name: "clear_b_aliased",
			queue: QueueAffinity::Compute,
			reads: vec![],
			writes: vec![(
				ImageSubresourceKey::color(img_b.as_raw(), 0, 1),
				ImageAccess::transfer_dst(true),
			)],
			side_effect: false,
		},
		RenderPassDesc {
			name: "read_b_final",
			queue: QueueAffinity::Compute,
			reads: vec![(
				ImageSubresourceKey::color(img_b.as_raw(), 0, 1),
				ImageAccess::sampled_read(vk::PipelineStageFlags2::from_raw(
					vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT.as_raw(),
				)),
			)],
			writes: vec![],
			side_effect: true,
		},
	];
	let plan = RenderGraphPlan::compile(&passes, &[img_b.as_raw()], &BTreeMap::new());
	assert_eq!(plan.pruned_passes, vec![1]);
	assert_eq!(plan.live_passes, vec![0, 2, 3, 4]);
	for pass_barriers in &plan.barriers {
		for b in pass_barriers {
			assert_eq!(
				b.src_stage.as_raw() & vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT.as_raw(),
				0,
			);
			assert_eq!(
				b.dst_stage.as_raw() & vk::PipelineStageFlagBits2::ALL_COMMANDS_BIT.as_raw(),
				0,
			);
		}
	}

	// Execute the planned barriers + clears on the real Vulkan device via
	// exact-wait timeline submission (no ALL_COMMANDS_BIT wait).
	let range = vk::ImageSubresourceRange::new()
		.set_aspect_mask(vk::ImageAspectFlagBits::COLOR_BIT)
		.set_base_mip_level(0)
		.set_level_count(1)
		.set_base_array_layer(0)
		.set_layer_count(1);
	let cmd = device
		.record_compute_commands(|cmd| {
			for (step, pass_barriers) in plan.barriers.iter().enumerate() {
				let vk_barriers: Vec<vk::ImageMemoryBarrier2<'static>> =
					pass_barriers.iter().map(|b| b.to_vk()).collect();
				// Before switching aliased memory ownership from img_a to img_b,
				// include an exact memory alias barrier covering img_a's prior transfer write.
				let alias_mem = if step == 2 {
					vec![
						vk::MemoryBarrier2::new()
							.set_src_stage_mask(vk::PipelineStageFlagBits2::TRANSFER_BIT)
							.set_src_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT)
							.set_dst_stage_mask(vk::PipelineStageFlagBits2::TRANSFER_BIT)
							.set_dst_access_mask(vk::AccessFlagBits2::TRANSFER_WRITE_BIT),
					]
				} else {
					Vec::new()
				};
				if !vk_barriers.is_empty() || !alias_mem.is_empty() {
					let dep = vk::DependencyInfo::new()
						.set_memory_barriers(&alias_mem)
						.map_err(crate::Error::from)?
						.set_image_memory_barriers(&vk_barriers)
						.map_err(crate::Error::from)?;
					unsafe { device.pipeline_barrier(cmd, &dep)? };
				}
				if step == 0 {
					let clear = vk::ClearColorValue::new().set_float32([0.25, 0.5, 0.75, 1.0]);
					unsafe {
						device
							.raw()
							.cmd_clear_color_image(
								cmd,
								img_a,
								vk::ImageLayout::TRANSFER_DST_OPTIMAL,
								&clear,
								&[range],
							)
							.map_err(crate::Error::from)?;
					}
				} else if step == 2 {
					let clear = vk::ClearColorValue::new().set_float32([0.9, 0.1, 0.2, 1.0]);
					unsafe {
						device
							.raw()
							.cmd_clear_color_image(
								cmd,
								img_b,
								vk::ImageLayout::TRANSFER_DST_OPTIMAL,
								&clear,
								&[range],
							)
							.map_err(crate::Error::from)?;
					}
				}
			}
			Ok(())
		})
		.expect("record aliased render-graph commands");

	// Submit directly with zero waits on epoch 1, then a second command with an
	// exact COMPUTE_SHADER_BIT wait on epoch 1.
	let epoch1 = 1u64;
	device
		.submit_with_waits(&cmd, epoch1, &[])
		.expect("submit epoch 1 without ALL_COMMANDS_BIT wait");
	let cmd2 = device
		.record_compute_commands(|_| Ok(()))
		.expect("record followup compute cmd");
	let waits = [TimelineWait {
		epoch: epoch1,
		stage_mask: vk::PipelineStageFlags2::from_raw(
			vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT.as_raw(),
		),
	}];
	device
		.submit_with_waits(&cmd2, 2, &waits)
		.expect("submit epoch 2 with exact COMPUTE_SHADER_BIT wait");
	device.wait(2).expect("wait timeline epoch 2");
	device.free(cmd);
	device.free(cmd2);
	drop(pool);
	drop(runtime);
}

#[test]
#[ignore = "requires libslang-compiler and a Vulkan graphics device (validated on Intel Iris Xe)"]
fn jit_scene_post_fragment_specializes_and_dead_code_eliminates_disabled_flags() {
	use super::device::logical::pipeline::render::SCENE_POST_JIT_SOURCE;
	use super::dna::compiler::{SlangCompiler, SlangStage, validate_with_spirv_tools};

	let compiler = SlangCompiler::open_default().expect("open libslang-compiler");
	let bounded = cfg!(oa_profile = "compatibility");

	let minimal_flags: u32 = 1; // POST_TONEMAP only
	let full_flags: u32 = 0x000F_FFFF; // all post flags enabled
	let minimal_src =
		format!("#define OA_SPECIALIZED_POST_FLAGS {minimal_flags}u\n{SCENE_POST_JIT_SOURCE}");
	let full_src =
		format!("#define OA_SPECIALIZED_POST_FLAGS {full_flags}u\n{SCENE_POST_JIT_SOURCE}");

	let minimal_words = compiler
		.compile_stage_source(&minimal_src, "main", SlangStage::Fragment, bounded)
		.expect("compile minimal specialized scene_post fragment");
	validate_with_spirv_tools(&minimal_words, bounded).expect("spirv-val minimal scene_post");

	let full_words = compiler
		.compile_stage_source(&full_src, "main", SlangStage::Fragment, bounded)
		.expect("compile full specialized scene_post fragment");
	validate_with_spirv_tools(&full_words, bounded).expect("spirv-val full scene_post");

	assert!(
		minimal_words.len() * 2 < full_words.len(),
		"expected >= 50% DCE reduction in specialized scene_post SPIR-V ({} words vs {} words)",
		minimal_words.len(),
		full_words.len(),
	);
	eprintln!(
		"scene_post JIT DCE: full={} words -> minimal={} words ({:.1}% reduction)",
		full_words.len(),
		minimal_words.len(),
		(1.0 - minimal_words.len() as f64 / full_words.len() as f64) * 100.0,
	);
	drop(compiler);

	// Verify zero-hitch background admission + Vulkan pipeline publication on Intel Iris Xe.
	let runtime = RuntimeBuilder::new()
		.devices(test_device_selection())
		.requirements(RuntimeRequirements::default().graphics())
		.build()
		.expect("build graphics runtime");
	let handle = runtime.handle();
	let post_layouts = handle
		.create_unlit_descriptor_layouts(true)
		.expect("create post layouts");
	let surface_layouts = handle
		.create_surface_descriptor_layouts()
		.expect("create surface layouts");

	// Frame 0: queues background compile and returns None immediately (zero hitch).
	let first = handle.jit_admit_scene_post_pipeline(
		minimal_flags,
		post_layouts.sampler_layout,
		surface_layouts.scene_layout,
	);
	assert!(
		first.is_none(),
		"frame 0 must return None immediately (zero hitch)"
	);

	// Poll until the background `oa-jit-compile` thread publishes the specialized pipeline.
	let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
	let mut published = None;
	while std::time::Instant::now() < deadline {
		if let Some(pipe) = handle.jit_admit_scene_post_pipeline(
			minimal_flags,
			post_layouts.sampler_layout,
			surface_layouts.scene_layout,
		) {
			published = Some(pipe);
			break;
		}
		std::thread::sleep(std::time::Duration::from_millis(20));
	}
	assert!(
		published.is_some(),
		"background JIT worker should publish specialized scene_post GraphicsPipeline"
	);
	assert_eq!(handle.jit_graphics_specialization_count(), 1);
	drop(published);
	drop(post_layouts);
	drop(surface_layouts);
	drop(runtime);
}

#[test]
#[ignore = "requires libslang-compiler and a Vulkan graphics device (validated on Intel Iris Xe)"]
fn dna_fused_ss_post_compiles_validates_and_measures_closed_loop_route_timings() {
	use super::dna::compiler::{SlangCompiler, SlangStage, validate_with_spirv_tools};
	use super::dna::render_fusion::{FusedSsSpec, emit_fused_ss_blur_slang};

	// 1. Verify Slang compilation, spirv-val, and compile-time DCE between AO-only and AO+GI.
	let compiler = SlangCompiler::open_default().expect("open libslang-compiler");
	let bounded = cfg!(oa_profile = "compatibility");
	let ao_only = FusedSsSpec::from_params(0b0001, 1.0, 32 * 1024).expect("ao-only spec");
	let ao_gi = FusedSsSpec::from_params(0b0011, 1.0, 32 * 1024).expect("ao+gi spec");

	let ao_only_words = compiler
		.compile_stage_source(
			&emit_fused_ss_blur_slang(&ao_only),
			"main",
			SlangStage::Compute,
			bounded,
		)
		.expect("compile DNA fused AO-only shader");
	validate_with_spirv_tools(&ao_only_words, bounded).expect("spirv-val fused AO-only");

	let ao_gi_words = compiler
		.compile_stage_source(
			&emit_fused_ss_blur_slang(&ao_gi),
			"main",
			SlangStage::Compute,
			bounded,
		)
		.expect("compile DNA fused AO+GI shader");
	validate_with_spirv_tools(&ao_gi_words, bounded).expect("spirv-val fused AO+GI");

	assert!(
		ao_only_words.len() < ao_gi_words.len(),
		"expected DCE to shrink AO-only fused shader ({} vs {} words)",
		ao_only_words.len(),
		ao_gi_words.len(),
	);
	eprintln!(
		"DNA halo-tiled SS fusion SPIR-V: AO+GI={} words, AO-only={} words (LDS={} B)",
		ao_gi_words.len(),
		ao_only_words.len(),
		ao_gi.shared_memory_bytes(),
	);
	drop(compiler);

	// 2. End-to-end closed-loop autotuning + pixel parity on Intel Iris Xe.
	#[cfg(feature = "render")]
	{
		use crate::Color;
		use crate::render::{
			Camera, Renderer, RendererConfig, Scene, SceneMesh, SceneMeshId, SceneNode, SceneNodeId,
			ScenePostConfig, create_cube,
		};
		use crate::vlm::Vec3;

		let runtime = RuntimeBuilder::new()
			.devices(test_device_selection())
			.requirements(RuntimeRequirements::default().graphics())
			.build()
			.expect("build graphics runtime");
		let renderer = Renderer::new(
			&runtime,
			RendererConfig {
				width: 256,
				height: 256,
				target_slot_count: 1,
				max_vertex_count: 4096,
				max_index_count: 8192,
				max_materials_per_scene: 4,
				clear_color: Color::new(0.08, 0.09, 0.11, 1.0),
				..Default::default()
			},
		)
		.expect("create renderer");
		let cube = create_cube(1.4).expect("create cube");
		let mut scene = Scene::default();
		scene.meshes.push(SceneMesh {
			id: SceneMeshId(1),
			name: "cube".into(),
			data: cube,
		});
		scene.nodes.push(SceneNode {
			id: SceneNodeId(1),
			name: "cube".into(),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(1),
			material: None,
			local_transform: Default::default(),
			visible: true,
		});
		let camera = Camera::new_perspective(
			Vec3 {
				x: 1.8,
				y: 1.4,
				z: 2.4,
			},
			Vec3::default(),
			50.0,
			1.0,
			0.1,
			20.0,
		);
		let post = ScenePostConfig {
			enabled: true,
			tone_mapping: true,
			ambient_occlusion: true,
			ambient_occlusion_softness: 1.0,
			indirect_lighting: true,
			..Default::default()
		};

		// Frame 0 queues DNA compilation and executes the split baseline.
		renderer
			.begin_frame_scene_with_post(&scene, &camera, Some(&post))
			.expect("frame 0 begin");
		let split_pixels = renderer
			.submit_frame()
			.expect("frame 0 submit")
			.consume_readback()
			.expect("frame 0 readback");

		// Let the background `oa-jit-compile` thread finish compiling the fused kernel.
		std::thread::sleep(std::time::Duration::from_millis(600));

		// Run 12 frames so dna::tuning collects live GPU timestamps for BOTH
		// Specialized (DNA halo-fused) and Tape (split 3-pass) routes.
		let mut fused_pixels = Vec::new();
		for _ in 0..12 {
			renderer.collect().expect("collect slot");
			renderer
				.begin_frame_scene_with_post(&scene, &camera, Some(&post))
				.expect("begin frame");
			fused_pixels = renderer
				.submit_frame()
				.expect("submit frame")
				.consume_readback()
				.expect("readback frame");
		}
		assert_eq!(split_pixels.len(), fused_pixels.len());
		let mean_abs_diff = split_pixels
			.iter()
			.zip(fused_pixels.iter())
			.map(|(&a, &b)| f64::from(a.abs_diff(b)))
			.sum::<f64>()
			/ split_pixels.len() as f64;
		assert!(
			mean_abs_diff < 2.0,
			"DNA halo-fused SS post must closely match split 3-pass output (mean_abs_diff={mean_abs_diff:.3})"
		);

		// Verify closed-loop GPU RouteTimings observations were recorded for both routes.
		let handle = runtime.handle();
		// Match flags: do_ao=1 | do_gi=2 | premultiplied=4 | gpu_exposure=0 (auto_exposure off by default).
		let mut found_obs = None;
		for flags in [0b0011u32, 0b0111u32, 0b1011u32, 0b1111u32] {
			if let Some(spec) = FusedSsSpec::from_params(flags, 1.0, 32 * 1024) {
				let sig = spec.route_signature(128, 128);
				if let Some(obs) = handle.jit_route_observation(sig) {
					found_obs = Some((flags, obs));
					break;
				}
			}
		}
		let (flags, obs) =
			found_obs.expect("expected closed-loop RouteTimings observation for SS post");
		eprintln!(
			"Iris Xe closed-loop SS post autotuner (flags=0x{flags:x}): selected_fused={}, fused_p50={:?}ns (n={}), split_p50={:?}ns (n={}), mean_abs_diff={mean_abs_diff:.3}",
			obs.specialized_selected,
			obs.specialized_p50_ns,
			obs.specialized_samples,
			obs.tape_p50_ns,
			obs.tape_samples,
		);
		assert!(
			obs.specialized_p50_ns.is_some_and(|ns| ns > 0) && obs.tape_p50_ns.is_some_and(|ns| ns > 0),
			"expected nonzero live GPU medians for both routes: {obs:?}"
		);
		renderer.close().expect("close renderer");
	}
}
