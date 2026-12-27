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

	// 1. Verify Slang compilation, spirv-val, f16 LDS savings, and compile-time DCE.
	let compiler = SlangCompiler::open_default().expect("open libslang-compiler");
	let bounded = cfg!(oa_profile = "compatibility");
	let ao_only = FusedSsSpec::from_params(0b0001, 1.0, 32 * 1024).expect("ao-only spec");
	let ao_gi = FusedSsSpec::from_params(0b0011, 1.0, 32 * 1024).expect("ao+gi spec");
	let ao_gi_f16 =
		FusedSsSpec::from_params_with_f16(0b0011, 1.0, 32 * 1024, true).expect("ao+gi f16 spec");
	assert!(
		ao_gi_f16.shared_memory_bytes() * 3 < ao_gi.shared_memory_bytes() * 2,
		"expected f16 LDS to shrink shared memory significantly ({} B vs {} B)",
		ao_gi_f16.shared_memory_bytes(),
		ao_gi.shared_memory_bytes(),
	);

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

	let ao_gi_f16_words = compiler
		.compile_stage_source(
			&emit_fused_ss_blur_slang(&ao_gi_f16),
			"main",
			SlangStage::Compute,
			bounded,
		)
		.expect("compile DNA fused AO+GI f16 shader");
	validate_with_spirv_tools(&ao_gi_f16_words, bounded).expect("spirv-val fused AO+GI f16");

	assert!(
		ao_only_words.len() < ao_gi_words.len(),
		"expected DCE to shrink AO-only fused shader ({} vs {} words)",
		ao_only_words.len(),
		ao_gi_words.len(),
	);
	eprintln!(
		"DNA halo-tiled SS fusion SPIR-V: AO+GI={} words (LDS={} B), AO+GI-f16={} words (LDS={} B), AO-only={} words",
		ao_gi_words.len(),
		ao_gi.shared_memory_bytes(),
		ao_gi_f16_words.len(),
		ao_gi_f16.shared_memory_bytes(),
		ao_only_words.len(),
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

		// Wait for the background `oa-jit-compile` thread to finish queued compiles
		// (scene_post, surface feature specialization, and the f16 DNA fused SS kernel).
		let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
		while runtime.handle().has_pending_graphics_jit() && std::time::Instant::now() < deadline {
			std::thread::sleep(std::time::Duration::from_millis(25));
		}
		std::thread::sleep(std::time::Duration::from_millis(250));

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
		'search: for use_f16 in [true, false] {
			for flags in [0b0011u32, 0b0111u32, 0b1011u32, 0b1111u32] {
				if let Some(spec) = FusedSsSpec::from_params_with_f16(flags, 1.0, 32 * 1024, use_f16) {
					let sig = spec.route_signature(128, 128);
					if let Some(obs) = handle.jit_route_observation(sig) {
						found_obs = Some((flags, use_f16, obs));
						break 'search;
					}
				}
			}
		}
		let (flags, use_f16, obs) =
			found_obs.expect("expected closed-loop RouteTimings observation for SS post");
		eprintln!(
			"Iris Xe closed-loop SS post autotuner (flags=0x{flags:x}, f16={use_f16}): selected_fused={}, fused_p50={:?}ns (n={}), split_p50={:?}ns (n={}), mean_abs_diff={mean_abs_diff:.3}",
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

#[test]
#[ignore = "requires libslang-compiler and a Vulkan graphics device (validated on Intel Iris Xe)"]
fn phase4_surface_feature_jit_and_post_compute_transient_aliasing() {
	use super::device::logical::image::PostComputeTargets;
	use super::device::logical::pipeline::render::SURFACE_JIT_SOURCE;
	use super::dna::compiler::{SlangCompiler, SlangStage, validate_with_spirv_tools};

	let compiler = SlangCompiler::open_default().expect("open libslang-compiler");
	let bounded = cfg!(oa_profile = "compatibility");
	let uber_words = compiler
		.compile_stage_source(SURFACE_JIT_SOURCE, "main", SlangStage::Fragment, bounded)
		.expect("compile uber surface fragment");
	validate_with_spirv_tools(&uber_words, bounded).expect("spirv-val uber surface");

	// GLB_RENDERED (5) + normal map (1<<4) + IBL ready (1<<11) + hardware back-face cull (1<<13)
	let spec_flags: u32 = 5 | (1 << 4) | (1 << 11) | (1 << 13);
	let spec_src = format!(
		"#define SURFACE_MRT_GBUFFER 1\n#define OA_SPECIALIZED_SURFACE_FLAGS {spec_flags}u\n{SURFACE_JIT_SOURCE}"
	);
	let spec_words = compiler
		.compile_stage_source(&spec_src, "main", SlangStage::Fragment, bounded)
		.expect("compile specialized surface fragment");
	validate_with_spirv_tools(&spec_words, bounded).expect("spirv-val specialized surface");

	let reduction = (1.0 - spec_words.len() as f64 / uber_words.len() as f64) * 100.0;
	eprintln!(
		"Phase 4E surface.frag JIT DCE: uber={} words -> specialized={} words ({reduction:.1}% reduction)",
		uber_words.len(),
		spec_words.len(),
	);
	assert!(
		spec_words.len() * 2 < uber_words.len(),
		"expected >= 50% DCE reduction in specialized surface SPIR-V ({} vs {} words)",
		spec_words.len(),
		uber_words.len(),
	);
	// Verify zero OpKill (opcode 252) in opaque hardware-culled specialized SPIR-V (Early-Z active).
	let mut idx = 5usize; // skip 5-word SPIR-V header
	let mut kill_count = 0usize;
	while idx < spec_words.len() {
		let word = spec_words[idx];
		let op = word & 0xFFFF;
		let wc = ((word >> 16) as usize).max(1);
		if op == 252 {
			kill_count += 1;
		}
		idx += wc;
	}
	assert_eq!(
		kill_count, 0,
		"opaque hardware-culled specialized surface SPIR-V must not emit OpKill"
	);
	// Verify Wave 3A bits 14 (local lights) + 15 (shadows) DCE:
	// spec_flags has bits 14 & 15 == 0; compare against with_lights_flags (bits 14 & 15 == 1).
	let with_lights_flags: u32 = spec_flags | (1 << 14) | (1 << 15);
	let with_lights_src = format!(
		"#define SURFACE_MRT_GBUFFER 1\n#define OA_SPECIALIZED_SURFACE_FLAGS {with_lights_flags}u\n{SURFACE_JIT_SOURCE}"
	);
	let with_lights_words = compiler
		.compile_stage_source(&with_lights_src, "main", SlangStage::Fragment, bounded)
		.expect("compile specialized surface fragment with local lights + shadows");
	validate_with_spirv_tools(&with_lights_words, bounded)
		.expect("spirv-val specialized surface with lights");
	let extra_dce = (1.0 - spec_words.len() as f64 / with_lights_words.len() as f64) * 100.0;
	eprintln!(
		"Wave 3A bits 14-15 DCE: with_lights={} words -> no_lights_no_shadows={} words ({extra_dce:.1}% further reduction)",
		with_lights_words.len(),
		spec_words.len(),
	);
	assert!(
		spec_words.len() < with_lights_words.len(),
		"expected bits 14-15=0 ({}) to shrink SPIR-V below bits 14-15=1 ({})",
		spec_words.len(),
		with_lights_words.len(),
	);
	drop(compiler);

	// Verify live PostComputeTargets TransientAttachmentPool VMA aliasing on GPU.
	let runtime = RuntimeBuilder::new()
		.devices(test_device_selection())
		.requirements(RuntimeRequirements::default().graphics())
		.build()
		.expect("build graphics runtime");
	let handle = runtime.handle();
	let device = handle.device();
	let post_targets = PostComputeTargets::new(&device, 1920, 1080).expect("PostComputeTargets::new");
	eprintln!(
		"Phase 4C live PostComputeTargets aliasing (1080p): unaliased={} B, aliased={} B, saved={} B ({} pools)",
		post_targets.fx_pool.unaliased_bytes(),
		post_targets.fx_pool.aliased_bytes(),
		post_targets.fx_pool.saved_bytes(),
		post_targets.fx_pool.pool_count(),
	);
	assert!(
		post_targets.fx_pool.saved_bytes() > 0,
		"expected live VMA aliasing savings between ss_b and post-SS targets"
	);
	drop(post_targets);
	drop(device);
	drop(runtime);
}

#[cfg(feature = "render")]
#[test]
#[ignore = "requires Vulkan graphics device (validated on Intel Iris Xe)"]
fn phase4_wave3a_z_prepass_bloom_spd_and_light_dce() {
	use crate::render::{
		Camera, Material, MaterialId, Renderer, RendererConfig, Scene, SceneMaterial, SceneMesh,
		SceneMeshId, SceneNode, SceneNodeId, ScenePostConfig, SurfaceMaterial, create_sphere,
	};
	use crate::vlm::Vec3;
	use crate::{Color, Transform};

	let runtime = RuntimeBuilder::new()
		.devices(test_device_selection())
		.requirements(RuntimeRequirements::default().graphics())
		.build()
		.expect("build graphics runtime");

	// Build a dense opaque multi-mesh scene exceeding the Z-prepass threshold
	// (>= 8 non-masked opaque draws AND >= 16,384 triangles): 10 overlapping
	// subdivided 32x32 UV-spheres (~10 * 2,048 = 20,480 tris).
	let mut scene = Scene::default();
	let sphere = create_sphere(0.65, 32, 32).expect("sphere mesh");
	scene.meshes.push(SceneMesh {
		id: SceneMeshId(1),
		name: "sphere".into(),
		data: sphere,
	});
	scene.materials.push(SceneMaterial {
		id: MaterialId(1),
		name: "front".into(),
		data: Material::Surface(SurfaceMaterial {
			base_color: [0.85, 0.25, 0.2],
			roughness: 0.25,
			metalness: 0.1,
			emission_color: [1.0, 0.4, 0.1],
			emission_scale: 2.5,
			..Default::default()
		}),
	});
	scene.materials.push(SceneMaterial {
		id: MaterialId(2),
		name: "back".into(),
		data: Material::Surface(SurfaceMaterial {
			base_color: [0.2, 0.45, 0.85],
			roughness: 0.4,
			..Default::default()
		}),
	});
	for i in 0u64..10 {
		let z = -(i as f32) * 0.45;
		let x = ((i % 3) as f32 - 1.0) * 0.35;
		let y = ((i / 3) as f32 - 1.0) * 0.25;
		let mut tr = Transform::new();
		tr.set_position(Vec3 { x, y, z });
		scene.nodes.push(SceneNode {
			id: SceneNodeId(i + 1),
			name: format!("sphere_{i}"),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(1),
			material: Some(if i < 2 { MaterialId(1) } else { MaterialId(2) }),
			local_transform: tr,
			visible: true,
		});
	}
	let camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 3.2,
		},
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: -1.5,
		},
		45.0,
		1.0,
		0.1,
		50.0,
	);
	let post = ScenePostConfig {
		enabled: true,
		tone_mapping: true,
		bloom: 0.35,
		bloom_threshold: 0.8,
		ambient_occlusion: true,
		ambient_occlusion_softness: 1.0,
		indirect_lighting: true,
		ssr: true,
		ssr_strength: 0.5,
		..Default::default()
	};
	let cfg = RendererConfig {
		width: 256,
		height: 256,
		target_slot_count: 1,
		max_vertex_count: 131_072,
		max_index_count: 524_288,
		max_materials_per_scene: 8,
		clear_color: Color::new(0.05, 0.06, 0.08, 1.0),
		..Default::default()
	};
	let renderer = Renderer::new(&runtime, cfg).expect("create renderer");

	// Render 3 frames (exercises Z-prepass + Bloom Mode 3 LDS SPD + SSR MRT +
	// vectorized linear_to_srgb3 + two-phase Hi-Z + surface bits 14-15 JIT).
	let mut last_pixels = Vec::new();
	for frame_idx in 0..3 {
		if frame_idx > 0 {
			renderer.collect().expect("collect slot");
		}
		renderer
			.begin_frame_scene_with_post(&scene, &camera, Some(&post))
			.expect("begin frame");
		last_pixels = renderer
			.submit_frame()
			.expect("submit frame")
			.consume_readback()
			.expect("readback frame");
	}
	// Verify non-trivial bright pixels rendered cleanly (Z-prepass depth == shading depth!).
	let bright_pixels = last_pixels
		.as_chunks::<4>()
		.0
		.iter()
		.filter(|px| px[0] > 80 || px[1] > 80 || px[2] > 80)
		.count();
	eprintln!(
		"Wave 3A dense Z-prepass + Bloom Mode 3 SPD (256x256, 10 spheres): bright_pixels={bright_pixels}"
	);
	assert!(
		bright_pixels > 2_000,
		"expected dense Z-prepass + Bloom Mode 3 scene to render visible lit spheres (got {bright_pixels} bright pixels)"
	);
	renderer.close().expect("close renderer");
}

#[cfg(feature = "render")]
#[test]
#[ignore = "requires Vulkan graphics device (validated on Intel Iris Xe)"]
fn phase4_wave3b_clustered_froxel_light_grid_64_lights() {
	use crate::render::{
		Camera, Material, MaterialId, Renderer, RendererConfig, Scene, SceneLight, SceneMaterial,
		SceneMesh, SceneMeshId, SceneNode, SceneNodeId, ScenePostConfig, SurfaceMaterial, create_plane,
	};
	use crate::vlm::Vec3;
	use crate::{Color, Transform};

	let runtime = RuntimeBuilder::new()
		.devices(test_device_selection())
		.requirements(RuntimeRequirements::default().graphics())
		.build()
		.expect("build graphics runtime");

	// Build a flat matte floor with 64 local lights (48 point + 16 spot), well
	// above the legacy 16+8=24 UBO cap. Place the first 24 lights far off-grid
	// (radius 0.5) and lights #24..#63 across the visible floor so ONLY the
	// Clustered 3D Froxel Light Grid can illuminate the floor brightly!
	let mut scene = Scene::default();
	let plane = create_plane(10.0, 10.0, 4, 4).expect("plane mesh");
	scene.meshes.push(SceneMesh {
		id: SceneMeshId(1),
		name: "floor".into(),
		data: plane,
	});
	scene.materials.push(SceneMaterial {
		id: MaterialId(1),
		name: "matte".into(),
		data: Material::Surface(SurfaceMaterial {
			base_color: [0.9, 0.9, 0.9],
			roughness: 0.85,
			metalness: 0.0,
			..Default::default()
		}),
	});
	scene.nodes.push(SceneNode {
		id: SceneNodeId(1),
		name: "floor".into(),
		parent: SceneNodeId(0),
		mesh: SceneMeshId(1),
		material: Some(MaterialId(1)),
		local_transform: Transform::new(),
		visible: true,
	});
	// First 24 point lights parked far away so legacy 16-point UBO cap cannot light the floor.
	for i in 0..24 {
		let mut tr = Transform::new();
		tr.set_position(Vec3 {
			x: 100.0 + i as f32 * 2.0,
			y: 2.0,
			z: 100.0,
		});
		let node_id = SceneNodeId(10 + i as u64);
		scene.nodes.push(SceneNode {
			id: node_id,
			name: format!("far_pt_{i}"),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(0),
			material: None,
			local_transform: tr,
			visible: true,
		});
		scene.lights.push(SceneLight::Point {
			node: node_id,
			name: format!("far_pt_{i}"),
			color: [1.0, 1.0, 1.0],
			intensity: 5.0,
			radius: 0.5,
		});
	}
	// Lights #24..#47: 24 bright red/green point lights directly above the visible floor.
	for i in 0..24 {
		let gx = (i % 6) as f32 - 2.5;
		let gz = (i / 6) as f32 - 1.5;
		let mut tr = Transform::new();
		tr.set_position(Vec3 {
			x: gx * 1.4,
			y: 0.85,
			z: gz * 1.4,
		});
		let node_id = SceneNodeId(100 + i as u64);
		scene.nodes.push(SceneNode {
			id: node_id,
			name: format!("near_pt_{i}"),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(0),
			material: None,
			local_transform: tr,
			visible: true,
		});
		scene.lights.push(SceneLight::Point {
			node: node_id,
			name: format!("near_pt_{i}"),
			color: if i % 2 == 0 {
				[1.0, 0.25, 0.15]
			} else {
				[0.15, 0.95, 0.35]
			},
			intensity: 14.0,
			radius: 2.6,
		});
	}
	// Lights #48..#63: 16 downward-facing blue spot lights over the floor.
	for i in 0..16 {
		let gx = (i % 4) as f32 - 1.5;
		let gz = (i / 4) as f32 - 1.5;
		let mut tr = Transform::new();
		tr.set_position(Vec3 {
			x: gx * 1.8,
			y: 1.6,
			z: gz * 1.8,
		});
		tr.look_at(
			Vec3 {
				x: gx * 1.8,
				y: 0.0,
				z: gz * 1.8,
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: -1.0,
			},
		);
		let node_id = SceneNodeId(200 + i as u64);
		scene.nodes.push(SceneNode {
			id: node_id,
			name: format!("near_spot_{i}"),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(0),
			material: None,
			local_transform: tr,
			visible: true,
		});
		scene.lights.push(SceneLight::Spot {
			node: node_id,
			name: format!("near_spot_{i}"),
			color: [0.2, 0.45, 1.0],
			intensity: 18.0,
			radius: 3.5,
			cone_inner_rad: 20.0_f32.to_radians(),
			cone_outer_rad: 38.0_f32.to_radians(),
		});
	}

	let camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 6.5,
			z: 5.0,
		},
		Vec3::default(),
		50.0,
		1.0,
		0.1,
		50.0,
	);
	let post = ScenePostConfig {
		enabled: true,
		tone_mapping: true,
		..Default::default()
	};
	// Zero ambient & zero default directional light by pointing light_direction down
	// so the floor is lit ONLY by the clustered local lights!
	let cfg = RendererConfig {
		width: 256,
		height: 256,
		target_slot_count: 1,
		max_vertex_count: 8_192,
		max_index_count: 16_384,
		max_materials_per_scene: 4,
		light_direction: [0.0, -1.0, 0.0],
		ambient: 0.0,
		clear_color: Color::new(0.0, 0.0, 0.0, 1.0),
	};
	let renderer = Renderer::new(&runtime, cfg).expect("create renderer");
	renderer
		.begin_frame_scene_with_post(&scene, &camera, Some(&post))
		.expect("begin clustered light frame");
	let pixels = renderer
		.submit_frame()
		.expect("submit clustered light frame")
		.consume_readback()
		.expect("readback clustered light frame");

	let lit_red = pixels
		.as_chunks::<4>()
		.0
		.iter()
		.filter(|px| px[0] > 90 && px[0] > px[1].saturating_add(20))
		.count();
	let lit_green = pixels
		.as_chunks::<4>()
		.0
		.iter()
		.filter(|px| px[1] > 90 && px[1] > px[0].saturating_add(20))
		.count();
	let lit_blue = pixels
		.as_chunks::<4>()
		.0
		.iter()
		.filter(|px| px[2] > 90)
		.count();
	eprintln!(
		"Wave 3B Clustered 3D Froxel Light Grid (64 local lights = 48 pt + 16 spot): lit_red={lit_red}, lit_green={lit_green}, lit_blue={lit_blue}"
	);
	assert!(
		lit_red > 500 && lit_green > 500 && lit_blue > 500,
		"expected clustered light grid to illuminate floor with lights beyond legacy 24-light UBO cap (red={lit_red}, green={lit_green}, blue={lit_blue})"
	);
	renderer.close().expect("close renderer");
}

#[cfg(feature = "render")]
#[test]
#[ignore = "requires Vulkan graphics device (validated on Intel Iris Xe)"]
fn phase4_wave4a_temporal_denoise_ss_and_ssr() {
	use crate::render::{
		Camera, Material, MaterialId, Renderer, RendererConfig, Scene, SceneMaterial, SceneMesh,
		SceneMeshId, SceneNode, SceneNodeId, ScenePostConfig, SurfaceMaterial, create_cube,
		create_plane,
	};
	use crate::vlm::Vec3;
	use crate::{Color, Transform};

	let runtime = RuntimeBuilder::new()
		.devices(test_device_selection())
		.requirements(RuntimeRequirements::default().graphics())
		.build()
		.expect("build graphics runtime");

	let mut scene = Scene::default();
	let floor = create_plane(6.0, 6.0, 2, 2).expect("floor");
	let cube = create_cube(1.1).expect("cube");
	scene.meshes.push(SceneMesh {
		id: SceneMeshId(1),
		name: "floor".into(),
		data: floor,
	});
	scene.meshes.push(SceneMesh {
		id: SceneMeshId(2),
		name: "cube".into(),
		data: cube,
	});
	scene.materials.push(SceneMaterial {
		id: MaterialId(1),
		name: "glossy_floor".into(),
		data: Material::Surface(SurfaceMaterial {
			base_color: [0.65, 0.68, 0.72],
			roughness: 0.12,
			metalness: 0.35,
			..Default::default()
		}),
	});
	scene.materials.push(SceneMaterial {
		id: MaterialId(2),
		name: "red_cube".into(),
		data: Material::Surface(SurfaceMaterial {
			base_color: [0.9, 0.2, 0.15],
			roughness: 0.35,
			emission_color: [1.0, 0.3, 0.1],
			emission_scale: 1.5,
			..Default::default()
		}),
	});
	scene.nodes.push(SceneNode {
		id: SceneNodeId(1),
		name: "floor".into(),
		parent: SceneNodeId(0),
		mesh: SceneMeshId(1),
		material: Some(MaterialId(1)),
		local_transform: Transform::new(),
		visible: true,
	});
	let mut cube_tr = Transform::new();
	cube_tr.set_position(Vec3 {
		x: 0.0,
		y: 0.55,
		z: 0.0,
	});
	scene.nodes.push(SceneNode {
		id: SceneNodeId(2),
		name: "cube".into(),
		parent: SceneNodeId(0),
		mesh: SceneMeshId(2),
		material: Some(MaterialId(2)),
		local_transform: cube_tr,
		visible: true,
	});
	let mut camera = Camera::new_perspective(
		Vec3 {
			x: 2.2,
			y: 1.6,
			z: 2.8,
		},
		Vec3 {
			x: 0.0,
			y: 0.4,
			z: 0.0,
		},
		48.0,
		1.0,
		0.1,
		30.0,
	);
	let post = ScenePostConfig {
		enabled: true,
		tone_mapping: true,
		ambient_occlusion: true,
		ambient_occlusion_softness: 1.0,
		indirect_lighting: true,
		ssr: true,
		ssr_strength: 0.85,
		..Default::default()
	};
	let cfg = RendererConfig {
		width: 256,
		height: 256,
		target_slot_count: 2,
		max_vertex_count: 8_192,
		max_index_count: 16_384,
		max_materials_per_scene: 4,
		clear_color: Color::new(0.06, 0.08, 0.11, 1.0),
		..Default::default()
	};
	let renderer = Renderer::new(&runtime, cfg).expect("create renderer");

	// Render 4 static frames (ping-pong banks 0->1->0->1, temporal IGN half-tap +
	// variance-clamped accumulation) then 2 camera-orbit frames (reprojection +
	// depth disocclusion rejection).
	let mut frame0 = Vec::new();
	let mut frame3 = Vec::new();
	let mut frame5 = Vec::new();
	for idx in 0..6 {
		if idx >= 1 {
			renderer.collect().expect("collect slot");
		}
		if idx >= 4 {
			camera.orbit_yaw_pitch(12.0, 0.0);
		}
		renderer
			.begin_frame_scene_with_post(&scene, &camera, Some(&post))
			.expect("begin temporal frame");
		let px = renderer
			.submit_frame()
			.expect("submit temporal frame")
			.consume_readback()
			.expect("readback temporal frame");
		if idx == 0 {
			frame0 = px;
		} else if idx == 3 {
			frame3 = px;
		} else if idx == 5 {
			frame5 = px;
		}
	}
	let static_mean_diff = frame0
		.iter()
		.zip(frame3.iter())
		.map(|(&a, &b)| f64::from(a.abs_diff(b)))
		.sum::<f64>()
		/ frame0.len() as f64;
	let orbit_bright = frame5
		.as_chunks::<4>()
		.0
		.iter()
		.filter(|px| px[0] > 70 || px[1] > 70 || px[2] > 70)
		.count();
	eprintln!(
		"Wave 4A Temporal Denoiser (256x256, 2-slot ping-pong, AO+GI+SSR): static_mean_diff(f0 vs f3)={static_mean_diff:.3}, orbit_bright={orbit_bright}"
	);
	assert!(
		static_mean_diff < 3.0,
		"expected converged temporal AO/GI/SSR to match frame-0 full-tap baseline closely (diff={static_mean_diff:.3})"
	);
	assert!(
		orbit_bright > 1_000,
		"expected camera-orbit reprojection to stay clean and well-lit (orbit_bright={orbit_bright})"
	);
	renderer.close().expect("close renderer");
}

#[cfg(feature = "render")]
#[test]
#[ignore = "requires Vulkan graphics device (validated on Intel Iris Xe)"]
fn phase4_wave4b_halton_taa_convergence_and_orbit() {
	use crate::render::{
		Camera, Material, MaterialId, Renderer, RendererConfig, Scene, SceneMaterial, SceneMesh,
		SceneMeshId, SceneNode, SceneNodeId, ScenePostConfig, SurfaceMaterial, create_cube,
	};
	use crate::vlm::Vec3;
	use crate::{Color, Transform};

	let runtime = RuntimeBuilder::new()
		.devices(test_device_selection())
		.requirements(RuntimeRequirements::default().graphics())
		.build()
		.expect("build graphics runtime");
	let cube = create_cube(1.2).expect("cube");

	let mut scene = Scene::default();
	scene.meshes.push(SceneMesh {
		id: SceneMeshId(1),
		name: "cube".into(),
		data: cube,
	});
	scene.materials.push(SceneMaterial {
		id: MaterialId(1),
		name: "bright_cube".into(),
		data: Material::Surface(SurfaceMaterial {
			base_color: [0.95, 0.95, 0.95],
			roughness: 0.25,
			emission_color: [0.9, 0.9, 0.9],
			emission_scale: 1.0,
			..Default::default()
		}),
	});
	let mut cube_tr = Transform::new();
	cube_tr.set_rotation(crate::vlm::Quat {
		x: 0.18,
		y: 0.27,
		z: 0.14,
		w: 0.935,
	});
	scene.nodes.push(SceneNode {
		id: SceneNodeId(1),
		name: "cube".into(),
		parent: SceneNodeId(0),
		mesh: SceneMeshId(1),
		material: Some(MaterialId(1)),
		local_transform: cube_tr,
		visible: true,
	});
	let mut camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 0.2,
			z: 3.1,
		},
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 0.0,
		},
		45.0,
		1.0,
		0.1,
		20.0,
	);
	let post_no_taa = ScenePostConfig {
		enabled: true,
		tone_mapping: true,
		msaa_samples: 1,
		taa: false,
		..Default::default()
	};
	let post_taa = ScenePostConfig {
		taa: true,
		..post_no_taa
	};
	let cfg = RendererConfig {
		width: 256,
		height: 256,
		target_slot_count: 2,
		max_vertex_count: 4_096,
		max_index_count: 8_192,
		max_materials_per_scene: 4,
		clear_color: Color::new(0.0, 0.0, 0.0, 1.0),
		..Default::default()
	};
	let renderer = Renderer::new(&runtime, cfg).expect("create renderer");

	// Baseline aliased 1x frame (no TAA).
	renderer
		.begin_frame_scene_with_post(&scene, &camera, Some(&post_no_taa))
		.expect("begin baseline");
	let baseline = renderer
		.submit_frame()
		.expect("submit baseline")
		.consume_readback()
		.expect("readback baseline");

	// 8 static Halton-jittered TAA convergence frames + 2 orbit frames + toggle off/on.
	let mut converged = Vec::new();
	let mut orbited = Vec::new();
	for idx in 0..10 {
		renderer.collect().expect("collect slot");
		if idx >= 8 {
			camera.orbit_yaw_pitch(10.0, 0.0);
		}
		renderer
			.begin_frame_scene_with_post(&scene, &camera, Some(&post_taa))
			.expect("begin taa frame");
		let px = renderer
			.submit_frame()
			.expect("submit taa frame")
			.consume_readback()
			.expect("readback taa frame");
		if idx == 7 {
			converged = px;
		} else if idx == 9 {
			orbited = px;
		}
	}
	// Count soft intermediate edge pixels (between dark background and bright cube):
	// 8-sample Halton TAA must produce significantly more smooth edge transitions
	// than 1x aliased raster while preserving overall brightness closely.
	let count_mid_edges = |img: &[u8]| -> usize {
		img
			.as_chunks::<4>()
			.0
			.iter()
			.filter(|px| (15..=200).contains(&px[0]))
			.count()
	};
	let base_edges = count_mid_edges(&baseline);
	let taa_edges = count_mid_edges(&converged);
	let mean_diff = baseline
		.iter()
		.zip(converged.iter())
		.map(|(&a, &b)| f64::from(a.abs_diff(b)))
		.sum::<f64>()
		/ baseline.len() as f64;
	let orbit_bright = orbited
		.as_chunks::<4>()
		.0
		.iter()
		.filter(|px| px[0] > 150)
		.count();
	eprintln!(
		"Wave 4B Halton TAA (256x256, 8-sample): base_edges={base_edges}, taa_edges={taa_edges}, mean_diff={mean_diff:.3}, orbit_bright={orbit_bright}"
	);
	assert!(
		taa_edges > base_edges,
		"expected 8-sample Halton TAA to anti-alias diagonal edges (taa_edges={taa_edges}, base_edges={base_edges})"
	);
	assert!(
		mean_diff < 5.0,
		"expected converged TAA to preserve overall scene luminance (mean_diff={mean_diff:.3})"
	);
	assert!(
		orbit_bright > 5_000,
		"expected orbiting TAA frame to stay bright and artifact-free (orbit_bright={orbit_bright})"
	);
	renderer.close().expect("close renderer");
}

#[cfg(feature = "render")]
#[test]
#[ignore = "requires Vulkan graphics device (validated on Intel Iris Xe)"]
fn phase4_wave4d_per_object_velocity_and_compute_resolve() {
	use crate::render::{
		Camera, Material, MaterialId, Renderer, RendererConfig, Scene, SceneMaterial, SceneMesh,
		SceneMeshId, SceneNode, SceneNodeId, ScenePostConfig, SurfaceMaterial, create_cube,
		create_plane,
	};
	use crate::vlm::Vec3;
	use crate::{Color, Transform};

	let runtime = RuntimeBuilder::new()
		.devices(test_device_selection())
		.requirements(RuntimeRequirements::default().graphics())
		.build()
		.expect("build graphics runtime");

	let mut scene = Scene::default();
	let floor = create_plane(6.0, 6.0, 2, 2).expect("floor");
	let cube = create_cube(0.9).expect("cube");
	scene.meshes.push(SceneMesh {
		id: SceneMeshId(1),
		name: "floor".into(),
		data: floor,
	});
	scene.meshes.push(SceneMesh {
		id: SceneMeshId(2),
		name: "moving_cube".into(),
		data: cube,
	});
	scene.materials.push(SceneMaterial {
		id: MaterialId(1),
		name: "floor_mat".into(),
		data: Material::Surface(SurfaceMaterial {
			base_color: [0.35, 0.38, 0.42],
			roughness: 0.25,
			..Default::default()
		}),
	});
	scene.materials.push(SceneMaterial {
		id: MaterialId(2),
		name: "mover_mat".into(),
		data: Material::Surface(SurfaceMaterial {
			base_color: [0.95, 0.25, 0.15],
			roughness: 0.3,
			emission_color: [1.0, 0.3, 0.1],
			emission_scale: 1.2,
			..Default::default()
		}),
	});
	scene.nodes.push(SceneNode {
		id: SceneNodeId(1),
		name: "floor".into(),
		parent: SceneNodeId(0),
		mesh: SceneMeshId(1),
		material: Some(MaterialId(1)),
		local_transform: Transform::new(),
		visible: true,
	});
	let mut mover_tr = Transform::new();
	mover_tr.set_position(Vec3 {
		x: -0.9,
		y: 0.5,
		z: 0.0,
	});
	scene.nodes.push(SceneNode {
		id: SceneNodeId(2),
		name: "moving_cube".into(),
		parent: SceneNodeId(0),
		mesh: SceneMeshId(2),
		material: Some(MaterialId(2)),
		local_transform: mover_tr,
		visible: true,
	});

	let camera = Camera::new_perspective(
		Vec3 {
			x: 0.0,
			y: 1.5,
			z: 3.4,
		},
		Vec3 {
			x: 0.0,
			y: 0.4,
			z: 0.0,
		},
		45.0,
		1.0,
		0.1,
		25.0,
	);
	let post = ScenePostConfig {
		enabled: true,
		tone_mapping: true,
		ambient_occlusion: true,
		ssr: true,
		taa: true,
		..Default::default()
	};
	let cfg = RendererConfig {
		width: 256,
		height: 256,
		target_slot_count: 2,
		max_vertex_count: 8_192,
		max_index_count: 16_384,
		max_materials_per_scene: 4,
		clear_color: Color::new(0.05, 0.07, 0.1, 1.0),
		..Default::default()
	};
	let renderer = Renderer::new(&runtime, cfg).expect("create renderer");

	// Animate the rigid cube smoothly from x=-0.9 to x=+0.9 across 6 frames
	// while camera stays fixed — triggers the Wave 4D depth-EQUAL velocity pass
	// + GPU instance snapshot + TAA/Temporal-SS motion-vector reprojection.
	let mut last_frame = Vec::new();
	for idx in 0..6 {
		if idx >= 1 {
			renderer.collect().expect("collect slot");
		}
		let x = -0.9 + (idx as f32) * 0.36;
		scene.nodes[1]
			.local_transform
			.set_position(Vec3 { x, y: 0.5, z: 0.0 });
		renderer
			.begin_frame_scene_with_post(&scene, &camera, Some(&post))
			.expect("begin moving frame");
		last_frame = renderer
			.submit_frame()
			.expect("submit moving frame")
			.consume_readback()
			.expect("readback moving frame");
	}
	// Verify the red cube moved cleanly into the right half of the image without
	// leaving ghosting on the left half.
	let mut left_red = 0usize;
	let mut right_red = 0usize;
	for y in 0..256 {
		for x in 0..256 {
			let off = (y * 256 + x) * 4;
			let r = last_frame[off];
			let b = last_frame[off + 2];
			if r > 150 && r.saturating_sub(b) > 80 {
				if x < 128 {
					left_red += 1;
				} else {
					right_red += 1;
				}
			}
		}
	}
	eprintln!(
		"Wave 4D Per-Object Motion Vectors + Compute Resolve + TAA (6 animated frames): left_red={left_red}, right_red={right_red}"
	);
	assert!(
		right_red > 1_000 && left_red < 50,
		"expected moving cube to land cleanly on right half with zero ghosting on left (left_red={left_red}, right_red={right_red})"
	);
	renderer.close().expect("close renderer");
}

#[cfg(feature = "render")]
#[test]
#[ignore = "Surface Laptop 5 Phase 4+5 release benchmark (run with --release -- --ignored --nocapture)"]
fn surface_laptop_5_phase4_5_benchmark() {
	use super::device::logical::image::PostComputeTargets;
	use super::device::logical::pipeline::render::{SCENE_POST_JIT_SOURCE, SURFACE_JIT_SOURCE};
	use super::dna::compiler::{
		SlangCompiler, SlangStage, validate_with_spirv_tools,
		worker::{CompileArtifact, CompileRequest, CompileTask, CompileWorker},
	};
	use super::dna::render_fusion::{FusedSsSpec, emit_fused_ss_blur_slang};
	use super::scheduler::{
		HostTopology, TaskClass, TaskScheduler, dag::HeterogeneousDag,
		dispatch_ring::AsyncDispatchQueue,
	};
	use crate::render::{
		Camera, Material, MaterialId, MeshData, MeshVertex, Renderer, RendererConfig, Scene,
		SceneLight, SceneMaterial, SceneMesh, SceneMeshId, SceneNode, SceneNodeId, ScenePostConfig,
		SurfaceMaterial, create_cube, create_sphere, pick_node,
	};
	use crate::runtime::{CommandPoolKind, MeshBuffer, TimelineWait};
	use crate::vlm::{Ray, Vec2, Vec3, Vec4};
	use crate::{Color, Transform};
	use std::sync::{
		Arc,
		atomic::{AtomicUsize, Ordering},
	};
	use std::time::Instant;

	fn pct(samples_us: &mut [f64], p: f64) -> f64 {
		samples_us.sort_by(|a, b| a.total_cmp(b));
		let idx = ((samples_us.len().saturating_sub(1)) as f64 * p).round() as usize;
		samples_us[idx.min(samples_us.len().saturating_sub(1))]
	}

	let topo = HostTopology::cached();
	eprintln!(
		"BENCH_HOST: {} | jit_workers={}",
		topo.summary(),
		topo.recommended_jit_workers()
	);

	// 1. Shader JIT DCE (surface.frag, scene_post.comp, DNA f16 SS fusion)
	let compiler = SlangCompiler::open_default().expect("open libslang-compiler");
	let bounded = cfg!(oa_profile = "compatibility");
	let surf_uber = compiler
		.compile_stage_source(SURFACE_JIT_SOURCE, "main", SlangStage::Fragment, bounded)
		.expect("uber surface");
	let surf_flags: u32 = 5 | (1 << 4) | (1 << 11) | (1 << 13);
	let surf_spec_src = format!(
		"#define SURFACE_MRT_GBUFFER 1\n#define OA_SPECIALIZED_SURFACE_FLAGS {surf_flags}u\n{SURFACE_JIT_SOURCE}"
	);
	let surf_spec = compiler
		.compile_stage_source(&surf_spec_src, "main", SlangStage::Fragment, bounded)
		.expect("spec surface");
	validate_with_spirv_tools(&surf_spec, bounded).expect("spirv-val surface");

	let post_comp_uber_src = format!("#define OA_SCENE_POST_COMPUTE 1\n{SCENE_POST_JIT_SOURCE}");
	let post_comp_uber = compiler
		.compile_stage_source(&post_comp_uber_src, "main", SlangStage::Compute, bounded)
		.expect("uber post comp");
	let post_comp_spec_src = format!(
		"#define OA_SCENE_POST_COMPUTE 1\n#define OA_SPECIALIZED_POST_FLAGS 1u\n{SCENE_POST_JIT_SOURCE}"
	);
	let post_comp_spec = compiler
		.compile_stage_source(&post_comp_spec_src, "main", SlangStage::Compute, bounded)
		.expect("spec post comp");
	validate_with_spirv_tools(&post_comp_spec, bounded).expect("spirv-val post comp");

	let ss_fp32 = FusedSsSpec::from_params_with_f16(0b0011, 1.0, 48 * 1024, false).expect("fp32");
	let ss_fp16 = FusedSsSpec::from_params_with_f16(0b0011, 1.0, 48 * 1024, true).expect("fp16");
	let ss_fp32_words = compiler
		.compile_stage_source(
			&emit_fused_ss_blur_slang(&ss_fp32),
			"main",
			SlangStage::Compute,
			bounded,
		)
		.expect("fp32 ss");
	let ss_fp16_words = compiler
		.compile_stage_source(
			&emit_fused_ss_blur_slang(&ss_fp16),
			"main",
			SlangStage::Compute,
			bounded,
		)
		.expect("fp16 ss");
	validate_with_spirv_tools(&ss_fp16_words, bounded).expect("spirv-val fp16 ss");

	let count_discard_ops = |words: &[u32]| -> usize {
		let mut i = 5usize; // SPIR-V header is 5 words
		let mut count = 0usize;
		while i < words.len() {
			let wc = (words[i] >> 16) as usize;
			let op = words[i] & 0xFFFF;
			if wc == 0 {
				break;
			}
			// OpKill = 252, OpTerminateInvocation = 4416, OpDemoteToHelperInvocation = 238
			if op == 252 || op == 4416 || op == 238 {
				count += 1;
			}
			i += wc;
		}
		count
	};
	let surf_uber_kills = count_discard_ops(&surf_uber);
	let surf_spec_kills = count_discard_ops(&surf_spec);

	eprintln!(
		"BENCH_JIT_DCE: surface_frag={}->{} ({:.1}%, discard_ops {}->{}) | scene_post_comp={}->{} ({:.1}%) | dna_ss_lds={}B->{}B ({:.1}%, words {}->{})",
		surf_uber.len(),
		surf_spec.len(),
		(1.0 - surf_spec.len() as f64 / surf_uber.len() as f64) * 100.0,
		surf_uber_kills,
		surf_spec_kills,
		post_comp_uber.len(),
		post_comp_spec.len(),
		(1.0 - post_comp_spec.len() as f64 / post_comp_uber.len() as f64) * 100.0,
		ss_fp32.shared_memory_bytes(),
		ss_fp16.shared_memory_bytes(),
		(1.0 - ss_fp16.shared_memory_bytes() as f64 / ss_fp32.shared_memory_bytes() as f64) * 100.0,
		ss_fp32_words.len(),
		ss_fp16_words.len(),
	);

	// 2. Phase 5 Multi-Worker E-Core Slang DNA JIT speedup (1 worker vs N E-core workers)
	let jit_jobs: Vec<(Vec<u8>, String, SlangStage)> = (0..8u32)
		.map(|i| {
			let flags = 1u32 | ((i & 1) << 1) | (((i >> 1) & 1) << 5) | (((i >> 2) & 1) << 9);
			(
				format!("bench.post.{i}").into_bytes(),
				format!("#define OA_SCENE_POST_COMPUTE 1\n#define OA_SPECIALIZED_POST_FLAGS {flags}u\n{SCENE_POST_JIT_SOURCE}"),
				SlangStage::Compute,
			)
		})
		.collect();
	let run_jit_pool = |workers: usize| -> f64 {
		let c = SlangCompiler::open_default().expect("open compiler");
		let bg = topo.default_background_cpus();
		let pool = CompileWorker::spawn_with_workers(c, workers, &bg).expect("spawn pool");
		let t0 = Instant::now();
		for (k, s, st) in &jit_jobs {
			pool
				.requests
				.send(CompileRequest {
					task: CompileTask::ShaderStage {
						key: k.clone(),
						source: s.clone(),
						entry: "main",
						stage: *st,
					},
					bounded,
				})
				.expect("send");
		}
		drop(pool.requests);
		let mut ok = 0usize;
		while let Ok(res) = pool.results.recv() {
			if let Ok(CompileArtifact::StageWords { words, .. }) = res.result {
				assert!(!words.is_empty());
				ok += 1;
			}
		}
		assert_eq!(ok, jit_jobs.len());
		t0.elapsed().as_secs_f64() * 1000.0
	};
	drop(compiler);
	let jit_1w_ms = run_jit_pool(1);
	let jit_nw = topo.recommended_jit_workers();
	let jit_nw_ms = run_jit_pool(jit_nw);
	eprintln!(
		"BENCH_ECORE_JIT: 8 shaders 1w={jit_1w_ms:.1}ms -> {jit_nw}w={jit_nw_ms:.1}ms ({:.2}x speedup)",
		jit_1w_ms / jit_nw_ms.max(0.001)
	);

	// 3. Phase 5 SPSC AsyncDispatchQueue throughput & coalescing
	const SPSC_OPS: usize = 100_000;
	let batches = Arc::new(AtomicUsize::new(0));
	let ops_done = Arc::new(AtomicUsize::new(0));
	let b_c = Arc::clone(&batches);
	let o_c = Arc::clone(&ops_done);
	let q = AsyncDispatchQueue::<u32>::spawn("oa-bench-spsc", 1024, 128, None, move |batch| {
		b_c.fetch_add(1, Ordering::Relaxed);
		o_c.fetch_add(batch.len(), Ordering::Relaxed);
		Ok(())
	})
	.expect("spawn spsc");
	let t_spsc = Instant::now();
	for i in 0..SPSC_OPS as u32 {
		q.enqueue(i);
	}
	q.flush().expect("flush spsc");
	let spsc_sec = t_spsc.elapsed().as_secs_f64();
	assert_eq!(ops_done.load(Ordering::Relaxed), SPSC_OPS);
	let b_cnt = batches.load(Ordering::Relaxed);
	eprintln!(
		"BENCH_SPSC: {SPSC_OPS} ops in {:.2}ms ({:.1} ns/op, {:.2} Mops/s) | coalesced into {b_cnt} batches (avg {:.1} ops/batch)",
		spsc_sec * 1000.0,
		(spsc_sec * 1e9) / SPSC_OPS as f64,
		(SPSC_OPS as f64 / spsc_sec) / 1e6,
		SPSC_OPS as f64 / b_cnt.max(1) as f64
	);
	drop(q);

	// 4. Phase 5 Dense Parallel SAH BVH first-build + ray pick (51,200 tris)
	{
		let grid = 160usize; // 160*160*2 = 51,200 triangles
		let mut vertices = Vec::with_capacity((grid + 1) * (grid + 1));
		let mut indices = Vec::with_capacity(grid * grid * 6);
		for iy in 0..=grid {
			let y = -2.0 + 4.0 * (iy as f32 / grid as f32);
			for ix in 0..=grid {
				let x = -2.0 + 4.0 * (ix as f32 / grid as f32);
				vertices.push(MeshVertex {
					position: Vec3 { x, y, z: 0.0 },
					normal: Vec3 {
						x: 0.0,
						y: 0.0,
						z: 1.0,
					},
					uv: Vec2 { x: 0.0, y: 0.0 },
					color: Vec4 {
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
		crate::render::compute_bounds(&mut mesh);
		let mut bvh_scene = Scene::default();
		bvh_scene.meshes.push(SceneMesh {
			id: SceneMeshId(1),
			name: "bvh_51k".into(),
			data: mesh,
		});
		bvh_scene.nodes.push(SceneNode {
			id: SceneNodeId(1),
			name: "plane".into(),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(1),
			material: None,
			local_transform: Transform::new(),
			visible: true,
		});
		let t_bvh = Instant::now();
		let hit = pick_node(
			&bvh_scene,
			Ray {
				origin: Vec3 {
					x: 0.13,
					y: -0.27,
					z: 4.0,
				},
				direction: Vec3 {
					x: 0.0,
					y: 0.0,
					z: -1.0,
				},
			},
			1e-6,
		)
		.expect("51k bvh hit");
		let bvh_build_ms = t_bvh.elapsed().as_secs_f64() * 1000.0;
		let t_pick = Instant::now();
		for k in 0..1000u32 {
			let off = -0.5 + (k as f32) * 0.001;
			let h = pick_node(
				&bvh_scene,
				Ray {
					origin: Vec3 {
						x: off,
						y: off * 0.5,
						z: 4.0,
					},
					direction: Vec3 {
						x: 0.0,
						y: 0.0,
						z: -1.0,
					},
				},
				1e-6,
			)
			.expect("cached pick");
			assert_eq!(h.node, hit.node);
		}
		let pick_us = t_pick.elapsed().as_secs_f64() * 1e6 / 1000.0;
		eprintln!(
			"BENCH_BVH: 51,200 tris parallel build+first-pick={bvh_build_ms:.2}ms | cached ray pick={pick_us:.2}us/ray"
		);
	}

	// 5. GPU Benchmarks on Intel Iris Xe
	let runtime = RuntimeBuilder::new()
		.devices(test_device_selection())
		.requirements(RuntimeRequirements::default().graphics())
		.build()
		.expect("build graphics runtime");
	let handle = runtime.handle();
	let device = handle.device();

	// 5a. Live PostComputeTargets VMA transient aliasing (1080p & 4K)
	for (label, w, h) in [("1080p", 1920u32, 1080u32), ("4K", 3840, 2160)] {
		let pt = PostComputeTargets::new(&device, w, h).expect("PostComputeTargets");
		let u_mib = pt.fx_pool.unaliased_bytes() as f64 / (1024.0 * 1024.0);
		let a_mib = pt.fx_pool.aliased_bytes() as f64 / (1024.0 * 1024.0);
		let s_mib = pt.fx_pool.saved_bytes() as f64 / (1024.0 * 1024.0);
		eprintln!(
			"BENCH_POST_ALIAS_{label}: unaliased={u_mib:.2}MiB -> aliased={a_mib:.2}MiB (saved={s_mib:.2}MiB, {:.1}%, {} pools)",
			(s_mib / u_mib.max(1e-6)) * 100.0,
			pt.fx_pool.pool_count()
		);
	}

	// 5b. Phase 5 Parallel Vulkan Command Recording (1-thread vs N-thread WorkerCommandPoolBank)
	{
		const BUFS: usize = 4;
		const CMDS_PER_BUF: usize = 512;
		const BYTES: usize = 4096;
		let usage = vk::BufferUsageFlags::from_raw(
			vk::BufferUsageFlagBits::TRANSFER_DST_BIT.as_raw()
				| vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT.as_raw(),
		);
		let buffers: Vec<MeshBuffer> = (0..BUFS)
			.map(|_| MeshBuffer::new(&device, BYTES, usage).expect("alloc buf"))
			.collect();

		let mut serial_us = Vec::with_capacity(24);
		let mut parallel_us = Vec::with_capacity(24);
		for iter in 0..28 {
			let t0 = Instant::now();
			let mut cmds_s = Vec::with_capacity(BUFS);
			for buf in &buffers {
				let mut one = device
					.record_parallel_custom(CommandPoolKind::Compute, 1, |_, cmd| {
						for k in 0..CMDS_PER_BUF {
							unsafe {
								device
									.raw()
									.cmd_fill_buffer(cmd, buf.raw(), 0, BYTES as u64, k as u32)
							}
							.map_err(crate::Error::from)?;
						}
						Ok(())
					})
					.expect("serial record");
				cmds_s.push(one.pop().unwrap());
			}
			let dt_s = t0.elapsed().as_secs_f64() * 1e6;
			for c in cmds_s {
				device.free(c);
			}

			let t1 = Instant::now();
			let cmds_p = device
				.record_parallel_custom(CommandPoolKind::Compute, BUFS, |idx, cmd| {
					for k in 0..CMDS_PER_BUF {
						unsafe {
							device
								.raw()
								.cmd_fill_buffer(cmd, buffers[idx].raw(), 0, BYTES as u64, k as u32)
						}
						.map_err(crate::Error::from)?;
					}
					Ok(())
				})
				.expect("parallel record");
			let dt_p = t1.elapsed().as_secs_f64() * 1e6;
			for c in cmds_p {
				device.free(c);
			}

			if iter >= 4 {
				serial_us.push(dt_s);
				parallel_us.push(dt_p);
			}
		}
		let s_p50 = pct(&mut serial_us, 0.50);
		let p_p50 = pct(&mut parallel_us, 0.50);
		eprintln!(
			"BENCH_PAR_VK_RECORD: 4x{CMDS_PER_BUF} cmds serial_p50={s_p50:.1}us -> parallel_p50={p_p50:.1}us ({:.2}x speedup)",
			s_p50 / p_p50.max(0.1)
		);
	}

	// 5c. Phase 5 Unified CPU <-> GPU TimelineSemaphore DAG round-trip latency
	// (uses an isolated Runtime so raw host-signaled timeline epochs stay
	// disjoint from the Renderer runtime's monotonic submission counter).
	{
		let dag_rt = RuntimeBuilder::new()
			.devices(test_device_selection())
			.build()
			.expect("build dag runtime");
		let dag_dev = dag_rt.handle().device();
		const BYTES: usize = 2048;
		let src_usage =
			vk::BufferUsageFlags::from_raw(vk::BufferUsageFlagBits::TRANSFER_SRC_BIT.as_raw());
		let dst_usage =
			vk::BufferUsageFlags::from_raw(vk::BufferUsageFlagBits::TRANSFER_DST_BIT.as_raw());
		let src = Arc::new(MeshBuffer::new(&dag_dev, BYTES, src_usage).expect("src"));
		let dst = Arc::new(MeshBuffer::new(&dag_dev, BYTES, dst_usage).expect("dst"));
		let mut cmds = dag_dev
			.record_parallel_custom(CommandPoolKind::Compute, 1, |_, cmd| {
				let region = vk::BufferCopy::new().set_size(BYTES as u64);
				unsafe {
					dag_dev
						.raw()
						.cmd_copy_buffer(cmd, src.raw(), dst.raw(), &[region])
				}
				.map_err(crate::Error::from)
			})
			.expect("record copy");
		let copy_cmd = Arc::new(cmds.pop().unwrap());
		let mut dag_us = Vec::with_capacity(16);
		for iter in 0..20 {
			let base = dag_dev.host_timeline_value().expect("timeline");
			let host_ep = base + 1;
			let gpu_ep = base + 2;
			let t0 = Instant::now();
			let mut dag = HeterogeneousDag::new(Arc::clone(&dag_dev), TaskScheduler::shared().clone());
			let src_c = Arc::clone(&src);
			let _cpu_prep = dag.add_cpu(TaskClass::Background, None, Some(host_ep), move || {
				let payload = vec![0xABu8; BYTES];
				src_c.write_and_flush(&payload)
			});
			let gpu_node = dag.add_gpu_submit(
				vec![Arc::clone(&copy_cmd)],
				gpu_ep,
				vec![TimelineWait {
					epoch: host_ep,
					stage_mask: vk::PipelineStageFlags2::from_raw(
						vk::PipelineStageFlagBits2::TRANSFER_BIT.as_raw(),
					),
				}],
			);
			let dst_c = Arc::clone(&dst);
			let cpu_ver = dag.add_cpu(TaskClass::Foreground, Some(gpu_ep), None, move || {
				let mut out = vec![0u8; BYTES];
				dst_c.read_prefix(&mut out)?;
				assert_eq!(out[0], 0xAB);
				Ok(())
			});
			dag.depends_on(cpu_ver, gpu_node);
			dag.execute().expect("dag execute");
			let dt = t0.elapsed().as_secs_f64() * 1e6;
			if iter >= 4 {
				dag_us.push(dt);
			}
		}
		let d_p50 = pct(&mut dag_us, 0.50);
		let d_p95 = pct(&mut dag_us, 0.95);
		eprintln!(
			"BENCH_TIMELINE_DAG: CPU->GPU->CPU TimelineSemaphore round-trip p50={d_p50:.1}us | p95={d_p95:.1}us (n=16)"
		);
		if let Ok(c) = Arc::try_unwrap(copy_cmd) {
			dag_dev.free(c);
		}
	}

	// Build a multi-mesh PBR scene (12 dense spheres + glossy metallic floor = 13 draws, ~25k tris)
	let build_scene = |with_64_lights: bool| -> Scene {
		let mut scene = Scene::default();
		let mut floor = create_cube(1.0).expect("cube");
		crate::render::compute_bounds(&mut floor);
		let mut sphere = create_sphere(0.45, 32, 32).expect("sphere"); // 2048 tris each
		crate::render::compute_bounds(&mut sphere);
		scene.meshes.push(SceneMesh {
			id: SceneMeshId(1),
			name: "floor".into(),
			data: floor,
		});
		scene.meshes.push(SceneMesh {
			id: SceneMeshId(2),
			name: "sphere".into(),
			data: sphere,
		});
		scene.materials.push(SceneMaterial {
			id: MaterialId(1),
			name: "glossy_floor".into(),
			data: Material::Surface(SurfaceMaterial {
				base_color: [0.28, 0.30, 0.34],
				metalness: 0.75,
				roughness: 0.14,
				..Default::default()
			}),
		});
		scene.materials.push(SceneMaterial {
			id: MaterialId(2),
			name: "pbr_sphere".into(),
			data: Material::Surface(SurfaceMaterial {
				base_color: [0.82, 0.42, 0.24],
				metalness: 0.35,
				roughness: 0.28,
				..Default::default()
			}),
		});
		let mut floor_tr = Transform::new();
		floor_tr.set_position(Vec3 {
			x: 0.0,
			y: -0.5,
			z: 0.0,
		});
		floor_tr.set_scale(Vec3 {
			x: 12.0,
			y: 0.2,
			z: 12.0,
		});
		scene.nodes.push(SceneNode {
			id: SceneNodeId(1),
			name: "floor".into(),
			parent: SceneNodeId(0),
			mesh: SceneMeshId(1),
			material: Some(MaterialId(1)),
			local_transform: floor_tr,
			visible: true,
		});
		for idx in 0..12u32 {
			let gx = (idx % 4) as f32 - 1.5;
			let gz = (idx / 4) as f32 - 1.0;
			let mut tr = Transform::new();
			tr.set_position(Vec3 {
				x: gx * 1.25,
				y: 0.05,
				z: gz * 1.25,
			});
			scene.nodes.push(SceneNode {
				id: SceneNodeId(2 + idx as u64),
				name: format!("sphere_{idx}"),
				parent: SceneNodeId(0),
				mesh: SceneMeshId(2),
				material: Some(MaterialId(2)),
				local_transform: tr,
				visible: true,
			});
		}
		if with_64_lights {
			let mut next_node = 100u64;
			for i in 0..48u32 {
				let a = (i as f32) * std::f32::consts::TAU / 48.0;
				let r = 2.0 + (i % 3) as f32 * 0.9;
				let mut tr = Transform::new();
				tr.set_position(Vec3 {
					x: a.cos() * r,
					y: 0.8 + (i % 2) as f32 * 0.5,
					z: a.sin() * r,
				});
				let nid = SceneNodeId(next_node);
				next_node += 1;
				scene.nodes.push(SceneNode {
					id: nid,
					name: format!("pt_{i}"),
					parent: SceneNodeId(0),
					mesh: SceneMeshId(0),
					material: None,
					local_transform: tr,
					visible: true,
				});
				scene.lights.push(SceneLight::Point {
					node: nid,
					name: format!("pt_{i}"),
					color: [
						0.4 + 0.6 * ((i * 7) % 10) as f32 / 10.0,
						0.4 + 0.6 * ((i * 3) % 10) as f32 / 10.0,
						0.4 + 0.6 * ((i * 11) % 10) as f32 / 10.0,
					],
					intensity: 3.5,
					radius: 3.5,
				});
			}
			for i in 0..16u32 {
				let a = (i as f32) * std::f32::consts::TAU / 16.0;
				let mut tr = Transform::new();
				tr.set_position(Vec3 {
					x: a.cos() * 3.0,
					y: 2.2,
					z: a.sin() * 3.0,
				});
				let nid = SceneNodeId(next_node);
				next_node += 1;
				scene.nodes.push(SceneNode {
					id: nid,
					name: format!("spot_{i}"),
					parent: SceneNodeId(0),
					mesh: SceneMeshId(0),
					material: None,
					local_transform: tr,
					visible: true,
				});
				scene.lights.push(SceneLight::Spot {
					node: nid,
					name: format!("spot_{i}"),
					color: [1.0, 0.85, 0.65],
					intensity: 5.0,
					radius: 5.5,
					cone_inner_rad: 0.35,
					cone_outer_rad: 0.65,
				});
			}
		}
		scene
	};

	let bench_viewport = |label: &str, w: u32, h: u32, scene: &Scene, post: &ScenePostConfig| {
		let camera = Camera::new_perspective(
			Vec3 {
				x: 0.0,
				y: 2.4,
				z: 5.2,
			},
			Vec3 {
				x: 0.0,
				y: 0.0,
				z: 0.0,
			},
			45.0,
			w as f32 / h as f32,
			0.1,
			40.0,
		);
		let renderer = Renderer::new_with_readback(
			&runtime,
			RendererConfig {
				width: w,
				height: h,
				target_slot_count: 2,
				max_vertex_count: 65_536,
				max_index_count: 131_072,
				max_materials_per_scene: 8,
				clear_color: Color::new(0.04, 0.05, 0.08, 1.0),
				..Default::default()
			},
			false,
		)
		.expect("create viewport renderer");

		// Warmup (lets background E-core Slang JIT admit specialized surface + post pipelines)
		for _ in 0..12 {
			renderer
				.begin_frame_scene_with_post(scene, &camera, Some(post))
				.expect("begin warmup");
			let frame = renderer.submit_frame().expect("submit warmup");
			frame.producer().wait().expect("wait warmup");
			drop(frame);
			renderer.collect().expect("collect warmup");
		}
		// Give background E-core JIT a moment to finish admission before steady-state measurement
		std::thread::sleep(std::time::Duration::from_millis(250));
		for _ in 0..4 {
			renderer
				.begin_frame_scene_with_post(scene, &camera, Some(post))
				.expect("begin pre");
			let frame = renderer.submit_frame().expect("submit pre");
			frame.producer().wait().expect("wait pre");
			drop(frame);
			renderer.collect().expect("collect pre");
		}

		let mut samples_us = Vec::with_capacity(32);
		for _ in 0..32 {
			let t0 = Instant::now();
			renderer
				.begin_frame_scene_with_post(scene, &camera, Some(post))
				.expect("begin");
			let frame = renderer.submit_frame().expect("submit");
			frame.producer().wait().expect("wait");
			samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
			drop(frame);
			renderer.collect().expect("collect");
		}
		let p50_ms = pct(&mut samples_us, 0.50) / 1000.0;
		let p95_ms = pct(&mut samples_us, 0.95) / 1000.0;
		eprintln!(
			"BENCH_FRAME[{label} {w}x{h}]: p50={p50_ms:.2}ms ({:.1} FPS) | p95={p95_ms:.2}ms (n=32)",
			1000.0 / p50_ms.max(0.001)
		);
		renderer.close().expect("close renderer");
	};

	let scene_std = build_scene(false);
	let scene_64l = build_scene(true);
	let post_ss_gi = ScenePostConfig {
		enabled: true,
		tone_mapping: true,
		ambient_occlusion: true,
		indirect_lighting: true,
		..Default::default()
	};
	let post_full_fx = ScenePostConfig {
		enabled: true,
		tone_mapping: true,
		ambient_occlusion: true,
		indirect_lighting: true,
		ssr: true,
		bloom: 0.15,
		taa: true,
		..Default::default()
	};

	bench_viewport("ssao_ssgi_tonemap", 1920, 1080, &scene_std, &post_ss_gi);
	bench_viewport(
		"full_fx_ssr_bloom_taa",
		1920,
		1080,
		&scene_std,
		&post_full_fx,
	);
	bench_viewport(
		"64lights_clustered_full_fx",
		1920,
		1080,
		&scene_64l,
		&post_full_fx,
	);
	bench_viewport("ssao_ssgi_tonemap", 2560, 1440, &scene_std, &post_ss_gi);
	bench_viewport(
		"full_fx_ssr_bloom_taa",
		2560,
		1440,
		&scene_std,
		&post_full_fx,
	);
}
