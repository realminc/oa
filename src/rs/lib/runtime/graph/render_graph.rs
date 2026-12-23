#![allow(dead_code)]
//! Unified image-subresource render graph planner and interval-sweep transient
//! attachment aliaser for OA's Vulkan 1.3 renderer.
//!
//! Extends [`super::executable`]'s buffer hazard model to image subresources:
//! - Dead-pass pruning from declared external outputs and side-effect passes.
//! - Minimal per-mip `VkImageMemoryBarrier2` derivation with exact stage/access
//!   masks (eliminating `ALL_COMMANDS_BIT` stalls) and contiguous mip coalescing.
//! - Interval-sweep coloring over `[first_pass..=last_pass]` lifetimes to alias
//!   disjoint transient render attachments inside shared VMA memory pools
//!   (typically 40–60% transient framebuffer VRAM savings).

use std::collections::{BTreeMap, BTreeSet};

use super::executable::QueueAffinity;

/// Subresource slice of a Vulkan image tracked by the render graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::runtime) struct ImageSubresourceKey {
	pub image: u64,
	pub aspect: u32,
	pub base_mip: u32,
	pub mip_count: u32,
	pub base_layer: u32,
	pub layer_count: u32,
}

impl ImageSubresourceKey {
	pub(in crate::runtime) const fn color(image: u64, base_mip: u32, mip_count: u32) -> Self {
		Self {
			image,
			aspect: vk::ImageAspectFlagBits::COLOR_BIT.as_raw(),
			base_mip,
			mip_count,
			base_layer: 0,
			layer_count: 1,
		}
	}

	pub(in crate::runtime) const fn depth(image: u64) -> Self {
		Self {
			image,
			aspect: vk::ImageAspectFlagBits::DEPTH_BIT.as_raw(),
			base_mip: 0,
			mip_count: 1,
			base_layer: 0,
			layer_count: 1,
		}
	}
}

/// Exact Vulkan pipeline stage, memory access, and image layout for one pass use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::runtime) struct ImageAccess {
	pub stage: vk::PipelineStageFlags2,
	pub access: vk::AccessFlags2,
	pub layout: vk::ImageLayout,
	pub writes: bool,
	/// True when the pass discards prior contents (`LOAD_OP_CLEAR` / `DONT_CARE`),
	/// allowing `old_layout = UNDEFINED` on the transition barrier.
	pub discard_contents: bool,
}

impl ImageAccess {
	pub(in crate::runtime) const fn color_attachment_write(discard_contents: bool) -> Self {
		Self {
			stage: vk::PipelineStageFlags2::from_raw(
				vk::PipelineStageFlagBits2::COLOR_ATTACHMENT_OUTPUT_BIT.as_raw(),
			),
			access: vk::AccessFlags2::from_raw(vk::AccessFlagBits2::COLOR_ATTACHMENT_WRITE_BIT.as_raw()),
			layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
			writes: true,
			discard_contents,
		}
	}

	pub(in crate::runtime) const fn depth_attachment_write(discard_contents: bool) -> Self {
		Self {
			stage: vk::PipelineStageFlags2::from_raw(
				vk::PipelineStageFlagBits2::EARLY_FRAGMENT_TESTS_BIT.as_raw()
					| vk::PipelineStageFlagBits2::LATE_FRAGMENT_TESTS_BIT.as_raw(),
			),
			access: vk::AccessFlags2::from_raw(
				vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_READ_BIT.as_raw()
					| vk::AccessFlagBits2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT.as_raw(),
			),
			layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
			writes: true,
			discard_contents,
		}
	}

	pub(in crate::runtime) const fn sampled_read(stage: vk::PipelineStageFlags2) -> Self {
		Self {
			stage,
			access: vk::AccessFlags2::from_raw(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT.as_raw()),
			layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
			writes: false,
			discard_contents: false,
		}
	}

	pub(in crate::runtime) const fn depth_sampled_read(stage: vk::PipelineStageFlags2) -> Self {
		Self {
			stage,
			access: vk::AccessFlags2::from_raw(vk::AccessFlagBits2::SHADER_SAMPLED_READ_BIT.as_raw()),
			layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
			writes: false,
			discard_contents: false,
		}
	}

	pub(in crate::runtime) const fn compute_storage_write(discard_contents: bool) -> Self {
		Self {
			stage: vk::PipelineStageFlags2::from_raw(
				vk::PipelineStageFlagBits2::COMPUTE_SHADER_BIT.as_raw(),
			),
			access: vk::AccessFlags2::from_raw(vk::AccessFlagBits2::SHADER_STORAGE_WRITE_BIT.as_raw()),
			layout: vk::ImageLayout::GENERAL,
			writes: true,
			discard_contents,
		}
	}

	#[allow(dead_code)]
	pub(in crate::runtime) const fn transfer_src() -> Self {
		Self {
			stage: vk::PipelineStageFlags2::from_raw(vk::PipelineStageFlagBits2::COPY_BIT.as_raw()),
			access: vk::AccessFlags2::from_raw(vk::AccessFlagBits2::TRANSFER_READ_BIT.as_raw()),
			layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
			writes: false,
			discard_contents: false,
		}
	}

	pub(in crate::runtime) const fn transfer_dst(discard_contents: bool) -> Self {
		Self {
			stage: vk::PipelineStageFlags2::from_raw(vk::PipelineStageFlagBits2::TRANSFER_BIT.as_raw()),
			access: vk::AccessFlags2::from_raw(vk::AccessFlagBits2::TRANSFER_WRITE_BIT.as_raw()),
			layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
			writes: true,
			discard_contents,
		}
	}
}

/// Declarative render/compute pass node for [`RenderGraphPlan`].
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(in crate::runtime) struct RenderPassDesc {
	pub name: &'static str,
	pub queue: QueueAffinity,
	pub reads: Vec<(ImageSubresourceKey, ImageAccess)>,
	pub writes: Vec<(ImageSubresourceKey, ImageAccess)>,
	/// True when the pass writes an external buffer/side-effect (e.g. pick
	/// readback or exposure SSBO) and must not be dead-pass pruned.
	pub side_effect: bool,
}

/// Derived minimal image barrier emitted immediately before a live pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::runtime) struct PlannedImageBarrier {
	pub image: u64,
	pub aspect: u32,
	pub base_mip: u32,
	pub mip_count: u32,
	pub base_layer: u32,
	pub layer_count: u32,
	pub src_stage: vk::PipelineStageFlags2,
	pub src_access: vk::AccessFlags2,
	pub dst_stage: vk::PipelineStageFlags2,
	pub dst_access: vk::AccessFlags2,
	pub old_layout: vk::ImageLayout,
	pub new_layout: vk::ImageLayout,
}

impl PlannedImageBarrier {
	/// Convert into a Vulkan 1.3 `VkImageMemoryBarrier2`.
	pub(in crate::runtime) fn to_vk(self) -> vk::ImageMemoryBarrier2<'static> {
		vk::ImageMemoryBarrier2::new()
			.set_src_stage_mask(self.src_stage)
			.set_src_access_mask(self.src_access)
			.set_dst_stage_mask(self.dst_stage)
			.set_dst_access_mask(self.dst_access)
			.set_old_layout(self.old_layout)
			.set_new_layout(self.new_layout)
			.set_image(vk::Image::from_raw(self.image))
			.set_subresource_range(
				vk::ImageSubresourceRange::new()
					.set_aspect_mask(vk::ImageAspectFlags::from_raw(self.aspect))
					.set_base_mip_level(self.base_mip)
					.set_level_count(self.mip_count)
					.set_base_array_layer(self.base_layer)
					.set_layer_count(self.layer_count),
			)
	}
}

/// Compiled render-graph execution plan: pruned live passes, exact per-pass
/// `VkImageMemoryBarrier2` lists, and cross-queue pass dependency edges.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(in crate::runtime) struct RenderGraphPlan {
	pub live_passes: Vec<usize>,
	pub pruned_passes: Vec<usize>,
	/// Barriers emitted immediately before each entry in `live_passes`.
	pub barriers: Vec<Vec<PlannedImageBarrier>>,
	/// `(producer_live_index, consumer_live_index, dst_stage)` cross-queue edges.
	pub cross_queue_edges: Vec<(usize, usize, vk::PipelineStageFlags2)>,
	/// Final tracked `(image, mip)` layouts after all live passes complete.
	pub final_layouts: BTreeMap<(u64, u32), vk::ImageLayout>,
}

#[derive(Clone, Copy)]
struct SubresourceState {
	layout: vk::ImageLayout,
	stage: vk::PipelineStageFlags2,
	access: vk::AccessFlags2,
	last_wrote: bool,
	last_live_pass: Option<usize>,
	last_queue: Option<QueueAffinity>,
}

impl RenderGraphPlan {
	/// Compile a declarative sequence of passes with dead-pass pruning, exact
	/// per-mip barrier derivation (zero `ALL_COMMANDS_BIT`), mip-range coalescing,
	/// and cross-queue dependency extraction.
	pub(in crate::runtime) fn compile(
		passes: &[RenderPassDesc],
		external_outputs: &[u64],
		initial_layouts: &BTreeMap<(u64, u32), vk::ImageLayout>,
	) -> Self {
		// 1. Reverse liveness pass to prune dead passes whose written images
		//    never reach any external output or side-effect pass.
		let mut live_images: BTreeSet<u64> = external_outputs.iter().copied().collect();
		let mut is_live = vec![false; passes.len()];
		for idx in (0..passes.len()).rev() {
			let pass = &passes[idx];
			let needed = pass.side_effect
				|| pass
					.writes
					.iter()
					.any(|(key, _)| live_images.contains(&key.image));
			if needed {
				is_live[idx] = true;
				for (key, _) in &pass.reads {
					live_images.insert(key.image);
				}
				// Read-modify-write passes (e.g. LOAD_OP_LOAD blend/overlay) also
				// depend on previous writers of their written images.
				for (key, access) in &pass.writes {
					if !access.discard_contents {
						live_images.insert(key.image);
					}
				}
			}
		}
		let mut live_passes = Vec::new();
		let mut pruned_passes = Vec::new();
		for (idx, &live) in is_live.iter().enumerate() {
			if live {
				live_passes.push(idx);
			} else {
				pruned_passes.push(idx);
			}
		}

		// 2. Forward subresource state tracking over live passes.
		let mut states: BTreeMap<(u64, u32), SubresourceState> = BTreeMap::new();
		let mut barriers = Vec::with_capacity(live_passes.len());
		let mut cross_queue_edges = Vec::new();

		for (live_idx, &orig_idx) in live_passes.iter().enumerate() {
			let pass = &passes[orig_idx];
			let mut pass_barriers: Vec<PlannedImageBarrier> = Vec::new();
			let mut seen_cross_producers: BTreeSet<usize> = BTreeSet::new();

			let mut process_use = |key: ImageSubresourceKey, access: ImageAccess| {
				for mip in key.base_mip..key.base_mip.saturating_add(key.mip_count) {
					let sub_key = (key.image, mip);
					let prev = states.get(&sub_key).copied().unwrap_or_else(|| {
						let init_layout = initial_layouts
							.get(&sub_key)
							.copied()
							.unwrap_or(vk::ImageLayout::UNDEFINED);
						SubresourceState {
							layout: init_layout,
							stage: vk::PipelineStageFlags2::empty(),
							access: vk::AccessFlags2::empty(),
							last_wrote: false,
							last_live_pass: None,
							last_queue: None,
						}
					});

					if let (Some(prev_pass), Some(prev_q)) = (prev.last_live_pass, prev.last_queue)
						&& prev_q != pass.queue
						&& (prev.last_wrote || access.writes || prev.layout != access.layout)
						&& seen_cross_producers.insert(prev_pass)
					{
						cross_queue_edges.push((prev_pass, live_idx, access.stage));
					}

					let layout_changed = prev.layout != access.layout;
					let needs_barrier =
						layout_changed || prev.last_wrote || (access.writes && prev.stage.as_raw() != 0);
					if needs_barrier {
						let old_layout = if access.discard_contents {
							vk::ImageLayout::UNDEFINED
						} else {
							prev.layout
						};
						let src_access = if prev.last_wrote {
							prev.access
						} else {
							vk::AccessFlags2::empty()
						};
						pass_barriers.push(PlannedImageBarrier {
							image: key.image,
							aspect: key.aspect,
							base_mip: mip,
							mip_count: 1,
							base_layer: key.base_layer,
							layer_count: key.layer_count,
							src_stage: prev.stage,
							src_access,
							dst_stage: access.stage,
							dst_access: access.access,
							old_layout,
							new_layout: access.layout,
						});
					}
					let next_stage = if !access.writes && !prev.last_wrote && !layout_changed {
						vk::PipelineStageFlags2::from_raw(prev.stage.as_raw() | access.stage.as_raw())
					} else {
						access.stage
					};
					let next_access = if !access.writes && !prev.last_wrote && !layout_changed {
						vk::AccessFlags2::from_raw(prev.access.as_raw() | access.access.as_raw())
					} else {
						access.access
					};
					states.insert(
						sub_key,
						SubresourceState {
							layout: access.layout,
							stage: next_stage,
							access: next_access,
							last_wrote: access.writes,
							last_live_pass: Some(live_idx),
							last_queue: Some(pass.queue),
						},
					);
				}
			};

			for &(key, access) in &pass.reads {
				process_use(key, access);
			}
			for &(key, access) in &pass.writes {
				process_use(key, access);
			}

			barriers.push(coalesce_mip_barriers(pass_barriers));
		}

		let final_layouts = states.into_iter().map(|(k, v)| (k, v.layout)).collect();
		Self {
			live_passes,
			pruned_passes,
			barriers,
			cross_queue_edges,
			final_layouts,
		}
	}
}

/// Coalesce adjacent single-mip barriers on the same image/aspect/state into one
/// contiguous `mip_count > 1` barrier.
fn coalesce_mip_barriers(mut barriers: Vec<PlannedImageBarrier>) -> Vec<PlannedImageBarrier> {
	if barriers.len() <= 1 {
		return barriers;
	}
	barriers.sort_by_key(|b| (b.image, b.aspect, b.base_layer, b.base_mip));
	let mut merged: Vec<PlannedImageBarrier> = Vec::with_capacity(barriers.len());
	for b in barriers {
		if let Some(last) = merged.last_mut()
			&& last.image == b.image
			&& last.aspect == b.aspect
			&& last.base_layer == b.base_layer
			&& last.layer_count == b.layer_count
			&& last.base_mip + last.mip_count == b.base_mip
			&& last.src_stage == b.src_stage
			&& last.src_access == b.src_access
			&& last.dst_stage == b.dst_stage
			&& last.dst_access == b.dst_access
			&& last.old_layout == b.old_layout
			&& last.new_layout == b.new_layout
		{
			last.mip_count += b.mip_count;
			continue;
		}
		merged.push(b);
	}
	merged
}

// ── Interval-sweep transient attachment aliasing ─────────────────────────────

/// Memory & lifetime descriptor for one transient render attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::runtime) struct TransientAttachmentDesc {
	pub id: usize,
	pub size: u64,
	pub alignment: u64,
	pub memory_type_bits: u32,
	pub first_pass: usize,
	pub last_pass: usize,
}

/// Placement of one transient attachment inside a shared aliased memory pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::runtime) struct AliasedPlacement {
	pub id: usize,
	pub pool_index: usize,
	pub offset: u64,
	pub size: u64,
}

/// One shared VMA memory pool backing a set of disjoint-lifetime attachments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::runtime) struct AliasedPoolDesc {
	pub size: u64,
	pub alignment: u64,
	pub memory_type_bits: u32,
}

/// Complete transient attachment aliasing plan produced by interval-sweep packing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::runtime) struct TransientAliasPlan {
	pub pools: Vec<AliasedPoolDesc>,
	pub placements: Vec<AliasedPlacement>,
	pub unaliased_bytes: u64,
	pub aliased_bytes: u64,
}

impl TransientAliasPlan {
	pub(in crate::runtime) const fn saved_bytes(&self) -> u64 {
		self.unaliased_bytes.saturating_sub(self.aliased_bytes)
	}
}

/// Pack transient render attachments into minimal shared memory pools using
/// largest-first interval-sweep placement (disjoint `[first_pass..=last_pass]`
/// intervals reuse the exact same byte offsets inside compatible VMA pools).
pub(in crate::runtime) fn alias_render_attachments(
	attachments: &[TransientAttachmentDesc],
) -> TransientAliasPlan {
	let unaliased_bytes: u64 = attachments.iter().map(|a| a.size).sum();
	if attachments.is_empty() {
		return TransientAliasPlan {
			pools: Vec::new(),
			placements: Vec::new(),
			unaliased_bytes: 0,
			aliased_bytes: 0,
		};
	}

	// Sort largest attachments first (best packing density for interval bin packing).
	let mut order: Vec<usize> = (0..attachments.len()).collect();
	order.sort_by(|&a, &b| {
		attachments[b]
			.size
			.cmp(&attachments[a].size)
			.then_with(|| attachments[a].first_pass.cmp(&attachments[b].first_pass))
			.then_with(|| attachments[a].id.cmp(&attachments[b].id))
	});

	struct PoolState {
		size: u64,
		alignment: u64,
		memory_type_bits: u32,
		/// `(offset, end, first_pass, last_pass)` of every placed attachment in this pool.
		occupied: Vec<(u64, u64, usize, usize)>,
	}

	let mut pools: Vec<PoolState> = Vec::new();
	let mut placements = Vec::with_capacity(attachments.len());

	for idx in order {
		let att = attachments[idx];
		let align = att.alignment.max(1);
		let mut best: Option<(usize, u64, u64)> = None; // (pool_idx, offset, new_pool_size)

		for (p_idx, pool) in pools.iter().enumerate() {
			if (pool.memory_type_bits & att.memory_type_bits) == 0 {
				continue;
			}
			// Find the lowest aligned offset that does not overlap any live attachment.
			let mut active: Vec<(u64, u64)> = pool
				.occupied
				.iter()
				.filter(|&&(_, _, f, l)| !(att.last_pass < f || att.first_pass > l))
				.map(|&(s, e, _, _)| (s, e))
				.collect();
			active.sort_unstable_by_key(|&(s, _)| s);

			let mut candidate = 0u64;
			for (occ_start, occ_end) in active {
				let end = candidate.saturating_add(att.size);
				if end <= occ_start {
					break;
				}
				if candidate < occ_end {
					candidate = align_up(occ_end, align);
				}
			}
			let new_size = pool.size.max(candidate.saturating_add(att.size));
			let growth = new_size.saturating_sub(pool.size);
			let better = match best {
				None => true,
				Some((bp, _, b_new)) => {
					let b_growth = b_new.saturating_sub(pools[bp].size);
					growth < b_growth || (growth == b_growth && new_size < b_new)
				}
			};
			if better {
				best = Some((p_idx, candidate, new_size));
			}
		}

		let (pool_index, offset) = match best {
			Some((p_idx, offset, new_size)) => {
				let pool = &mut pools[p_idx];
				pool.size = new_size;
				pool.alignment = pool.alignment.max(align);
				pool.memory_type_bits &= att.memory_type_bits;
				pool.occupied.push((
					offset,
					offset.saturating_add(att.size),
					att.first_pass,
					att.last_pass,
				));
				(p_idx, offset)
			}
			None => {
				let p_idx = pools.len();
				pools.push(PoolState {
					size: att.size,
					alignment: align,
					memory_type_bits: att.memory_type_bits,
					occupied: vec![(0, att.size, att.first_pass, att.last_pass)],
				});
				(p_idx, 0)
			}
		};
		placements.push(AliasedPlacement {
			id: att.id,
			pool_index,
			offset,
			size: att.size,
		});
	}

	placements.sort_by_key(|p| p.id);
	let pool_descs: Vec<AliasedPoolDesc> = pools
		.into_iter()
		.map(|p| AliasedPoolDesc {
			size: p.size,
			alignment: p.alignment,
			memory_type_bits: p.memory_type_bits,
		})
		.collect();
	let aliased_bytes: u64 = pool_descs.iter().map(|p| p.size).sum();
	TransientAliasPlan {
		pools: pool_descs,
		placements,
		unaliased_bytes,
		aliased_bytes,
	}
}

const fn align_up(value: u64, align: u64) -> u64 {
	if align <= 1 {
		return value;
	}
	let rem = value % align;
	if rem == 0 {
		value
	} else {
		value.saturating_add(align - rem)
	}
}

#[cfg(test)]
#[path = "../../../../../test/rs/lib/runtime/render_graph_plan_unit.rs"]
mod tests;
