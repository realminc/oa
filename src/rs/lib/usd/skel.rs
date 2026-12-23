//! UsdSkel authoring adapter — `Skeleton` and `SkelAnimation` prims over a
//! [`UsdLayer`].
//!
//! Deliberately typed on plain arrays (joint paths, `matrix4d` rows, dense
//! T/R/S channels) rather than `core::Skeleton`/`AnimationClip`: the format
//! layer stays domain-free so both the scene exporter and the AniLM clip
//! writer share one emission path, and `lib/usd` remains extractable to
//! `port/usd` without an OA dependency.

use crate::{Error, Result};

use super::{UsdLayer, UsdListOp, UsdValue};

/// Dense skeletal animation channels for one `SkelAnimation` prim, in
/// declared `joints` channel order.
///
/// Each channel holds either `frame_count * joint_count` elements
/// (time-sampled, frame-major) or exactly `joint_count` elements (static).
/// `time_codes` has one stage time code per frame.
#[derive(Clone, Copy)]
pub struct SkelClipChannels<'a> {
	/// Channel joint paths (`token[] joints`), e.g. `"pelvis/left_hip"`.
	pub joint_paths: &'a [String],
	/// Stage time codes (`time * framesPerSecond`), one per frame.
	pub time_codes: &'a [f64],
	/// `[x, y, z]` translations.
	pub translations: &'a [[f32; 3]],
	/// `[x, y, z, w]` rotations (normalized by the caller).
	pub rotations: &'a [[f32; 4]],
	/// `[x, y, z]` scales; empty omits the `scales` attribute entirely.
	pub scales: &'a [[f32; 3]],
}

/// Author a `Skeleton` prim at `skel_path` with `uniform` `joints`,
/// `bindTransforms`, and `restTransforms`, plus `SkelBindingAPI`.
///
/// `animation_source` is the `SkelAnimation` prim path bound via
/// `skel:animationSource` (pass `None` when no clip targets the skeleton).
///
/// # Errors
///
/// Returns an error when the array lengths disagree or contain non-finite
/// values.
pub fn add_skeleton(
	layer: &mut UsdLayer,
	skel_path: &str,
	joint_paths: &[String],
	bind_transforms: &[[[f64; 4]; 4]],
	rest_transforms: &[[[f64; 4]; 4]],
	animation_source: Option<&str>,
) -> Result<()> {
	if joint_paths.is_empty() {
		return Err(invalid("skeleton must contain at least one joint"));
	}
	if bind_transforms.len() != joint_paths.len() || rest_transforms.len() != joint_paths.len() {
		return Err(invalid(
			"skeleton joints/bindTransforms/restTransforms lengths disagree",
		));
	}
	for m in bind_transforms.iter().chain(rest_transforms) {
		for row in m {
			for v in row {
				if !v.is_finite() {
					return Err(invalid("skeleton transform contains non-finite values"));
				}
			}
		}
	}

	let spec = layer.define_prim(skel_path, "Skeleton");
	spec.fields.insert(
		"apiSchemas".to_owned(),
		UsdValue::ListOp(UsdListOp::prepended(vec![UsdValue::Token(
			"SkelBindingAPI".to_owned(),
		)])),
	);
	layer
		.create_attribute(
			skel_path,
			"joints",
			"token[]",
			UsdValue::TokenArray(joint_paths.to_vec()),
		)
		.fields
		.insert(
			"variability".to_owned(),
			UsdValue::Token("uniform".to_owned()),
		);
	layer
		.create_attribute(
			skel_path,
			"bindTransforms",
			"matrix4d[]",
			UsdValue::Matrix4dArray(bind_transforms.to_vec()),
		)
		.fields
		.insert(
			"variability".to_owned(),
			UsdValue::Token("uniform".to_owned()),
		);
	layer
		.create_attribute(
			skel_path,
			"restTransforms",
			"matrix4d[]",
			UsdValue::Matrix4dArray(rest_transforms.to_vec()),
		)
		.fields
		.insert(
			"variability".to_owned(),
			UsdValue::Token("uniform".to_owned()),
		);
	if let Some(anim) = animation_source {
		layer.create_relationship(skel_path, "skel:animationSource", vec![anim.to_owned()]);
	}
	Ok(())
}

/// Author a `SkelAnimation` prim at `anim_path` carrying `clip`'s channels.
/// Channels of length `frames * joints` become `timeSamples`; channels of
/// length `joints` become static `default` values.
///
/// # Errors
///
/// Returns an error on empty/odd channel lengths or non-finite data.
pub fn add_skel_animation(
	layer: &mut UsdLayer,
	anim_path: &str,
	clip: &SkelClipChannels<'_>,
) -> Result<()> {
	let ch_n = clip.joint_paths.len();
	let frame_n = clip.time_codes.len();
	if ch_n == 0 || frame_n == 0 {
		return Err(invalid("SkelAnimation needs joints and at least one frame"));
	}
	layer.define_prim(anim_path, "SkelAnimation");
	layer
		.create_attribute(
			anim_path,
			"joints",
			"token[]",
			UsdValue::TokenArray(clip.joint_paths.to_vec()),
		)
		.fields
		.insert(
			"variability".to_owned(),
			UsdValue::Token("uniform".to_owned()),
		);

	let mut channel = ChannelSpec {
		layer,
		anim_path,
		ch_n,
		frame_n,
		time_codes: clip.time_codes,
	};
	channel.emit(
		"translations",
		"float3[]",
		clip.translations,
		UsdValue::Vec3fArray,
	)?;
	channel.emit("rotations", "quatf[]", clip.rotations, UsdValue::QuatfArray)?;
	channel.emit("scales", "half3[]", clip.scales, UsdValue::Vec3fArray)?;
	Ok(())
}

/// Per-prim emission context shared across a `SkelAnimation`'s T/R/S
/// channels.
struct ChannelSpec<'a> {
	layer: &'a mut UsdLayer,
	anim_path: &'a str,
	ch_n: usize,
	frame_n: usize,
	time_codes: &'a [f64],
}

impl ChannelSpec<'_> {
	/// Emit one channel as `timeSamples` (when `data.len() ==
	/// frames*joints`), static `default` (when `data.len() == joints`), or
	/// skip it entirely (empty).
	fn emit<T: Copy + Finite>(
		&mut self,
		name: &str,
		type_name: &str,
		data: &[T],
		to_value: fn(Vec<T>) -> UsdValue,
	) -> Result<()> {
		if data.is_empty() {
			return Ok(());
		}
		for v in data {
			v.check_finite(name)?;
		}
		if data.len() == self.frame_n * self.ch_n {
			let samples: Vec<(f64, UsdValue)> = self
				.time_codes
				.iter()
				.enumerate()
				.map(|(f, &tc)| {
					(
						tc,
						to_value(data[f * self.ch_n..(f + 1) * self.ch_n].to_vec()),
					)
				})
				.collect();
			self
				.layer
				.create_attribute(self.anim_path, name, type_name, to_value(Vec::new()))
				.fields
				.insert("timeSamples".to_owned(), UsdValue::TimeSamples(samples));
		} else if data.len() == self.ch_n {
			self
				.layer
				.create_attribute(self.anim_path, name, type_name, to_value(data.to_vec()));
		} else {
			return Err(invalid(&format!(
				"SkelAnimation '{name}' channel length {} matches neither joints ({}) nor frames*joints",
				data.len(),
				self.ch_n
			)));
		}
		Ok(())
	}
}

trait Finite {
	fn check_finite(&self, channel: &str) -> Result<()>;
}

impl Finite for [f32; 3] {
	fn check_finite(&self, channel: &str) -> Result<()> {
		if self.iter().all(|v| v.is_finite()) {
			Ok(())
		} else {
			Err(invalid(&format!(
				"SkelAnimation {channel} channel contains non-finite values"
			)))
		}
	}
}

impl Finite for [f32; 4] {
	fn check_finite(&self, channel: &str) -> Result<()> {
		if self.iter().all(|v| v.is_finite()) {
			Ok(())
		} else {
			Err(invalid(&format!(
				"SkelAnimation {channel} channel contains non-finite values"
			)))
		}
	}
}

fn invalid(msg: &str) -> Error {
	Error::invalid_argument(format!("USD: {msg}"))
}
