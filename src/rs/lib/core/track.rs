//! High-performance skeletal and node animation clips with cursor-cached
//! sampling for both dense uniform clips (OpenUSD / motion capture / ML) and
//! sparse multi-channel tracks (glTF 2.0 STEP / LINEAR / CUBICSPLINE).

use crate::{
	Error, Result,
	core::Transform,
	vlm::{Quat, Vec3},
};

use super::{AnimInterpolation, AnimWrapMode};

/// Reusable zero-allocation cursor cache for monotonic animation evaluation.
#[derive(Clone, Debug, Default)]
pub struct ClipEvalCursor {
	dense_frame: usize,
	channel_cursors: Vec<[usize; 3]>,
}

impl ClipEvalCursor {
	/// Fresh cursor with no cached frame indices.
	#[inline]
	#[must_use]
	pub fn new() -> Self {
		Self::default()
	}

	/// Reset all cached frame indices (e.g. when switching clips).
	pub fn reset(&mut self) {
		self.dense_frame = 0;
		self.channel_cursors.clear();
	}
}

/// Sparse scalar-time keyframe track supporting `Step`, `Linear`, and glTF
/// `CubicSpline` (`[in_tangent, value, out_tangent]` triplets per keyframe).
#[derive(Clone, Debug, PartialEq)]
pub struct TrackSamples<T: Copy> {
	/// Non-decreasing sample timestamps in seconds.
	pub times: Vec<f32>,
	/// Sample values (`times.len()` entries for `Step`/`Linear`, or
	/// `3 * times.len()` `[in_tangent, value, out_tangent]` entries for `CubicSpline`).
	pub values: Vec<T>,
	/// Interpolation mode between adjacent keys.
	pub interpolation: AnimInterpolation,
}

impl<T: Copy> TrackSamples<T> {
	/// Validate timestamp ordering and value count.
	///
	/// # Errors
	///
	/// Returns an error if `times` is empty, non-finite, decreasing, or if
	/// `values.len()` does not match the interpolation mode.
	pub fn validate(&self) -> Result<()> {
		if self.times.is_empty() {
			return Err(Error::invalid_argument(
				"Animation track requires at least one keyframe",
			));
		}
		let expected = match self.interpolation {
			AnimInterpolation::CubicSpline => self.times.len().saturating_mul(3),
			AnimInterpolation::Step | AnimInterpolation::Linear => self.times.len(),
		};
		if self.values.len() != expected {
			return Err(Error::invalid_argument(
				"Animation track value count does not match timestamp count and interpolation mode",
			));
		}
		for (i, &t) in self.times.iter().enumerate() {
			if !t.is_finite() {
				return Err(Error::invalid_argument(
					"Animation track timestamps must be finite",
				));
			}
			if i > 0 && t < self.times[i - 1] {
				return Err(Error::invalid_argument(
					"Animation track timestamps must be non-decreasing",
				));
			}
		}
		Ok(())
	}

	/// Last keyframe time in seconds.
	pub fn end_time(&self) -> f32 {
		self.times.last().copied().unwrap_or(0.0)
	}

	/// Locate segment `(idx_a, idx_b, weight, dt)` with O(1) temporal coherence
	/// when advancing smoothly and O(log N) fallback on random seek.
	#[inline]
	fn locate(&self, time: f32, cursor: &mut usize) -> (usize, usize, f32, f32) {
		let n = self.times.len();
		if n <= 1 || time <= self.times[0] {
			*cursor = 0;
			return (0, 0, 0.0, 0.0);
		}
		if time >= self.times[n - 1] {
			*cursor = n - 2;
			return (n - 1, n - 1, 0.0, 0.0);
		}
		let mut i = (*cursor).min(n - 2);
		// Fast path: cursor is still on the active segment or advanced by 1 frame.
		if !(self.times[i] <= time && time <= self.times[i + 1]) {
			if i + 2 < n && self.times[i + 1] <= time && time <= self.times[i + 2] {
				i += 1;
			} else if i > 0 && self.times[i - 1] <= time && time <= self.times[i] {
				i -= 1;
			} else {
				// Binary search upper_bound: first index with times[idx] > time.
				let pos = self.times.partition_point(|&t| t <= time);
				i = pos.saturating_sub(1).min(n - 2);
			}
		}
		*cursor = i;
		let t0 = self.times[i];
		let t1 = self.times[i + 1];
		let dt = t1 - t0;
		let weight = if dt > 1.0e-9 {
			((time - t0) / dt).clamp(0.0, 1.0)
		} else {
			0.0
		};
		(i, i + 1, weight, dt)
	}
}

#[inline]
fn cubic_hermite_basis(t: f32) -> (f32, f32, f32, f32) {
	let t2 = t * t;
	let t3 = t2 * t;
	let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
	let h10 = t3 - 2.0 * t2 + t;
	let h01 = -2.0 * t3 + 3.0 * t2;
	let h11 = t3 - t2;
	(h00, h10, h01, h11)
}

impl TrackSamples<Vec3> {
	/// Sample a `Vec3` track at `time` seconds.
	#[inline]
	pub fn sample(&self, time: f32, cursor: &mut usize) -> Vec3 {
		let (a, b, w, dt) = self.locate(time, cursor);
		match self.interpolation {
			AnimInterpolation::Step => self.values[a],
			AnimInterpolation::Linear => {
				if a == b || w == 0.0 {
					self.values[a]
				} else {
					self.values[a].lerp(self.values[b], w)
				}
			}
			AnimInterpolation::CubicSpline => {
				if a == b || w == 0.0 {
					return self.values[a * 3 + 1];
				}
				let v0 = self.values[a * 3 + 1];
				let out_tan = self.values[a * 3 + 2] * dt;
				let in_tan = self.values[b * 3];
				let v1 = self.values[b * 3 + 1];
				let (h00, h10, h01, h11) = cubic_hermite_basis(w);
				v0 * h00 + out_tan * h10 + v1 * h01 + (in_tan * dt) * h11
			}
		}
	}
}

impl TrackSamples<Quat> {
	/// Sample a `Quat` track at `time` seconds with shortest-hemisphere slerp.
	#[inline]
	pub fn sample(&self, time: f32, cursor: &mut usize) -> Quat {
		let (a, b, w, dt) = self.locate(time, cursor);
		match self.interpolation {
			AnimInterpolation::Step => self.values[a],
			AnimInterpolation::Linear => {
				if a == b || w == 0.0 {
					self.values[a]
				} else {
					self.values[a]
						.try_slerp(self.values[b], w)
						.unwrap_or(self.values[a])
				}
			}
			AnimInterpolation::CubicSpline => {
				if a == b || w == 0.0 {
					return self.values[a * 3 + 1]
						.try_normalized()
						.unwrap_or_else(Quat::identity);
				}
				let v0 = self.values[a * 3 + 1];
				let out_tan = self.values[a * 3 + 2] * dt;
				let in_tan = self.values[b * 3] * dt;
				let v1 = self.values[b * 3 + 1];
				let (h00, h10, h01, h11) = cubic_hermite_basis(w);
				let raw = Quat {
					x: v0.x * h00 + out_tan.x * h10 + v1.x * h01 + in_tan.x * h11,
					y: v0.y * h00 + out_tan.y * h10 + v1.y * h01 + in_tan.y * h11,
					z: v0.z * h00 + out_tan.z * h10 + v1.z * h01 + in_tan.z * h11,
					w: v0.w * h00 + out_tan.w * h10 + v1.w * h01 + in_tan.w * h11,
				};
				raw.try_normalized().unwrap_or(v0)
			}
		}
	}
}

/// TRS animation tracks targeting one scene node or skeleton joint.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformTrack {
	/// Target index (scene node index or skeleton joint index depending on clip target).
	pub target_index: usize,
	/// Optional translation channel.
	pub translation: Option<TrackSamples<Vec3>>,
	/// Optional rotation channel (unit quaternions).
	pub rotation: Option<TrackSamples<Quat>>,
	/// Optional scale channel.
	pub scale: Option<TrackSamples<Vec3>>,
}

/// Packed frame-major skeletal animation clip (fast path for OpenUSD
/// `SkelAnimation`, motion-capture, and baked ML clips).
#[derive(Clone, Debug, PartialEq)]
pub struct DenseSkeletalClip {
	/// Target skeleton index in the owning asset.
	pub skeleton_index: usize,
	/// Maps dense clip channel `c` to skeleton joint index `joint_indices[c]`.
	pub joint_indices: Vec<u32>,
	/// Sorted frame timestamps in seconds (`frame_count` entries).
	pub frame_times: Vec<f32>,
	/// Frame-major translations (`frame_count * channel_count` or `channel_count` if static).
	pub translations: Vec<Vec3>,
	/// Frame-major rotations (`frame_count * channel_count` or `channel_count` if static).
	pub rotations: Vec<Quat>,
	/// Frame-major scales (`frame_count * channel_count`, `channel_count` if static, or empty for unit scale).
	pub scales: Vec<Vec3>,
	/// True when `frame_times` are uniformly spaced at `frames_per_second`, enabling O(1) direct indexing.
	pub is_uniform: bool,
	/// Uniform frame step in seconds (`1.0 / fps`) when `is_uniform` is true.
	pub frame_step: f32,
}

impl DenseSkeletalClip {
	/// Number of animated joint channels stored per frame.
	pub fn channel_count(&self) -> usize {
		self.joint_indices.len()
	}

	/// Number of frames stored.
	pub fn frame_count(&self) -> usize {
		self.frame_times.len()
	}

	/// Sample this dense clip at `time` seconds and write animated joints directly
	/// into `out_transforms` (indexed by skeleton joint index).
	pub fn sample_into(
		&self,
		time: f32,
		cursor: &mut ClipEvalCursor,
		out_transforms: &mut [Transform],
	) {
		let frames = self.frame_times.len();
		let channels = self.joint_indices.len();
		if frames == 0 || channels == 0 {
			return;
		}

		let (frame_a, frame_b, weight) = if frames == 1 || time <= self.frame_times[0] {
			cursor.dense_frame = 0;
			(0, 0, 0.0_f32)
		} else if time >= self.frame_times[frames - 1] {
			cursor.dense_frame = frames - 2;
			(frames - 1, frames - 1, 0.0_f32)
		} else if self.is_uniform && self.frame_step > 1.0e-9 {
			let rel = (time - self.frame_times[0]) / self.frame_step;
			let a = (rel.floor() as usize).min(frames - 2);
			let b = a + 1;
			let w = (rel - a as f32).clamp(0.0, 1.0);
			cursor.dense_frame = a;
			(a, b, w)
		} else {
			let mut i = cursor.dense_frame.min(frames - 2);
			if !(self.frame_times[i] <= time && time <= self.frame_times[i + 1]) {
				if i + 2 < frames && self.frame_times[i + 1] <= time && time <= self.frame_times[i + 2] {
					i += 1;
				} else if i > 0 && self.frame_times[i - 1] <= time && time <= self.frame_times[i] {
					i -= 1;
				} else {
					let pos = self.frame_times.partition_point(|&t| t <= time);
					i = pos.saturating_sub(1).min(frames - 2);
				}
			}
			cursor.dense_frame = i;
			let dt = self.frame_times[i + 1] - self.frame_times[i];
			let w = if dt > 1.0e-9 {
				((time - self.frame_times[i]) / dt).clamp(0.0, 1.0)
			} else {
				0.0
			};
			(i, i + 1, w)
		};

		let trans_dynamic = self.translations.len() == frames * channels;
		let rot_dynamic = self.rotations.len() == frames * channels;
		let scale_dynamic = self.scales.len() == frames * channels;
		let has_trans = trans_dynamic || self.translations.len() == channels;
		let has_rot = rot_dynamic || self.rotations.len() == channels;
		let has_scale = scale_dynamic || self.scales.len() == channels;

		let base_a = frame_a * channels;
		let base_b = frame_b * channels;
		let blend = frame_a != frame_b && weight > 1.0e-6;

		for ch in 0..channels {
			let joint_idx = self.joint_indices[ch] as usize;
			let Some(dst) = out_transforms.get_mut(joint_idx) else {
				continue;
			};
			if has_trans {
				let t = if trans_dynamic {
					if blend {
						self.translations[base_a + ch].lerp(self.translations[base_b + ch], weight)
					} else {
						self.translations[base_a + ch]
					}
				} else {
					self.translations[ch]
				};
				dst.set_position(t);
			}
			if has_rot {
				let q = if rot_dynamic {
					if blend {
						let qa = self.rotations[base_a + ch];
						let qb = self.rotations[base_b + ch];
						qa.try_slerp(qb, weight).unwrap_or(qa)
					} else {
						self.rotations[base_a + ch]
					}
				} else {
					self.rotations[ch]
				};
				dst.set_rotation(q);
			}
			if has_scale {
				let s = if scale_dynamic {
					if blend {
						self.scales[base_a + ch].lerp(self.scales[base_b + ch], weight)
					} else {
						self.scales[base_a + ch]
					}
				} else {
					self.scales[ch]
				};
				dst.set_scale(s);
			}
		}
	}
}

/// Representation of a scene/skeletal animation clip.
#[derive(Clone, Debug, PartialEq)]
pub enum AnimationClipData {
	/// Fast frame-major skeletal clip (OpenUSD `SkelAnimation`, motion capture, ML).
	DenseSkeletal(DenseSkeletalClip),
	/// Sparse multi-channel scene node animation (glTF 2.0 animations).
	NodeTracks(Vec<TransformTrack>),
}

/// Named animation clip attached to a scene or skeleton.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimationClip {
	/// Display name (e.g. `"MM_Dash_Forward"` or `"Walk"`).
	pub name: String,
	/// Native authored frame rate (frames per second, e.g. 30.0 or 24.0).
	pub frames_per_second: f32,
	/// Inclusive start frame index.
	pub start_frame: i32,
	/// Inclusive end frame index.
	pub end_frame: i32,
	/// Duration in seconds.
	pub duration_seconds: f32,
	/// Underlying clip payload.
	pub data: AnimationClipData,
}

impl AnimationClip {
	/// Wrap or clamp `time_seconds` according to `wrap_mode`.
	#[inline]
	pub fn wrap_time(&self, time_seconds: f32, wrap_mode: AnimWrapMode) -> f32 {
		let start_time = self.start_frame as f32 / self.frames_per_second.max(1.0);
		let duration = self.duration_seconds;
		if duration <= 1.0e-9 {
			return start_time;
		}
		match wrap_mode {
			AnimWrapMode::Clamp => time_seconds.clamp(start_time, start_time + duration),
			AnimWrapMode::Loop => {
				let rel = (time_seconds - start_time).rem_euclid(duration);
				start_time + rel
			}
		}
	}

	/// Evaluate this clip into `out_transforms` at `time_seconds`.
	///
	/// - For `DenseSkeletal`, `out_transforms` is indexed by skeleton joint index.
	/// - For `NodeTracks`, `out_transforms` is indexed by `Scene::nodes` index.
	pub fn sample_into(
		&self,
		time_seconds: f32,
		wrap_mode: AnimWrapMode,
		cursor: &mut ClipEvalCursor,
		out_transforms: &mut [Transform],
	) {
		let t = self.wrap_time(time_seconds, wrap_mode);
		match &self.data {
			AnimationClipData::DenseSkeletal(dense) => {
				dense.sample_into(t, cursor, out_transforms);
			}
			AnimationClipData::NodeTracks(tracks) => {
				if cursor.channel_cursors.len() != tracks.len() {
					cursor.channel_cursors.resize(tracks.len(), [0; 3]);
				}
				for (track, cursors) in tracks.iter().zip(&mut cursor.channel_cursors) {
					let Some(dst) = out_transforms.get_mut(track.target_index) else {
						continue;
					};
					if let Some(ref tr) = track.translation {
						dst.set_position(tr.sample(t, &mut cursors[0]));
					}
					if let Some(ref rot) = track.rotation {
						dst.set_rotation(rot.sample(t, &mut cursors[1]));
					}
					if let Some(ref sc) = track.scale {
						dst.set_scale(sc.sample(t, &mut cursors[2]));
					}
				}
			}
		}
	}

	/// Collect sorted unique keyframe frame numbers for Timeline ruler markers.
	pub fn keyframe_frames(&self) -> Vec<i32> {
		let fps = f64::from(self.frames_per_second.max(1.0));
		let mut frames = Vec::new();
		match &self.data {
			AnimationClipData::DenseSkeletal(dense) => {
				frames.reserve(dense.frame_times.len());
				for &t in &dense.frame_times {
					frames.push((f64::from(t) * fps).round() as i32);
				}
			}
			AnimationClipData::NodeTracks(tracks) => {
				for track in tracks {
					if let Some(ref tr) = track.translation {
						frames.extend(
							tr.times
								.iter()
								.map(|&t| (f64::from(t) * fps).round() as i32),
						);
					}
					if let Some(ref rot) = track.rotation {
						frames.extend(
							rot
								.times
								.iter()
								.map(|&t| (f64::from(t) * fps).round() as i32),
						);
					}
					if let Some(ref sc) = track.scale {
						frames.extend(
							sc.times
								.iter()
								.map(|&t| (f64::from(t) * fps).round() as i32),
						);
					}
				}
			}
		}
		frames.sort_unstable();
		frames.dedup();
		frames
	}
}
