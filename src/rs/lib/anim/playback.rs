//! Maya-style animation timeline and playback transport state.
//!
//! Tracks total animation extent (`anim_start..=anim_end`), active playback
//! loop range (`playback_start..=playback_end`), continuous fractional frame
//! clock for smooth high-refresh sub-frame interpolation, speed multiplier,
//! and loop mode.

use crate::core::AnimationClip;

/// Playback wrap policy when advancing past `playback_end` or `playback_start`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlaybackLoopMode {
	/// Wrap seamlessly back to `playback_start`.
	#[default]
	Loop,
	/// Clamp at `playback_end` and pause.
	Once,
	/// Reverse direction at each end of the playback range.
	PingPong,
}

impl PlaybackLoopMode {
	/// Cycle to the next loop mode.
	pub const fn next(self) -> Self {
		match self {
			Self::Loop => Self::Once,
			Self::Once => Self::PingPong,
			Self::PingPong => Self::Loop,
		}
	}

	/// Short UI label.
	pub const fn label(self) -> &'static str {
		match self {
			Self::Loop => "Loop",
			Self::Once => "Once",
			Self::PingPong => "Ping-Pong",
		}
	}
}

/// Interactive playback state for a timeline / viewer / editor session.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaybackState {
	/// Total inclusive timeline start frame.
	anim_start: i32,
	/// Total inclusive timeline end frame.
	anim_end: i32,
	/// Active inclusive playback range start frame.
	playback_start: i32,
	/// Active inclusive playback range end frame.
	playback_end: i32,
	/// Continuous current frame position (enables silky 60/120+ FPS sub-frame interpolation).
	current_frame: f64,
	/// Playback frame rate (frames per second).
	fps: f32,
	/// Playback speed multiplier (e.g. `0.25`, `0.5`, `1.0`, `2.0`).
	speed: f32,
	/// Whether the transport is actively advancing.
	playing: bool,
	/// Direction sign (`+1.0` forward, `-1.0` reverse for ping-pong).
	direction: f64,
	/// Loop behavior at range boundaries.
	loop_mode: PlaybackLoopMode,
	/// When true, evaluate snapped to whole frames; when false, interpolate smoothly between frames.
	snap_to_frames: bool,
	/// Index of the active animation clip.
	active_clip: usize,
}

impl Default for PlaybackState {
	fn default() -> Self {
		Self {
			anim_start: 0,
			anim_end: 120,
			playback_start: 0,
			playback_end: 120,
			current_frame: 0.0,
			fps: 30.0,
			speed: 1.0,
			playing: false,
			direction: 1.0,
			loop_mode: PlaybackLoopMode::Loop,
			snap_to_frames: true,
			active_clip: 0,
		}
	}
}

impl PlaybackState {
	/// Idle transport spanning frames `0..=120` at 30 FPS.
	#[inline]
	#[must_use]
	pub fn new() -> Self {
		Self::default()
	}

	/// Configure timeline bounds and FPS from an [`AnimationClip`].
	pub fn configure_from_clip(&mut self, clip_index: usize, clip: &AnimationClip) {
		self.configure_from_clips(clip_index, &[clip]);
	}

	/// Configure timeline bounds and FPS from a primary clip plus any concurrently
	/// playing scene clips, spanning the union of their frame ranges at the primary FPS.
	pub fn configure_from_clips(&mut self, primary_index: usize, clips: &[&AnimationClip]) {
		let Some(primary) = clips.first().copied() else {
			return;
		};
		self.active_clip = primary_index;
		let fps = if primary.frames_per_second.is_finite() && primary.frames_per_second > 0.0 {
			primary.frames_per_second
		} else {
			30.0
		};
		self.fps = fps;
		let mut min_start = primary.start_frame;
		let mut max_end = primary.end_frame.max(primary.start_frame);
		for clip in &clips[1..] {
			let clip_fps = if clip.frames_per_second.is_finite() && clip.frames_per_second > 0.0 {
				clip.frames_per_second
			} else {
				fps
			};
			let scale = fps / clip_fps;
			let s = (clip.start_frame as f32 * scale).floor() as i32;
			let e = (clip.end_frame.max(clip.start_frame) as f32 * scale).ceil() as i32;
			min_start = min_start.min(s);
			max_end = max_end.max(e);
		}
		self.anim_start = min_start;
		self.anim_end = max_end.max(min_start);
		self.playback_start = self.anim_start;
		self.playback_end = self.anim_end;
		self.current_frame = f64::from(self.playback_start);
		self.direction = 1.0;
	}

	fn clamp_ranges(&mut self) {
		if self.anim_end < self.anim_start {
			self.anim_end = self.anim_start;
		}
		self.playback_start = self.playback_start.clamp(self.anim_start, self.anim_end);
		self.playback_end = self.playback_end.clamp(self.playback_start, self.anim_end);
		self.current_frame = self
			.current_frame
			.clamp(f64::from(self.anim_start), f64::from(self.anim_end));
	}

	pub const fn anim_start(&self) -> i32 {
		self.anim_start
	}

	pub const fn anim_end(&self) -> i32 {
		self.anim_end
	}

	pub const fn playback_start(&self) -> i32 {
		self.playback_start
	}

	pub const fn playback_end(&self) -> i32 {
		self.playback_end
	}

	pub const fn fps(&self) -> f32 {
		self.fps
	}

	pub const fn speed(&self) -> f32 {
		self.speed
	}

	pub const fn is_playing(&self) -> bool {
		self.playing
	}

	pub const fn loop_mode(&self) -> PlaybackLoopMode {
		self.loop_mode
	}

	pub const fn snap_to_frames(&self) -> bool {
		self.snap_to_frames
	}

	pub const fn active_clip(&self) -> usize {
		self.active_clip
	}

	/// Current continuous frame position.
	pub const fn current_frame_f64(&self) -> f64 {
		self.current_frame
	}

	/// Current rounded integer frame index.
	pub fn current_frame(&self) -> i32 {
		self.current_frame.round() as i32
	}

	/// Evaluation time in seconds (respecting `snap_to_frames`).
	pub fn evaluation_time_seconds(&self) -> f32 {
		let frame = if self.snap_to_frames {
			self.current_frame.round()
		} else {
			self.current_frame
		};
		(frame / f64::from(self.fps.max(1.0))) as f32
	}

	/// Total duration of the active playback range in seconds.
	pub fn playback_duration_seconds(&self) -> f64 {
		f64::from((self.playback_end - self.playback_start).max(0)) / f64::from(self.fps.max(1.0))
	}

	pub fn set_anim_start(&mut self, start: i32) {
		self.anim_start = start;
		if self.anim_end < self.anim_start {
			self.anim_end = self.anim_start;
		}
		self.clamp_ranges();
	}

	pub fn set_anim_end(&mut self, end: i32) {
		self.anim_end = end.max(self.anim_start);
		self.clamp_ranges();
	}

	pub fn set_playback_start(&mut self, start: i32) {
		self.playback_start = start.clamp(self.anim_start, self.playback_end);
		self.clamp_ranges();
	}

	pub fn set_playback_end(&mut self, end: i32) {
		self.playback_end = end.clamp(self.playback_start, self.anim_end);
		self.clamp_ranges();
	}

	pub fn set_playback_range(&mut self, start: i32, end: i32) {
		let lo = start.clamp(self.anim_start, self.anim_end);
		let hi = end.clamp(lo, self.anim_end);
		self.playback_start = lo;
		self.playback_end = hi;
	}

	pub fn reset_playback_range(&mut self) {
		self.playback_start = self.anim_start;
		self.playback_end = self.anim_end;
	}

	pub fn set_frame(&mut self, frame: f64) {
		if frame.is_finite() {
			self.current_frame = frame.clamp(f64::from(self.anim_start), f64::from(self.anim_end));
		}
	}

	pub fn set_fps(&mut self, fps: f32) {
		if fps.is_finite() && fps > 0.0 {
			self.fps = fps.clamp(1.0, 240.0);
		}
	}

	pub fn set_speed(&mut self, speed: f32) {
		if speed.is_finite() && speed > 0.0 {
			self.speed = speed.clamp(0.05, 8.0);
		}
	}

	pub fn set_playing(&mut self, playing: bool) {
		if playing
			&& !self.playing
			&& self.loop_mode == PlaybackLoopMode::Once
			&& self.current_frame >= f64::from(self.playback_end) - 1.0e-4
		{
			self.current_frame = f64::from(self.playback_start);
		}
		self.playing = playing;
	}

	pub fn toggle_play(&mut self) {
		self.set_playing(!self.playing);
	}

	pub fn set_loop_mode(&mut self, mode: PlaybackLoopMode) {
		self.loop_mode = mode;
		if mode != PlaybackLoopMode::PingPong {
			self.direction = 1.0;
		}
	}

	pub fn set_snap_to_frames(&mut self, snap: bool) {
		self.snap_to_frames = snap;
	}

	pub fn jump_to_start(&mut self) {
		self.current_frame = f64::from(self.playback_start);
		self.direction = 1.0;
	}

	pub fn jump_to_end(&mut self) {
		self.current_frame = f64::from(self.playback_end);
		self.direction = 1.0;
	}

	pub fn step_forward(&mut self) {
		self.playing = false;
		let next = self.current_frame.floor() + 1.0;
		self.current_frame = if next > f64::from(self.playback_end) {
			f64::from(self.playback_start)
		} else {
			next.clamp(f64::from(self.anim_start), f64::from(self.anim_end))
		};
	}

	pub fn step_backward(&mut self) {
		self.playing = false;
		let prev = self.current_frame.ceil() - 1.0;
		self.current_frame = if prev < f64::from(self.playback_start) {
			f64::from(self.playback_end)
		} else {
			prev.clamp(f64::from(self.anim_start), f64::from(self.anim_end))
		};
	}

	/// Advance playback by `dt_seconds`. Returns `true` if the evaluated frame moved.
	pub fn step(&mut self, dt_seconds: f64) -> bool {
		if !self.playing || !dt_seconds.is_finite() || dt_seconds <= 0.0 {
			return false;
		}
		let lo = f64::from(self.playback_start);
		let hi = f64::from(self.playback_end);
		let span = hi - lo;
		if span <= 0.0 {
			let changed = (self.current_frame - lo).abs() > 1.0e-6;
			self.current_frame = lo;
			return changed;
		}

		// Clamp giant frame hitches so playback doesn't skip wildly on window drag.
		let dt = dt_seconds.min(0.1);
		let delta_frames = dt * f64::from(self.fps) * f64::from(self.speed) * self.direction;
		let prev = self.current_frame;
		let mut next = self.current_frame + delta_frames;

		match self.loop_mode {
			PlaybackLoopMode::Loop => {
				if next > hi || next < lo {
					next = lo + (next - lo).rem_euclid(span);
				}
			}
			PlaybackLoopMode::Once => {
				if next >= hi {
					next = hi;
					self.playing = false;
				} else if next < lo {
					next = lo;
				}
			}
			PlaybackLoopMode::PingPong => {
				if next >= hi {
					let overshoot = (next - hi).min(span);
					next = hi - overshoot;
					self.direction = -1.0;
				} else if next <= lo {
					let overshoot = (lo - next).min(span);
					next = lo + overshoot;
					self.direction = 1.0;
				}
			}
		}

		self.current_frame = next.clamp(lo, hi);
		(self.current_frame - prev).abs() > 1.0e-9
	}
}
