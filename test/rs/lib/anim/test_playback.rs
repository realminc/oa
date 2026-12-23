//! Maya-style playback transport contracts.

use oa::anim::{PlaybackLoopMode, PlaybackState};

#[test]
fn playback_state_maya_dual_range_loop_once_pingpong_and_snap() {
	let mut pb = PlaybackState::new();
	pb.set_anim_start(10);
	pb.set_anim_end(100);
	pb.set_playback_range(20, 40);
	pb.set_fps(20.0);
	pb.set_frame(20.0);
	assert_eq!(pb.anim_start(), 10);
	assert_eq!(pb.anim_end(), 100);
	assert_eq!(pb.playback_start(), 20);
	assert_eq!(pb.playback_end(), 40);

	// Loop wrap: advance 25 frames (25 steps of 0.05s @ 20fps = 1.25s) from 20 -> wraps to 25.
	pb.set_playing(true);
	pb.set_loop_mode(PlaybackLoopMode::Loop);
	for _ in 0..25 {
		assert!(pb.step(0.05));
	}
	assert!((pb.current_frame_f64() - 25.0).abs() < 1e-4);

	// Once mode: stops and clamps at playback_end.
	pb.set_loop_mode(PlaybackLoopMode::Once);
	pb.set_frame(38.0);
	pb.set_playing(true);
	for _ in 0..5 {
		pb.step(0.05);
	}
	assert_eq!(pb.current_frame(), 40);
	assert!(!pb.is_playing());

	// PingPong mode: bounces back cleanly inside playback_start..=playback_end.
	pb.set_loop_mode(PlaybackLoopMode::PingPong);
	pb.set_frame(38.0);
	pb.set_playing(true);
	for _ in 0..5 {
		assert!(pb.step(0.05)); // +5 frames -> 43 -> bounces to 37
	}
	assert!((pb.current_frame_f64() - 37.0).abs() < 1e-4);

	// Snap vs smooth evaluation time.
	pb.set_frame(20.6);
	pb.set_snap_to_frames(false);
	let smooth_t = pb.evaluation_time_seconds();
	pb.set_snap_to_frames(true);
	let snapped_t = pb.evaluation_time_seconds();
	assert!((smooth_t - 20.6 / 20.0).abs() < 1e-5);
	assert!((snapped_t - 21.0 / 20.0).abs() < 1e-5);

	// Reset playback range restores full animation extent.
	pb.reset_playback_range();
	assert_eq!(pb.playback_start(), 10);
	assert_eq!(pb.playback_end(), 100);
}
