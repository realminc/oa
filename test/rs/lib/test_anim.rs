//! Animation value and operation contracts.
//!
//! Port of `oacpp/test/cpp/animation/testAnimation.cpp`. The donor's
//! death-test assertions on contract-abort setters become `Result` error
//! assertions under the Rust API.

#[path = "anim/test_anim.rs"]
mod anim;

#[path = "anim/test_playback.rs"]
mod playback;

#[path = "anim/test_skeleton.rs"]
mod skeleton;
