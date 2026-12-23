//! Light descriptions.
//!
//! [`EnvironmentLight`] is the composite scene light. One type selects the
//! active source — [`PhysicalSkyLight`] (procedural sky with an analytic
//! sun), [`StudioSkyLight`] (three-point rig with hemisphere gradient), or
//! a loaded equirectangular HDR image — and every kind resolves to one
//! equirectangular dome texture that the lighting shaders sample.
//! `intensity`, `rotation_degrees`, and `blur` are sampling parameters
//! that travel in the scene-lights UBO and apply identically to baked
//! and loaded domes, so the dome image itself is never rebaked when they
//! change.

mod environment;

pub use environment::{EnvironmentLight, EnvironmentLightType, PhysicalSkyLight, StudioSkyLight};
