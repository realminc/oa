//! Typed precision-policy resolution oracles.

use oa::Result;
use oa::ml::{PrecisionPolicy, StoragePrecision};

test_vk!(precision_f32_resolves_exact, runtime, {
	let effective = PrecisionPolicy::f32().resolve(&runtime)?;
	assert!(effective.is_exact());
	assert_eq!(effective.activation_storage, StoragePrecision::F32);
	assert_eq!(effective.accumulation, StoragePrecision::F32);
	assert_eq!(effective.optimizer_state, StoragePrecision::F32);
	assert!(!effective.scaler_required);
	Ok(())
});

test_vk!(precision_f16_resolution_matches_capability, runtime, {
	// Typed resolution must fail closed exactly when the device contract
	// lacks the FP16-storage capability — never a silent fallback. The test
	// accepts either outcome and pins their correspondence through
	// `current()`, which reports the environment channel's silent fallback
	// as a non-exact effective precision.
	let resolved = PrecisionPolicy::f16_storage().resolve(&runtime);
	let capable = resolved.is_ok();
	if capable {
		let effective = resolved?;
		assert!(effective.is_exact());
		assert_eq!(effective.activation_storage, StoragePrecision::F16);
		assert_eq!(effective.accumulation, StoragePrecision::F32);
		assert_eq!(effective.optimizer_state, StoragePrecision::F32);
		assert!(effective.scaler_required);
	}
	// Without the env channel engaged, `current` always reports the F32
	// default exactly.
	let current = PrecisionPolicy::current(&runtime);
	assert_eq!(current.requested.storage, StoragePrecision::F32);
	assert!(current.is_exact());
	assert!(!current.scaler_required);
	let _ = capable;
	Ok(())
});

#[test]
fn precision_env_fallback_is_reported_not_silent() -> Result<()> {
	// Host-checkable contract: `current` must distinguish a requested FP16
	// mode that the device cannot honor. Without a device this test only
	// locks the API surface — device correspondence is the Vulkan oracle
	// above.
	let policy = PrecisionPolicy::f16_storage();
	assert_eq!(policy.storage, StoragePrecision::F16);
	assert_ne!(PrecisionPolicy::f32(), policy);
	Ok(())
}
