/// Process-wide serialization for mode-sensitive device tests.
///
/// `OA_FORCE_PRECISION` and similar overrides are process-global: a parallel
/// harness thread must not observe a torn mode mid-test. Every `test_vk!` and
/// `test_vk_slow!` body holds this lock for its duration.
static VK_TEST_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Acquire the Vulkan test serialization lock.
pub(crate) fn vk_test_serial() -> std::sync::MutexGuard<'static, ()> {
	VK_TEST_SERIAL
		.lock()
		.unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Define an explicitly requested Vulkan test with a fresh thread-affine runtime.
///
/// Rust's parallel test harness cannot share the current `!Send + !Sync`
/// runtime. Keeping construction here removes call-site boilerplate while
/// preserving per-test isolation and an explicit ignored-test requirement.
#[macro_export]
macro_rules! test_vk {
	($name:ident, $runtime:ident, $body:block) => {
		test_vk!(
			$name,
			$runtime,
			"requires an admitted Vulkan compute device",
			$body
		);
	};
	($name:ident, $runtime:ident, $requirement:literal, $body:block) => {
		#[test]
		#[ignore = $requirement]
		fn $name() -> oa::Result<()> {
			let _serial = $crate::test_vk_fixture::vk_test_serial();
			let selection = match std::env::var("OA_TEST_DEVICE_INDEX") {
				Ok(index) => oa::DeviceSelection::Index(
					index
						.parse()
						.expect("OA_TEST_DEVICE_INDEX must be a nonnegative integer"),
				),
				Err(std::env::VarError::NotPresent) => oa::DeviceSelection::Automatic,
				Err(_) => panic!("OA_TEST_DEVICE_INDEX must be Unicode"),
			};
			let $runtime = oa::Runtime::builder().devices(selection).build()?;
			oa::Runtime::set_default($runtime.clone());
			$body
		}
	};
}

/// Define a heavyweight Vulkan test that additionally requires `OA_TEST_SLOW`.
///
/// Corpus and multi-parameter PQC proofs compile several ~600 KiB SPIR-V
/// modules per fresh runtime; on weak drivers that means minutes of shader
/// compilation per test. These tests stay `#[ignore]`d like [`test_vk!`] and
/// early-return unless `OA_TEST_SLOW` names a truthy value, so a plain
/// `--ignored` run stays fast and `OA_TEST_SLOW=1` opts into the full battery.
#[allow(unused_macros)]
#[macro_export]
macro_rules! test_vk_slow {
	($name:ident, $runtime:ident, $body:block) => {
		test_vk_slow!(
			$name,
			$runtime,
			"requires OA_TEST_SLOW=1 and an admitted Vulkan compute device",
			$body
		);
	};
	($name:ident, $runtime:ident, $requirement:literal, $body:block) => {
		#[test]
		#[ignore = $requirement]
		fn $name() -> oa::Result<()> {
			if !oa::EnvFlag::is_set("OA_TEST_SLOW") {
				eprintln!(concat!(
					stringify!($name),
					": skipped (set OA_TEST_SLOW=1 to run)"
				));
				return Ok(());
			}
			let _serial = $crate::test_vk_fixture::vk_test_serial();
			let selection = match std::env::var("OA_TEST_DEVICE_INDEX") {
				Ok(index) => oa::DeviceSelection::Index(
					index
						.parse()
						.expect("OA_TEST_DEVICE_INDEX must be a nonnegative integer"),
				),
				Err(std::env::VarError::NotPresent) => oa::DeviceSelection::Automatic,
				Err(_) => panic!("OA_TEST_DEVICE_INDEX must be Unicode"),
			};
			let $runtime = oa::Runtime::builder().devices(selection).build()?;
			oa::Runtime::set_default($runtime.clone());
			$body
		}
	};
}
