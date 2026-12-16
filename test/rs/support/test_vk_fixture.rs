/// `oa` binary fixture shim: the app unit tests attach this module as
/// `crate::test_vk_fixture` so the shared Vulkan test macros and the
/// serialization lock resolve inside the binary's own test build, where
/// the harness-crate attachment does not exist.
#[path = "test_vk.rs"]
mod inner;

pub(crate) use inner::vk_test_serial;
