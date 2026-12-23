//! Packed buffer-backed texture values and explicit host boundaries.

use std::{
	path::Path,
	rc::Rc,
	sync::atomic::{AtomicU64, Ordering},
};

/// Raw Vulkan image and view info returned by [`Texture::render_target_image`].
type RenderTargetImageInfo = (vk::Image, vk::ImageView, u32, u32, Rc<dyn std::any::Any>);

#[derive(Clone, Copy)]
pub(super) struct RenderTargetLease {
	pub(super) slot: usize,
	pub(super) generation: u64,
}

use crate::{Color, DType, Error, Image, ImageFormat, ImageLayout, Matrix, Result, Runtime};

/// Internal backing for a `Texture` value.
#[derive(Clone)]
enum TextureBacking {
	/// Device-local Vulkan image backing without a duplicate `Matrix` SSBO copy.
	/// Host readback uses an explicit on-demand level-0 GPU→host transfer.
	ImageBacked {
		runtime: crate::runtime::RuntimeHandle,
		native: Rc<crate::runtime::NativeRgbaImage>,
	},
	/// Render-target-backed: a non-owning view of an already-allocated native
	/// color image (R8G8B8A8_UNORM, SHADER_READ_ONLY after draw).
	/// Readback is not available through this backing; use the owning
	/// `RenderFrame::consume_readback` instead.
	RenderTarget {
		runtime: crate::runtime::RuntimeHandle,
		owner: Rc<std::cell::RefCell<super::renderer::RendererState>>,
		lease: RenderTargetLease,
		image: vk::Image,
		view: vk::ImageView,
		width: u32,
		height: u32,
	},
}

/// Stable semantic identity for one texture value.
///
/// Assigned once at creation, never reused.  Used for semantic-graph lineage
/// tracking in the same way `ImageSemantic` and `MatrixSemantic` track Image and
/// Matrix values.
#[derive(Clone)]
pub(crate) struct TextureSemantic {
	pub(crate) id: u64,
}

impl TextureSemantic {
	fn new() -> crate::Result<Self> {
		Ok(Self {
			id: next_texture_value_id()?,
		})
	}
}

/// Packed RGBA8 texture value reusable by Render, Presenter, Image, and UI.
///
/// Two backings are currently admitted:
/// - **Buffer-backed**: uploaded from host bytes or a Matrix; supports `read_rgba8`.
/// - **Render-target-backed**: a non-owning alias of a `Renderer` slot's color
///   image; valid only while the originating `RenderFrame` is live.
///   Readback uses `RenderFrame::consume_readback`, not `read_rgba8`.
#[derive(Clone)]
pub struct Texture {
	backing: TextureBacking,
	semantic: Rc<TextureSemantic>,
}

impl Texture {
	/// Return the stable semantic identity for this texture value.
	///
	/// Used for semantic-graph lineage tracking and future UI/plot value
	/// identity checks.
	#[allow(dead_code)]
	pub(crate) fn value_id(&self) -> u64 {
		self.semantic.id
	}

	pub(crate) fn runtime(&self) -> &crate::runtime::RuntimeHandle {
		match &self.backing {
			TextureBacking::ImageBacked { runtime, .. } => runtime,
			TextureBacking::RenderTarget { runtime, .. } => runtime,
		}
	}

	/// Return the texture width.
	pub fn width(&self) -> usize {
		match &self.backing {
			TextureBacking::ImageBacked { native, .. } => native.width() as usize,
			TextureBacking::RenderTarget { width, .. } => *width as usize,
		}
	}

	/// Return the texture height.
	pub fn height(&self) -> usize {
		match &self.backing {
			TextureBacking::ImageBacked { native, .. } => native.height() as usize,
			TextureBacking::RenderTarget { height, .. } => *height as usize,
		}
	}

	/// Return the packed byte dtype (always `U8` for RGBA8 textures).
	pub fn dtype(&self) -> DType {
		match &self.backing {
			TextureBacking::ImageBacked { .. } | TextureBacking::RenderTarget { .. } => DType::U8,
		}
	}

	/// Read packed row-major RGBA8 pixels to host memory.
	///
	/// Only available for image-backed textures. Render-target-backed textures
	/// must use `RenderFrame::consume_readback` instead.
	///
	/// # Errors
	///
	/// Returns an error when submission, completion, mapping, or cache
	/// invalidation fails, or when called on a render-target-backed Texture.
	pub fn read_rgba8(&self) -> Result<Vec<u8>> {
		match &self.backing {
			TextureBacking::ImageBacked { runtime, native } => {
				if native.is_compressed() {
					return Err(Error::invalid_argument(
						"render::Texture::read_rgba8 is not available for GPU block-compressed textures",
					));
				}
				runtime.readback_native_rgba_level_zero(native)
			}
			TextureBacking::RenderTarget { .. } => Err(Error::failed_precondition(
				"render::Texture::read_rgba8 is not available for render-target-backed textures; \
				 use RenderFrame::consume_readback",
			)),
		}
	}

	pub(crate) fn native(&self) -> Option<Rc<crate::runtime::NativeRgbaImage>> {
		match &self.backing {
			TextureBacking::ImageBacked { native, .. } => Some(native.clone()),
			TextureBacking::RenderTarget { .. } => None,
		}
	}

	pub(crate) const fn is_render_target(&self) -> bool {
		matches!(self.backing, TextureBacking::RenderTarget { .. })
	}

	pub(crate) fn mark_consumed(&self, event: &crate::Event) -> Result<()> {
		match &self.backing {
			TextureBacking::RenderTarget {
				runtime,
				owner,
				lease,
				..
			} => {
				if !runtime.owns_event(event) {
					return Err(Error::invalid_argument(
						"render target consumer event belongs to another Runtime",
					));
				}
				owner
					.borrow_mut()
					.mark_texture_consumed(lease.slot, lease.generation, event)
			}
			TextureBacking::ImageBacked { .. } => Err(Error::failed_precondition(
				"consumer completion applies only to render-target-backed textures",
			)),
		}
	}

	/// Return the raw Vulkan image and view for render-target-backed presentation.
	pub(crate) fn render_target_image(&self) -> Option<RenderTargetImageInfo> {
		match &self.backing {
			TextureBacking::RenderTarget {
				owner,
				image,
				view,
				width,
				height,
				..
			} => Some((*image, *view, *width, *height, owner.clone())),
			TextureBacking::ImageBacked { .. } => None,
		}
	}

	pub(crate) fn lease_weak(&self) -> std::rc::Weak<TextureSemantic> {
		Rc::downgrade(&self.semantic)
	}

	pub(crate) fn lease_strong_count(&self) -> usize {
		Rc::strong_count(&self.semantic)
	}
}

/// Upload one exact packed row-major RGBA8 host image as a Texture.
///
/// # Errors
///
/// Returns an error for zero or overflowing dimensions, a mismatched byte
/// count, exhausted semantic identity, or device allocation/upload failure.
///
/// This variant uploads on this thread's default runtime. An runtime
/// initialization failure is returned before the upload starts.
pub fn texture_from_rgba8(rgba: &[u8], width: usize, height: usize) -> Result<Texture> {
	texture_from_rgba8_on(&Runtime::current()?, rgba, width, height)
}

/// Upload one exact packed row-major RGBA8 host image as a Texture on a
/// particular runtime.
///
/// # Errors
///
/// Returns the same errors as [`texture_from_rgba8`].
pub fn texture_from_rgba8_on(
	runtime: &Runtime,
	rgba: &[u8],
	width: usize,
	height: usize,
) -> Result<Texture> {
	if width == 0 || height == 0 {
		return Err(Error::invalid_argument(
			"render::texture_from_rgba8 dimensions must be non-zero",
		));
	}
	let expected = width
		.checked_mul(height)
		.and_then(|pixels| pixels.checked_mul(4))
		.ok_or_else(|| Error::out_of_range("texture byte count overflows usize"))?;
	if rgba.len() != expected {
		return Err(Error::invalid_argument(
			"render::texture_from_rgba8 requires exactly width * height * 4 bytes",
		));
	}
	let w32 =
		u32::try_from(width).map_err(|_| Error::out_of_range("texture width exceeds Vulkan limits"))?;
	let h32 = u32::try_from(height)
		.map_err(|_| Error::out_of_range("texture height exceeds Vulkan limits"))?;
	let handle = runtime.handle();
	let native = handle.upload_native_rgba_bytes(rgba, w32, h32, false)?;
	texture_from_native(handle, native)
}

/// Convert one packed RGBA8 HWC image into an independent Texture value.
///
/// The operation retains the texture/image semantic distinction and performs a
/// device-side deep copy. Other image layouts, channel orders, and scalar
/// representations require an explicit image conversion before this boundary.
///
/// # Errors
///
/// Returns an error unless `image` is an unbatched U8 HWC RGBA image or its
/// device copy cannot be recorded.
pub fn texture_from_image(image: &Image) -> Result<Texture> {
	if image.layout() != ImageLayout::Hwc
		|| image.format() != ImageFormat::Rgba
		|| image.dtype() != DType::U8
	{
		return Err(Error::invalid_argument(
			"render::texture_from_image requires an HWC RGBA U8 image",
		));
	}
	let matrix = image.as_matrix();
	let width = matrix.shape()[1];
	let height = matrix.shape()[0];
	let w32 =
		u32::try_from(width).map_err(|_| Error::out_of_range("texture width exceeds Vulkan limits"))?;
	let h32 = u32::try_from(height)
		.map_err(|_| Error::out_of_range("texture height exceeds Vulkan limits"))?;
	let handle = matrix.runtime().clone();
	let native = handle.upload_native_rgba_image(matrix.storage(), w32, h32, false)?;
	texture_from_native(handle, native)
}

/// Decode a still-image file directly into a packed RGBA8 Texture.
///
/// This host codec boundary uploads the decoded pixels once, without converting
/// through normalized planar FP32 Image storage or reading device pixels back.
/// Donor composition: `oa/ui/viewer.cpp::openImage`, `FnImage::decodeFile` and
/// `FnTexture::fromImage`; adapted to Rust's device-resident Image distinction.
///
/// # Errors
///
/// Returns an error for inaccessible, unsupported or malformed media, or failed
/// checked texture allocation/upload.
///
/// This variant uploads on this thread's default runtime. An runtime
/// initialization failure is returned before decoding starts.
pub fn texture_from_file(path: impl AsRef<Path>) -> Result<Texture> {
	let path = path.as_ref();
	texture_from_file_on(&Runtime::current()?, path)
}
/// Decode a still-image file directly into a packed RGBA8 Texture on a
/// particular runtime.
///
/// # Errors
///
/// Returns the same errors as [`texture_from_file`].
pub fn texture_from_file_on(runtime: &Runtime, path: impl AsRef<Path>) -> Result<Texture> {
	let decoded = image_codec::ImageReader::open(path)
		.map_err(|source| Error::io("texture image file open", source))?
		.with_guessed_format()
		.map_err(|source| Error::io("texture image format probe", source))?
		.decode()
		.map_err(|source| Error::backend_failure("image", "texture decode", source))?
		.to_rgba8();
	texture_from_rgba8_on(
		runtime,
		decoded.as_raw(),
		decoded.width() as usize,
		decoded.height() as usize,
	)
}

/// Deep-copy a packed Texture into independent device storage.
///
/// This is the currently admitted whole-surface `FnTexture::blit` equivalent.
/// Rectangle and scaled blits remain unavailable because the C++ donor also
/// rejects them rather than silently selecting different sampling semantics.
///
/// # Errors
///
/// Returns an error when the device copy cannot be recorded.
pub fn blit(texture: &Texture) -> Result<Texture> {
	let (runtime, native) = match &texture.backing {
		TextureBacking::ImageBacked { runtime, native } => {
			(runtime.clone(), runtime.copy_native_rgba_image(native)?)
		}
		TextureBacking::RenderTarget { .. } => {
			return Err(Error::failed_precondition(
				"render::blit is not available for render-target-backed textures",
			));
		}
	};
	texture_from_native(runtime, native)
}

/// Return an independent packed Texture filled with one RGBA8 clear color.
///
/// The result has the source extent but does not alias source storage. This is
/// Rust's immutable-value spelling of the C++ donor's in-place clear.
///
/// # Errors
///
/// Returns an error for non-finite or out-of-range color components, exhausted
/// texture identity, or failed device allocation/upload.
pub fn clear(texture: &Texture, color: Color) -> Result<Texture> {
	let rgba = color.to_u32().to_be_bytes();
	let pixel_count = texture
		.width()
		.checked_mul(texture.height())
		.ok_or_else(|| Error::out_of_range("texture pixel count overflows usize"))?;
	let mut pixels = vec![
		0_u8;
		pixel_count.checked_mul(4).ok_or_else(|| {
			Error::out_of_range("texture clear byte count overflows usize")
		})?
	];
	for pixel in pixels.chunks_mut(4) {
		pixel.copy_from_slice(&rgba);
	}
	texture_from_rgba8_from_runtime(texture, &pixels)
}

fn texture_from_rgba8_from_runtime(texture: &Texture, rgba: &[u8]) -> Result<Texture> {
	let runtime = texture.runtime().clone();
	let w32 = u32::try_from(texture.width())
		.map_err(|_| Error::out_of_range("texture width exceeds Vulkan limits"))?;
	let h32 = u32::try_from(texture.height())
		.map_err(|_| Error::out_of_range("texture height exceeds Vulkan limits"))?;
	let native = runtime.upload_native_rgba_bytes(rgba, w32, h32, false)?;
	texture_from_native(runtime, native)
}

pub(crate) fn texture_from_matrix(data: Matrix, width: usize, height: usize) -> Result<Texture> {
	let w32 =
		u32::try_from(width).map_err(|_| Error::out_of_range("texture width exceeds Vulkan limits"))?;
	let h32 = u32::try_from(height)
		.map_err(|_| Error::out_of_range("texture height exceeds Vulkan limits"))?;
	let runtime = data.runtime().clone();
	let native = runtime.upload_native_rgba_image(data.storage(), w32, h32, false)?;
	drop(data);
	texture_from_native(runtime, native)
}

/// Upload a KTX2 block-compressed (`BC7`/`BC5`/`BC4`/`BC3`/`BC1`) or
/// pre-mipped `RGBA8` texture directly to GPU memory on the default runtime.
pub fn texture_from_ktx2(bytes: &[u8]) -> Result<Texture> {
	texture_from_ktx2_on(&Runtime::current()?, bytes)
}

/// Upload a KTX2 block-compressed or pre-mipped texture directly to GPU memory
/// on `runtime` without CPU RGBA8 decompression.
pub fn texture_from_ktx2_on(runtime: &Runtime, bytes: &[u8]) -> Result<Texture> {
	let parsed = super::Ktx2Image::parse(bytes)?;
	let mips: Vec<&[u8]> = parsed.mips.iter().map(Vec::as_slice).collect();
	let handle = runtime.handle();
	let native = handle.upload_native_compressed_mips(
		parsed.width,
		parsed.height,
		parsed.format.vk_format(),
		&mips,
	)?;
	texture_from_native(handle, native)
}

/// Load and directly upload a `.ktx2` file from disk onto `runtime`.
pub fn texture_from_ktx2_file_on(runtime: &Runtime, path: impl AsRef<Path>) -> Result<Texture> {
	let bytes =
		std::fs::read(path.as_ref()).map_err(|source| Error::io("KTX2 texture file read", source))?;
	texture_from_ktx2_on(runtime, &bytes)
}

pub(super) fn texture_from_native(
	runtime: crate::runtime::RuntimeHandle,
	native: Rc<crate::runtime::NativeRgbaImage>,
) -> Result<Texture> {
	let semantic = Rc::new(TextureSemantic::new()?);
	Ok(Texture {
		backing: TextureBacking::ImageBacked { runtime, native },
		semantic,
	})
}

/// Create a non-owning render-target-backed Texture alias.
///
/// The caller is responsible for ensuring the backing image remains live
/// (via the `RenderFrame`'s `Weak` reference to `RendererState`).
pub(super) fn texture_from_render_target(
	runtime: crate::runtime::RuntimeHandle,
	owner: Rc<std::cell::RefCell<super::renderer::RendererState>>,
	lease: RenderTargetLease,
	image: vk::Image,
	view: vk::ImageView,
	width: u32,
	height: u32,
) -> Texture {
	// Render-target textures are aliases; a fresh semantic id distinguishes
	// them from their backing image and from each other across frames.
	let semantic = TextureSemantic::new().unwrap_or(TextureSemantic { id: 0 });
	Texture {
		backing: TextureBacking::RenderTarget {
			runtime,
			owner,
			lease,
			image,
			view,
			width,
			height,
		},
		semantic: Rc::new(semantic),
	}
}

/// Monotonic texture value identity counter.
fn next_texture_value_id() -> crate::Result<u64> {
	static NEXT_TEXTURE_VALUE_ID: AtomicU64 = AtomicU64::new(1);
	let id = NEXT_TEXTURE_VALUE_ID.fetch_add(1, Ordering::Relaxed);
	if id == u64::MAX {
		return Err(crate::Error::resource_exhausted(
			"texture semantic value identity space is exhausted",
		));
	}
	Ok(id)
}

/// Read and save one packed RGBA8 Texture using its path extension.
///
/// Supported extensions are `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, and
/// `.tga`. This is an explicit blocking readback and filesystem boundary.
///
/// # Errors
///
/// Returns an error for unsupported paths, failed device observation, codec
/// failure, or filesystem failure.
pub fn save_texture_file(texture: &Texture, path: impl AsRef<Path>, quality: u32) -> Result<()> {
	let width = u32::try_from(texture.width())
		.map_err(|_| Error::out_of_range("texture width exceeds codec limits"))?;
	let height = u32::try_from(texture.height())
		.map_err(|_| Error::out_of_range("texture height exceeds codec limits"))?;
	let rgba = texture.read_rgba8()?;
	crate::image::save_rgba_file(&rgba, width, height, path, quality)
}
