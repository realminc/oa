use super::texture::{TEXTURE_INVALID, TextureFormat, TextureRect, TextureRef, TextureStatus};
use super::*;

const DISPLAY: Display = Display {
	origin: [0.0; 2],
	size: [320.0, 240.0],
	framebuffer_scale: [1.0; 2],
};
const CLIP: Rect = Rect {
	min: [0.0; 2],
	max: DISPLAY.size,
};

#[test]
fn texture_requests_match_donor_lifecycle() {
	let mut context = Context::new("Viewport");
	let unique = context.texture_create(TextureFormat::Rgba32, 64, 64);
	{
		let texture = context.textures_pending().next().unwrap();
		assert_eq!(texture.status, TextureStatus::WantCreate);
		assert_eq!(texture.tex_id, TEXTURE_INVALID);
		assert_eq!(texture.pixels().len(), 64 * 64 * 4);
	}

	// Queued updates during a pending create only grow the bounding rects;
	// the full upload covers them.
	context.texture_queue_upload(unique, [4, 4, 8, 8]);
	{
		let texture = context.textures_pending().next().unwrap();
		assert_eq!(texture.status, TextureStatus::WantCreate);
		assert_eq!(
			texture.update_rect,
			TextureRect {
				x: 4,
				y: 4,
				w: 8,
				h: 8,
			}
		);
		assert_eq!(
			texture.used,
			TextureRect {
				x: 0,
				y: 0,
				w: 12,
				h: 12,
			}
		);
		assert!(texture.updates.is_empty());
	}

	// Backend creates it; the next frame clears the stale update union.
	context.texture_ack(unique, TextureId(7), TextureStatus::Ok);
	assert_eq!(
		context.tex_ref_id(TextureRef::Texture(unique)),
		TextureId(7)
	);
	assert!(context.textures_pending().next().is_none());
	drop(context.frame(DISPLAY, CLIP));

	context.texture_queue_upload(unique, [10, 10, 4, 4]);
	context.texture_queue_upload(unique, [20, 4, 6, 8]);
	{
		let texture = context.textures_pending().next().unwrap();
		assert_eq!(texture.status, TextureStatus::WantUpdates);
		assert_eq!(texture.updates.len(), 2);
		assert_eq!(
			texture.update_rect,
			TextureRect {
				x: 10,
				y: 4,
				w: 16,
				h: 10,
			}
		);
		assert_eq!(
			texture.used,
			TextureRect {
				x: 0,
				y: 0,
				w: 26,
				h: 14,
			}
		);
	}

	// A scheduled destroy is honored next frame, then reported, then the
	// texture leaves the registry on the following frame.
	context.texture_ack(unique, TextureId(7), TextureStatus::Ok);
	context.texture_request_destroy(unique);
	drop(context.frame(DISPLAY, CLIP));
	{
		let texture = context.textures_pending().next().unwrap();
		assert_eq!(texture.status, TextureStatus::WantDestroy);
		assert_eq!(texture.unused_frames, 1);
	}
	context.texture_ack(unique, TEXTURE_INVALID, TextureStatus::Destroyed);
	drop(context.frame(DISPLAY, CLIP));
	assert_eq!(context.texture_status(unique), None);
}

#[test]
fn an_unscheduled_backend_destroy_requeues_creation() {
	let mut context = Context::new("Viewport");
	let unique = context.texture_create(TextureFormat::Alpha8, 16, 16);
	context.texture_ack(unique, TextureId(3), TextureStatus::Ok);
	context.texture_ack(unique, TEXTURE_INVALID, TextureStatus::Destroyed);
	let texture = context.textures_pending().next().unwrap();
	assert_eq!(texture.status, TextureStatus::WantCreate);
	assert_eq!(texture.tex_id, TEXTURE_INVALID);
}
