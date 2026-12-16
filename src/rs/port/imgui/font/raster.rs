//! Outline loading at the `ImGui_ImplStbTrueType_FontBakedLoadGlyph` seam in
//! Dear ImGui v1.93.1 `imgui_draw.cpp`. OA already uses ttf-parser through
//! rustybuzz. The Rust coverage rasterizer supplies unhinted outline rendering
//! without binding C++ or translating stb's separate parser and scan converter.

use ab_glyph_rasterizer::{Point, Rasterizer, point};
use rustybuzz::ttf_parser::{Face, OutlineBuilder};

use super::Rect;

pub(crate) struct OutlineFont<'a>(Face<'a>);

pub(crate) struct RasterGlyph {
	pub(crate) advance: f32,
	pub(crate) bounds: Rect,
	pub(crate) extent: [u32; 2],
	pub(crate) alpha: Vec<u8>,
}

impl<'a> OutlineFont<'a> {
	pub(crate) fn parse(bytes: &'a [u8]) -> Option<Self> {
		Face::parse(bytes, 0).ok().map(Self)
	}

	pub(crate) fn rasterize(
		&self,
		ch: char,
		size: f32,
		max_extent: u32,
	) -> Result<Option<RasterGlyph>, &'static str> {
		let face = &self.0;
		let Some(id) = face.glyph_index(ch) else {
			return Ok(None);
		};
		let scale = size / f32::from(face.units_per_em());
		let advance = f32::from(face.glyph_hor_advance(id).unwrap_or(0)) * scale;
		let Some(bbox) = face.glyph_bounding_box(id) else {
			return Ok(Some(RasterGlyph {
				advance,
				bounds: Rect::new([0.0; 2], [0.0; 2]),
				extent: [0; 2],
				alpha: Vec::new(),
			}));
		};
		let x = (f32::from(bbox.x_min) * scale).floor();
		let y = (-f32::from(bbox.y_max) * scale).floor();
		let right = (f32::from(bbox.x_max) * scale).ceil();
		let bottom = (-f32::from(bbox.y_min) * scale).ceil();
		let width = (right - x) as u32;
		let height = (bottom - y) as u32;
		if width.max(height) > max_extent {
			return Err("ImGui glyph exceeds the dynamic atlas extent");
		}
		let ascent = (f32::from(face.ascender()) * scale).ceil();
		let mut alpha = vec![0; width as usize * height as usize];
		if !alpha.is_empty() {
			let mut outline = Outline {
				raster: Rasterizer::new(width as usize, height as usize),
				origin: point(x, y),
				scale,
				start: Point::default(),
				pen: Point::default(),
			};
			face.outline_glyph(id, &mut outline);
			outline.raster.for_each_pixel(|index, coverage| {
				alpha[index] = (coverage.clamp(0.0, 1.0) * 255.0).round() as u8;
			});
		}
		Ok(Some(RasterGlyph {
			advance,
			bounds: Rect::new([x, ascent + y], [right, ascent + bottom]),
			extent: [width, height],
			alpha,
		}))
	}
}

struct Outline {
	raster: Rasterizer,
	origin: Point,
	scale: f32,
	start: Point,
	pen: Point,
}

impl Outline {
	fn transform(&self, x: f32, y: f32) -> Point {
		point(
			x * self.scale - self.origin.x,
			-y * self.scale - self.origin.y,
		)
	}
}

impl OutlineBuilder for Outline {
	fn move_to(&mut self, x: f32, y: f32) {
		self.pen = self.transform(x, y);
		self.start = self.pen;
	}

	fn line_to(&mut self, x: f32, y: f32) {
		let end = self.transform(x, y);
		self.raster.draw_line(self.pen, end);
		self.pen = end;
	}

	fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
		let control = self.transform(x1, y1);
		let end = self.transform(x, y);
		self.raster.draw_quad(self.pen, control, end);
		self.pen = end;
	}

	fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
		let first = self.transform(x1, y1);
		let second = self.transform(x2, y2);
		let end = self.transform(x, y);
		self.raster.draw_cubic(self.pen, first, second, end);
		self.pen = end;
	}

	fn close(&mut self) {
		self.raster.draw_line(self.pen, self.start);
		self.pen = self.start;
	}
}
