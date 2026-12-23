//! One uniform Catmull-Clark step over the polygon cage, before triangulation.

use std::{collections::HashMap, ops::Range};

use crate::{
	usd::{UsdLayer, UsdValue},
	vlm::Vec3,
};

use super::{Interp, Primvar2};

type EdgeKey = (usize, usize);

struct Edge {
	ends: EdgeKey,
	faces: [usize; 2],
	sharpness: f32,
}

#[derive(Default)]
struct Vertex {
	faces: Vec<usize>,
	edges: Vec<usize>,
	sharpness: f32,
}

pub(super) struct Subdivision<'a> {
	vertices: Vec<Vertex>,
	edges: Vec<Edge>,
	faces: Vec<Range<usize>>,
	source_indices: &'a [i32],
	corner_edges: Vec<usize>,
	pin_boundary_corners: bool,
	pub(super) counts: Vec<i32>,
	pub(super) indices: Vec<i32>,
	pub(super) children: Vec<Range<usize>>,
}

impl<'a> Subdivision<'a> {
	pub(super) fn build(
		layer: &UsdLayer,
		path: &str,
		point_count: usize,
		counts: &[i32],
		indices: &'a [i32],
	) -> Option<Self> {
		let field = |name| layer.attr_value(path, name).and_then(UsdValue::as_str);
		if field("subdivisionScheme").unwrap_or("catmullClark") != "catmullClark" {
			return None;
		}
		let pin_boundary_corners = match field("interpolateBoundary").unwrap_or("edgeAndCorner") {
			"edgeAndCorner" => true,
			"edgeOnly" => false,
			_ => return None,
		};
		let ints = |name| {
			layer
				.attr_value(path, name)
				.and_then(UsdValue::as_int_array)
				.unwrap_or_default()
		};
		let floats = |name| match layer.attr_value(path, name) {
			Some(UsdValue::FloatArray(values)) => values.as_slice(),
			_ => &[],
		};
		let mut holes = vec![false; counts.len()];
		for &face in ints("holeIndices") {
			*holes.get_mut(usize::try_from(face).ok()?)? = true;
		}
		let mut faces = Vec::with_capacity(counts.len());
		let mut end: usize = 0;
		for (&count, hole) in counts.iter().zip(holes) {
			let start = end;
			end = end.checked_add(usize::try_from(count).ok()?)?;
			if end > indices.len() {
				return None;
			}
			faces.push(if hole || count < 3 {
				start..start
			} else {
				start..end
			});
		}
		let mut vertices: Vec<Vertex> = (0..point_count).map(|_| Vertex::default()).collect();
		let mut edges: Vec<Edge> = Vec::new();
		let mut edge_slots: HashMap<EdgeKey, usize> = HashMap::new();
		let mut corner_edges = vec![0; end];
		for (fi, face) in faces.iter().enumerate() {
			for (c, next) in face.clone().zip(face.clone().cycle().skip(1)) {
				let a = point(indices[c], point_count)?;
				let b = point(indices[next], point_count)?;
				if a == b || vertices[a].faces.last() == Some(&fi) {
					return None;
				}
				vertices[a].faces.push(fi);
				let key = edge_key(a, b);
				let slot = *edge_slots.entry(key).or_insert(edges.len());
				if slot == edges.len() {
					edges.push(Edge {
						ends: key,
						faces: [fi, usize::MAX],
						sharpness: 0.0,
					});
					vertices[a].edges.push(slot);
					vertices[b].edges.push(slot);
				} else if edges[slot].faces[1] != usize::MAX {
					return None;
				} else {
					edges[slot].faces[1] = fi;
				}
				corner_edges[c] = slot;
			}
		}
		let corners = ints("cornerIndices");
		let sharp_corners = floats("cornerSharpnesses");
		if corners.len() != sharp_corners.len() {
			return None;
		}
		for (&vertex, &sharpness) in corners.iter().zip(sharp_corners) {
			vertices[point(vertex, point_count)?].sharpness = sharpness.max(0.0);
		}
		let lengths = ints("creaseLengths");
		let sharp_edges = floats("creaseSharpnesses");
		let crease_points = ints("creaseIndices");
		let per_crease = lengths.len() == sharp_edges.len();
		let mut point_start: usize = 0;
		let mut edge_start = 0;
		for (crease, &length) in lengths.iter().enumerate() {
			let count = usize::try_from(length).ok().filter(|&n| n >= 2)?;
			let chain = crease_points.get(point_start..point_start.checked_add(count)?)?;
			for (offset, pair) in chain.windows(2).enumerate() {
				let key = edge_key(point(pair[0], point_count)?, point(pair[1], point_count)?);
				let sharpness = *sharp_edges.get(if per_crease {
					crease
				} else {
					edge_start + offset
				})?;
				if let Some(&slot) = edge_slots.get(&key) {
					edges[slot].sharpness = edges[slot].sharpness.max(sharpness);
				}
			}
			point_start += count;
			edge_start += count - 1;
		}
		for edge in &mut edges {
			if edge.faces[1] == usize::MAX {
				edge.sharpness = f32::INFINITY;
			}
		}
		let mut quads = Vec::new();
		let mut children = Vec::with_capacity(faces.len());
		let face_base = point_count + edges.len();
		for (fi, face) in faces.iter().enumerate() {
			let start = quads.len() / 4;
			for c in face.clone() {
				let prev = if c == face.start { face.end - 1 } else { c - 1 };
				quads.extend([
					indices[c],
					(point_count + corner_edges[c]) as i32,
					(face_base + fi) as i32,
					(point_count + corner_edges[prev]) as i32,
				]);
			}
			children.push(start..quads.len() / 4);
		}
		Some(Self {
			vertices,
			edges,
			faces,
			source_indices: indices,
			corner_edges,
			pin_boundary_corners,
			counts: vec![4; quads.len() / 4],
			indices: quads,
			children,
		})
	}

	pub(super) fn interpolate<const N: usize>(
		&self,
		get: impl Fn(usize) -> [f32; N],
		linear: bool,
	) -> Vec<[f32; N]> {
		let face_points: Vec<_> = self
			.faces
			.iter()
			.map(|face| {
				if face.is_empty() {
					// The placeholder has no child quads. Keep it inside the cage bounds.
					get(0)
				} else {
					average(
						face
							.clone()
							.map(|corner| get(self.source_indices[corner] as usize)),
					)
				}
			})
			.collect();
		let mut out = Vec::with_capacity(self.vertices.len() + self.edges.len() + self.faces.len());
		for (i, vertex) in self.vertices.iter().enumerate() {
			let p = get(i);
			let n = vertex.edges.len();
			if linear
				|| n < 2
				|| vertex.faces.is_empty()
				|| (self.pin_boundary_corners && vertex.faces.len() == 1)
			{
				out.push(p);
				continue;
			}
			let other = |edge: &Edge| {
				get(if edge.ends.0 == i {
					edge.ends.1
				} else {
					edge.ends.0
				})
			};
			let face_avg = average(vertex.faces.iter().map(|&fi| face_points[fi]));
			let neighbor_avg = average(vertex.edges.iter().map(|&ei| other(&self.edges[ei])));
			let nf = n as f32;
			let smooth =
				std::array::from_fn(|c| (face_avg[c] + neighbor_avg[c] + (nf - 2.0) * p[c]) / nf);
			let mask = |threshold| {
				if vertex.sharpness > threshold {
					return (p, 3);
				}
				let mut sharp = vertex.edges.iter().filter_map(|&ei| {
					let edge = &self.edges[ei];
					(edge.sharpness > threshold).then_some(edge)
				});
				match (sharp.next(), sharp.next(), sharp.next()) {
					(Some(a), Some(b), None) => {
						let a = other(a);
						let b = other(b);
						(
							std::array::from_fn(|c| (6.0 * p[c] + a[c] + b[c]) * 0.125),
							2,
						)
					}
					(_, _, Some(_)) => (p, 3),
					_ => (smooth, 0),
				}
			};
			let (parent, parent_rule) = mask(0.0);
			let (child, child_rule) = mask(1.0);
			out.push(if parent_rule == child_rule {
				parent
			} else {
				let weight = average(
					std::iter::once(vertex.sharpness)
						.chain(vertex.edges.iter().map(|&ei| self.edges[ei].sharpness))
						.filter(|&s| s > 0.0 && s <= 1.0)
						.map(|s| [s]),
				)[0];
				lerp(child, parent, weight)
			});
		}
		for edge in &self.edges {
			let a = get(edge.ends.0);
			let b = get(edge.ends.1);
			let middle = lerp(a, b, 0.5);
			out.push(if linear || edge.sharpness >= 1.0 {
				middle
			} else {
				let [f0, f1] = edge.faces.map(|fi| face_points[fi]);
				let smooth = lerp(middle, lerp(f0, f1, 0.5), 0.5);
				lerp(smooth, middle, edge.sharpness)
			});
		}
		out.extend(face_points);
		out
	}

	pub(super) fn uv(&self, pv: &Primvar2<'_>) -> (Vec<[f32; 2]>, Interp) {
		match pv.interp {
			Interp::Vertex | Interp::Varying => (
				self.interpolate(|i| pv.raw_sample(i, 0, 0), pv.interp == Interp::Varying),
				Interp::Vertex,
			),
			Interp::Constant => (vec![pv.raw_sample(0, 0, 0)], Interp::Constant),
			Interp::Uniform => (
				self
					.children
					.iter()
					.enumerate()
					.flat_map(|(fi, range)| std::iter::repeat_n(pv.raw_sample(0, 0, fi), range.len()))
					.collect(),
				Interp::Uniform,
			),
			Interp::FaceVarying => {
				// Bilinear in each face, with no averaging across a UV seam.
				let mut values = Vec::with_capacity(self.indices.len());
				for (fi, face) in self.faces.iter().enumerate() {
					let uv = |c| pv.raw_sample(0, c, fi);
					let center = average(face.clone().map(uv));
					for c in face.clone() {
						let next = if c + 1 == face.end { face.start } else { c + 1 };
						let prev = if c == face.start { face.end - 1 } else { c - 1 };
						values.extend([
							uv(c),
							lerp(uv(c), uv(next), 0.5),
							center,
							lerp(uv(c), uv(prev), 0.5),
						]);
					}
				}
				(values, Interp::FaceVarying)
			}
		}
	}

	pub(super) fn normals(&self, points: &[[f32; 3]], left_handed: bool) -> (Vec<[f32; 3]>, Interp) {
		let mut sums = vec![Vec3::default(); points.len()];
		let mut face_normals = Vec::with_capacity(self.counts.len());
		for quad in self.indices.as_chunks::<4>().0 {
			let pos = |i: i32| {
				let [x, y, z] = points[i as usize];
				Vec3 { x, y, z }
			};
			let normal = (pos(quad[2]) - pos(quad[0])).cross(pos(quad[3]) - pos(quad[1]))
				* if left_handed { -1.0 } else { 1.0 };
			for &i in quad {
				sums[i as usize] += normal;
			}
			face_normals.push(normal);
		}
		let normal = |v: Vec3| [v.x, v.y, v.z];
		let hard =
			|edge: usize| self.edges[edge].sharpness > 1.0 && self.edges[edge].faces[1] != usize::MAX;
		if !self.edges.iter().enumerate().any(|(i, _)| hard(i)) {
			return (sums.into_iter().map(normal).collect(), Interp::Vertex);
		}
		// A crease that survives this step has a separate normal on each side.
		let split_vertices: Vec<_> = self
			.vertices
			.iter()
			.map(|v| v.edges.iter().copied().any(hard))
			.collect();
		let mut values = Vec::with_capacity(self.indices.len());
		for (fi, face) in self.faces.iter().enumerate() {
			for (offset, c) in face.clone().enumerate() {
				let prev = if c == face.start { face.end - 1 } else { c - 1 };
				let child = self.children[fi].start + offset;
				let quad = &self.indices[child * 4..child * 4 + 4];
				let face_normal = face_normals[child];
				for (local, &i) in quad.iter().enumerate() {
					let split = match local {
						0 => split_vertices[i as usize],
						1 => hard(self.corner_edges[c]),
						3 => hard(self.corner_edges[prev]),
						_ => false,
					};
					values.push(normal(if split { face_normal } else { sums[i as usize] }));
				}
			}
		}
		(values, Interp::FaceVarying)
	}
}

fn point(i: i32, count: usize) -> Option<usize> {
	usize::try_from(i).ok().filter(|&i| i < count)
}

fn edge_key(a: usize, b: usize) -> EdgeKey {
	(a.min(b), a.max(b))
}

fn lerp<const N: usize>(a: [f32; N], b: [f32; N], t: f32) -> [f32; N] {
	std::array::from_fn(|i| a[i] * (1.0 - t) + b[i] * t)
}

fn average<const N: usize>(values: impl Iterator<Item = [f32; N]>) -> [f32; N] {
	let mut out = [0.0; N];
	let mut count = 0;
	for value in values {
		for (dst, src) in out.iter_mut().zip(value) {
			*dst += src;
		}
		count += 1;
	}
	out.map(|v| v / count.max(1) as f32)
}
