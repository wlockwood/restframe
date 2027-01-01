//! Draws egui output without a window, so that tests can save screenshots.

use std::collections::HashMap;

use eframe::egui::{self, epaint::Primitive, Color32, ColorImage, TextureId};

#[derive(Default)]
pub struct Raster {
    textures: HashMap<TextureId, ColorImage>,
}

impl Raster {
    /// Take in the textures that changed in a frame. No frame may be left out.
    pub fn update(&mut self, delta: &egui::TexturesDelta) {
        for (id, change) in &delta.set {
            let image = match &change.image {
                egui::ImageData::Color(image) => image.as_ref().clone(),
                egui::ImageData::Font(font) => ColorImage { size: font.size, pixels: font.srgba_pixels(None).collect() },
            };
            let Some([left, top]) = change.pos else {
                self.textures.insert(*id, image);
                continue;
            };
            let target = self.textures.get_mut(id).expect("a patch follows the whole texture");
            for (y, row) in image.pixels.chunks_exact(image.size[0]).enumerate() {
                let at = (top + y) * target.size[0] + left;
                target.pixels[at..at + row.len()].copy_from_slice(row);
            }
        }
    }

    pub fn draw(&self, shapes: &[egui::ClippedPrimitive], (width, height): (u32, u32)) -> image::RgbaImage {
        let mut canvas = image::RgbaImage::from_pixel(width, height, image::Rgba([0, 0, 0, 255]));
        for shape in shapes {
            let Primitive::Mesh(mesh) = &shape.primitive else { continue };
            let Some(texture) = self.textures.get(&mesh.texture_id) else { continue };
            for corners in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] = [0, 1, 2].map(|i| mesh.vertices[corners[i] as usize]);
                let area = (b.pos - a.pos).x * (c.pos - a.pos).y - (b.pos - a.pos).y * (c.pos - a.pos).x;
                if area == 0.0 {
                    continue;
                }
                let bounds = egui::Rect::from_points(&[a.pos, b.pos, c.pos]).intersect(shape.clip_rect);
                let columns = bounds.left().max(0.0) as u32..(bounds.right().ceil().max(0.0) as u32).min(width);
                for y in bounds.top().max(0.0) as u32..(bounds.bottom().ceil().max(0.0) as u32).min(height) {
                    for x in columns.clone() {
                        let p = egui::pos2(x as f32 + 0.5, y as f32 + 0.5);
                        let side = |from: egui::Pos2, to: egui::Pos2| {
                            ((to - from).x * (p - from).y - (to - from).y * (p - from).x) / area
                        };
                        let weights = [side(b.pos, c.pos), side(c.pos, a.pos), side(a.pos, b.pos)];
                        // A pixel on the edge between two triangles belongs to one.
                        let owns = |from: egui::Pos2, to: egui::Pos2| {
                            let along = (to - from) * area.signum();
                            along.y > 0.0 || along.y == 0.0 && along.x > 0.0
                        };
                        let owned = [owns(b.pos, c.pos), owns(c.pos, a.pos), owns(a.pos, b.pos)];
                        if weights.iter().zip(owned).any(|(w, owned)| *w < 0.0 || *w == 0.0 && !owned) || !shape.clip_rect.contains(p) {
                            continue;
                        }
                        let mix = |get: &dyn Fn(&egui::epaint::Vertex) -> f32| {
                            get(&a) * weights[0] + get(&b) * weights[1] + get(&c) * weights[2]
                        };
                        let texel = |v: f32, size: usize| ((v * size as f32) as usize).min(size - 1);
                        let (u, v) = (texel(mix(&|v| v.uv.x), texture.size[0]), texel(mix(&|v| v.uv.y), texture.size[1]));
                        let color: Color32 = texture.pixels[v * texture.size[0] + u];
                        let pixel = canvas.get_pixel_mut(x, y);
                        // Both are premultiplied.
                        let part = |i: usize| f32::from(color[i]) / 255.0 * mix(&|v| f32::from(v.color[i]));
                        let alpha = part(3) / 255.0;
                        for (i, value) in pixel.0.iter_mut().take(3).enumerate() {
                            *value = (part(i) + f32::from(*value) * (1.0 - alpha)).min(255.0) as u8;
                        }
                    }
                }
            }
        }
        canvas
    }
}
