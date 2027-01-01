use crate::math::Vector;
use crate::shape::RoundTaperedCylinder;
use crate::transformation::utils;
use alloc::{vec, vec::Vec};

impl RoundTaperedCylinder {
    /// Outlines this round tapered cylinder’s shape using polylines.
    pub fn to_outline(&self, nsubdiv: u32, border_nsubdiv: u32) -> (Vec<Vector>, Vec<[u32; 2]>) {
        let br = self.border_radius;
        if br == 0.0 {
            return self.inner_shape.to_outline(nsubdiv);
        }

        let he = self.inner_shape.half_height;
        let rb = self.inner_shape.radius_bottom;
        let rt = self.inner_shape.radius_top;

        // The profile, from the bottom cap to the top cap.
        let bottom = Vector::new(-rb, -he, 0.0);
        let top = Vector::new(-rt, he, 0.0);
        let side_dir = Vector::new(-2.0 * he, rb - rt, 0.0).normalize_or(-Vector::X);

        let a = bottom - Vector::Y * br;
        let b = bottom + side_dir * br;
        let c = top + side_dir * br;
        let d = top + Vector::Y * br;

        let mut out_vtx = vec![a];
        let mut out_idx = vec![];
        utils::push_arc(bottom, a, b, border_nsubdiv, &mut out_vtx);
        out_vtx.push(b);
        out_vtx.push(c);
        utils::push_arc(top, c, d, border_nsubdiv, &mut out_vtx);
        out_vtx.push(d);

        let circles = [
            0..1,
            border_nsubdiv..border_nsubdiv + 2,
            border_nsubdiv * 2 + 1..border_nsubdiv * 2 + 2,
        ];
        utils::apply_revolution(false, false, &circles, nsubdiv, &mut out_vtx, &mut out_idx);
        (out_vtx, out_idx)
    }
}
