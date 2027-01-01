use crate::math::Vector;
use crate::shape::{ScaledTaperedCapsule, ScaledTaperedCylinder};
use alloc::vec::Vec;

macro_rules! impl_to_outline(
    ($($S: ident),*) => {$(
        impl $S {
            /// Outlines this scaled shape using polylines.
            pub fn to_outline(&self, nsubdiv: u32) -> (Vec<Vector>, Vec<[u32; 2]>) {
                let (mut vtx, idx) = self.inner_shape.to_outline(nsubdiv);
                vtx.iter_mut().for_each(|pt| *pt *= self.scale);
                (vtx, idx)
            }
        }
    )*}
);

impl_to_outline!(ScaledTaperedCapsule, ScaledTaperedCylinder);
