//! Round shapes under a non-uniform scale.

use crate::bounding_volume::{details::support_map_aabb, Aabb, BoundingSphere};
use crate::math::{Matrix, Pose, Real, Vector};
use crate::shape::{SupportMap, TaperedCapsule, TaperedCylinder};

/// A shape stretched along its local axes: the exact image of `inner_shape` under `scale`.
///
/// This is the exact counterpart of `scaled`, which falls back to a [`ConvexPolyhedron`] when a
/// round shape stops being round. A scaled sphere is an ellipsoid, and a scaled cylinder or
/// capsule has an elliptical section.
///
/// Build it with [`TaperedCapsule::scaled_exact`] or [`TaperedCylinder::scaled_exact`].
/// Every component of `scale` must be positive: a mirrored [`TaperedCapsule`] or
/// [`TaperedCylinder`] is the same shape with its ends swapped, which `scaled_exact` handles.
///
/// [`ConvexPolyhedron`]: super::ConvexPolyhedron
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
#[cfg_attr(
    feature = "rkyv",
    derive(rkyv::Archive, rkyv::Deserialize, rkyv::Serialize)
)]
#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(C)]
pub struct ScaledShape<S> {
    /// The shape before it is scaled.
    pub inner_shape: S,
    /// The scale along each local axis. Every component must be positive.
    pub scale: Vector,
}

/// A [`TaperedCapsule`] under a non-uniform scale. Ellipsoids are the ones with no height.
pub type ScaledTaperedCapsule = ScaledShape<TaperedCapsule>;
/// A [`TaperedCylinder`] under a non-uniform scale.
pub type ScaledTaperedCylinder = ScaledShape<TaperedCylinder>;

impl<S: SupportMap> SupportMap for ScaledShape<S> {
    #[inline]
    fn local_support_point(&self, dir: Vector) -> Vector {
        // max over x of (S x)·d = max over x of x·(S d).
        self.scale * self.inner_shape.local_support_point(self.scale * dir)
    }
}

impl<S: SupportMap> ScaledShape<S> {
    /// Computes the world-space [`Aabb`] of this shape, transformed by `pos`.
    #[inline]
    pub fn aabb(&self, pos: &Pose) -> Aabb {
        support_map_aabb(pos, self)
    }

    /// The outward normal of `inner_shape` at the point that `self` maps to a point of normal `dir`.
    #[inline]
    pub(crate) fn inner_normal(&self, dir: Vector) -> Vector {
        (self.scale * dir).normalize_or(Vector::Y)
    }

    /// The matrix that maps `inner_shape` to this shape.
    #[inline]
    pub(crate) fn linear_map(&self) -> Matrix {
        Matrix::from_diagonal(self.scale)
    }

    /// The factor by which the scale grows a volume.
    #[inline]
    pub(crate) fn volume_factor(&self) -> Real {
        self.scale.x * self.scale.y * self.scale.z
    }

    #[inline]
    pub(crate) fn scale_aabb(&self, inner: Aabb) -> Aabb {
        Aabb::new(inner.mins * self.scale, inner.maxs * self.scale)
    }

    #[inline]
    pub(crate) fn scale_bounding_sphere(&self, inner: BoundingSphere) -> BoundingSphere {
        BoundingSphere::new(
            inner.center * self.scale,
            inner.radius * self.scale.max_element(),
        )
    }
}

macro_rules! impl_scaled_exact(
    ($($S: ident),*) => {$(
        impl $S {
            /// The exact image of this shape under `scale`, whatever its components.
            ///
            /// A negative `scale.y` swaps the ends. A zero component is not supported: the
            /// result would have no volume.
            pub fn scaled_exact(self, scale: Vector) -> ScaledShape<Self> {
                let (radius_bottom, radius_top) = if scale.y < 0.0 {
                    (self.radius_top, self.radius_bottom)
                } else {
                    (self.radius_bottom, self.radius_top)
                };
                let scale = scale.abs();
                assert!(scale.min_element() > 0.0, "The scale of a shape must not be zero");
                ScaledShape {
                    inner_shape: Self::new(self.half_height, radius_bottom, radius_top),
                    scale,
                }
            }
        }

        impl ScaledShape<$S> {
            /// Scales this shape again. The result is exact, whatever the scale.
            pub fn scaled(self, scale: Vector) -> Self {
                self.inner_shape.scaled_exact(self.scale * scale)
            }

            /// Computes the local-space [`Aabb`] of this shape.
            #[inline]
            pub fn local_aabb(&self) -> Aabb {
                self.scale_aabb(self.inner_shape.local_aabb())
            }

            /// Computes a local-space bounding sphere of this shape.
            #[inline]
            pub fn local_bounding_sphere(&self) -> BoundingSphere {
                self.scale_bounding_sphere(self.inner_shape.local_bounding_sphere())
            }

            /// Computes a world-space bounding sphere of this shape, transformed by `pos`.
            #[inline]
            pub fn bounding_sphere(&self, pos: &Pose) -> BoundingSphere {
                self.local_bounding_sphere().transform_by(pos)
            }
        }
    )*}
);

impl_scaled_exact!(TaperedCapsule, TaperedCylinder);

impl ScaledTaperedCapsule {
    /// The ellipsoid with the given semi-axes.
    pub fn ellipsoid(semi_axes: Vector) -> Self {
        TaperedCapsule::new(0.0, 1.0, 1.0).scaled_exact(semi_axes)
    }

    /// The largest radius that can be taken off this shape all around and leave a convex core.
    ///
    /// It is the smallest radius of curvature of the smaller end: `min² / max` of its semi-axes.
    /// As with [`TaperedCapsule::min_radius`], contacts shallower than this never need `EPA`.
    #[inline]
    pub fn min_radius(&self) -> Real {
        let s = self.scale.min_element();
        self.inner_shape.min_radius() * s * s / self.scale.max_element()
    }
}

/// Transparent view of [`ScaledTaperedCapsule`] deflated by its `min_radius`.
#[repr(transparent)]
#[derive(PartialEq, Debug, Copy, Clone)]
pub(crate) struct ScaledTaperedCapsuleCore(pub ScaledTaperedCapsule);

impl ScaledTaperedCapsuleCore {
    #[inline]
    pub(crate) fn from_ref(shape: &ScaledTaperedCapsule) -> &Self {
        // SAFETY: `ScaledTaperedCapsuleCore` is `#[repr(transparent)]` over `ScaledTaperedCapsule`.
        unsafe { &*(shape as *const ScaledTaperedCapsule as *const Self) }
    }

    /// The support points of the two ends, each a deflated ellipsoid, toward a unit `dir`.
    #[inline]
    pub(crate) fn end_support_points(&self, dir: Vector) -> [Vector; 2] {
        let capsule = &self.0.inner_shape;
        let normal = self.0.inner_normal(dir);
        let end = |y: Real, radius: Real| {
            self.0.scale * (Vector::Y * y + normal * radius) - dir * self.0.min_radius()
        };
        [
            end(-capsule.half_height, capsule.radius_bottom),
            end(capsule.half_height, capsule.radius_top),
        ]
    }
}

impl SupportMap for ScaledTaperedCapsuleCore {
    #[inline]
    fn local_support_point(&self, dir: Vector) -> Vector {
        self.local_support_point_toward(dir.normalize_or(Vector::Y))
    }

    #[inline]
    fn local_support_point_toward(&self, dir: Vector) -> Vector {
        self.0.local_support_point(dir) - dir * self.0.min_radius()
    }
}
