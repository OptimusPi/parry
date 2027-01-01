#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use crate::math::ComplexField;
use crate::math::{Real, Vector};
use crate::query::{PointProjection, PointQuery};
#[cfg(feature = "alloc")]
use crate::query::{Ray, RayCast};
use crate::shape::{FeatureId, ScaledTaperedCapsule, ScaledTaperedCylinder};

/// Projects `p` on the solid ellipsoid of semi-axes `axes` centered at the origin.
///
/// A semi-axis of zero flattens the ellipsoid along that axis.
fn project_on_ellipsoid(p: Vector, axes: Vector, interior: bool) -> Vector {
    let size = axes.max_element().max(p.abs().max_element());
    if axes.max_element() <= size * crate::math::DEFAULT_EPSILON {
        return Vector::ZERO;
    }
    // Every length is relative to `size` from here on.
    let (q, a) = (p / size, axes / size);
    let a2 = a * a;
    // Interior: solve for lambda + min(a²), avoiding cancellation near
    // the pole. At the pole the shortest axes span the missing component.
    let shift = if interior { a2.min_element() } else { 0.0 };
    let base = a2 - Vector::splat(shift);
    let at = |l: Real| {
        Vector::from(core::array::from_fn::<Real, 3, _>(|i| {
            let denominator = base[i] + l;
            if denominator > 0.0 {
                a2[i] * q[i] / denominator
            } else if a2[i] > 0.0 && !interior {
                q[i]
            } else {
                0.0
            }
        }))
    };

    // `|q a / (a² + l)|² - 1` decreases and is convex, so Newton's method from a lower bound of
    // its root never overshoots. Each single term gives such a bound.
    let weighted = (q * a).abs();
    let mut l = (weighted - base).max_element().max(0.0);
    if interior && l == 0.0 {
        let mut hit = at(0.0);
        let remaining = 1.0 - (hit / a).length_squared();
        if remaining >= 0.0 {
            let i = if base.x == 0.0 { 0 } else if base.y == 0.0 { 1 } else { 2 };
            hit[i] = a[i] * remaining.sqrt();
            return hit * size;
        }
    }
    for _ in 0..30 {
        let (mut value, mut slope) = (-1.0, 0.0);
        for i in 0..3 {
            let denominator = base[i] + l;
            if weighted[i] > 0.0 && denominator > 0.0 {
                let term = weighted[i] / denominator;
                value += term * term;
                slope += 2.0 * term * term / denominator;
            }
        }
        // `value <= 0` at `l == 0` means that the point is inside already.
        if value <= 0.0 || slope <= 0.0 {
            break;
        }
        let step = value / slope;
        l += step;
        if step <= l * crate::math::DEFAULT_EPSILON {
            break;
        }
    }
    at(l) * size
}

/// Projects `p`, which is outside, on the hull of two parallel ellipsoids centered on the Y axis.
///
/// Each end is given by its center along Y and the factor applied to `axes`. The hull is the union
/// of the ellipsoids interpolated between the two ends, and the distance to them is convex along
/// the way, so its minimum is where its derivative changes sign.
fn project_on_hull(p: Vector, axes: Vector, bottom: (Real, Real), top: (Real, Real)) -> Vector {
    // The projection on the ellipsoid at `t`, its squared distance, and the sign of the derivative.
    let at = |t: Real| {
        let center = Vector::Y * (bottom.0 + (top.0 - bottom.0) * t);
        let axes_at = axes * (bottom.1 + (top.1 - bottom.1) * t);
        let proj = center + project_on_ellipsoid(p - center, axes_at, false);
        let normal = p - proj;
        let slope =
            -(normal.y * (top.0 - bottom.0) + (top.1 - bottom.1) * (normal * axes).length());
        (proj, normal.length_squared(), slope)
    };

    let (mut best, mut best_dist, slope0) = at(0.0);
    if slope0 >= 0.0 {
        return best;
    }
    let (proj, dist, slope1) = at(1.0);
    if slope1 <= 0.0 {
        return proj;
    }
    if dist < best_dist {
        (best, best_dist) = (proj, dist);
    }

    // The Illinois variant of the false position method.
    let (mut lo, mut hi) = ((0.0, slope0), (1.0, slope1));
    let mut last_moved_lo = None;
    for _ in 0..40 {
        let t = (lo.0 * hi.1 - hi.0 * lo.1) / (hi.1 - lo.1);
        if !(t > lo.0 && t < hi.0) {
            break;
        }
        let (proj, dist, slope) = at(t);
        if dist <= best_dist {
            (best, best_dist) = (proj, dist);
        }
        if slope == 0.0 {
            break;
        } else if slope < 0.0 {
            lo = (t, slope);
            if last_moved_lo == Some(true) {
                hi.1 *= 0.5;
            }
            last_moved_lo = Some(true);
        } else {
            hi = (t, slope);
            if last_moved_lo == Some(false) {
                lo.1 *= 0.5;
            }
            last_moved_lo = Some(false);
        }
        if hi.0 - lo.0 <= crate::math::DEFAULT_EPSILON {
            break;
        }
    }
    best
}

trait ProjectOutside {
    fn ellipsoid_axes(&self) -> Option<Vector> {
        None
    }

    /// Projects a point that is known to be outside.
    fn project_outside(&self, point: Vector) -> Vector;
}

impl ProjectOutside for ScaledTaperedCapsule {
    fn ellipsoid_axes(&self) -> Option<Vector> {
        let c = &self.inner_shape;
        (c.half_height == 0.0).then(|| self.scale * c.radius_bottom.max(c.radius_top))
    }

    fn project_outside(&self, point: Vector) -> Vector {
        let capsule = &self.inner_shape;
        let y = capsule.half_height * self.scale.y;
        project_on_hull(
            point,
            self.scale,
            (-y, capsule.radius_bottom),
            (y, capsule.radius_top),
        )
    }
}

impl ProjectOutside for ScaledTaperedCylinder {
    fn project_outside(&self, point: Vector) -> Vector {
        let cylinder = &self.inner_shape;
        let y = cylinder.half_height * self.scale.y;
        // The ends are flat.
        project_on_hull(
            point,
            Vector::new(self.scale.x, 0.0, self.scale.z),
            (-y, cylinder.radius_bottom),
            (y, cylinder.radius_top),
        )
    }
}

macro_rules! impl_point_query(
    ($($S: ty),*) => {$(
        impl PointQuery for $S {
            #[allow(unreachable_code)]
            fn project_local_point(&self, point: Vector, solid: bool) -> PointProjection {
                if !self.contains_local_point(point) {
                    return PointProjection::new(false, self.project_outside(point));
                }
                if solid {
                    return PointProjection::new(true, point);
                }

                if let Some(axes) = self.ellipsoid_axes() {
                    return PointProjection::new(true, project_on_ellipsoid(point, axes, true));
                }

                #[cfg(not(feature = "alloc"))]
                return unimplemented!(
                    "The projection of points inside a scaled shape isn't supported without alloc yet."
                );

                #[cfg(feature = "alloc")]
                {
                    let proj = crate::query::details::local_point_projection_on_support_map(
                        self,
                        &mut crate::query::gjk::VoronoiSimplex::new(),
                        point,
                        solid,
                    );
                    // `EPA` stops on a facet under the curved surface. Go on to the surface itself.
                    let to_surface = (proj.point - point).normalize_or_zero();
                    let hit = self.cast_local_ray(&Ray::new(point, to_surface), Real::MAX, false);
                    let surface = hit.map_or(proj.point, |toi| point + to_surface * toi);
                    PointProjection::new(true, surface)
                }
            }

            fn project_local_point_and_get_feature(
                &self,
                point: Vector,
            ) -> (PointProjection, FeatureId) {
                (self.project_local_point(point, false), FeatureId::Unknown)
            }

            fn contains_local_point(&self, point: Vector) -> bool {
                // Distances do not survive the scale, but being inside does.
                self.inner_shape.contains_local_point(point / self.scale)
            }
        }
    )*}
);

impl_point_query!(ScaledTaperedCapsule, ScaledTaperedCylinder);
