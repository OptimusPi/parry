use crate::math::{Real, Vector};
use crate::query::{Ray, RayCast, RayIntersection};
use crate::shape::ScaledShape;

impl<S: RayCast> RayCast for ScaledShape<S> {
    fn cast_local_ray_and_get_normal(
        &self,
        ray: &Ray,
        max_time_of_impact: Real,
        solid: bool,
    ) -> Option<RayIntersection> {
        // A linear map keeps the time of impact. Normals map by the inverse transpose.
        let inner = Ray::new(ray.origin / self.scale, ray.dir / self.scale);
        let mut hit =
            self.inner_shape
                .cast_local_ray_and_get_normal(&inner, max_time_of_impact, solid)?;
        hit.normal = (hit.normal / self.scale).normalize_or(Vector::ZERO);
        Some(hit)
    }
}
