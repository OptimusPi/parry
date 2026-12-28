use crate::math::{MatExt, Pose, Real, Rotation, Vector, VectorExt, DIM};
use crate::shape::Cuboid;

/// Computes an oriented bounding box for the given set of points.
///
/// The returned OBB is not guaranteed to be the smallest enclosing OBB.
/// Though it should be a pretty good on for most purposes.
pub fn obb(pts: &[Vector]) -> (Pose, Cuboid) {
    if pts.is_empty() {
        return (Pose::IDENTITY, Cuboid::new(Vector::ZERO));
    }

    let cov = crate::utils::cov(pts);
    let mut eigv = cov.symmetric_eigen().eigenvectors;

    if eigv.determinant() < 0.0 {
        #[cfg(feature = "dim2")]
        {
            eigv.y_axis = -eigv.y_axis;
        }
        #[cfg(feature = "dim3")]
        {
            eigv.z_axis = -eigv.z_axis;
        }
    }

    let mut mins = Vector::splat(Real::MAX);
    let mut maxs = Vector::splat(-Real::MAX);

    for pt in pts {
        for i in 0..DIM {
            let dot = eigv.col(i).dot(*pt);
            mins.vset(i, mins.vget(i).min(dot));
            maxs.vset(i, maxs.vget(i).max(dot));
        }
    }

    #[cfg(feature = "dim2")]
    let rot = {
        // Extract rotation from 2x2 matrix
        // Matrix rows are [cos θ, -sin θ; sin θ, cos θ]
        Rotation::from_matrix_unchecked(eigv)
    };
    #[cfg(feature = "dim3")]
    let rot = Rotation::from_mat3(&eigv);

    // Create the isometry with rotation and the rotated center translation
    let center = (maxs + mins) / 2.0;
    let rotated_center = rot * center;
    (
        Pose::from_parts(rotated_center, rot),
        Cuboid::new((maxs - mins) / 2.0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obb_encloses_rotated_and_degenerate_point_sets() {
        #[cfg(feature = "dim2")]
        let rot = Pose::rotation(0.65);
        #[cfg(feature = "dim3")]
        let rot = Pose::from_parts(
            Vector::ZERO,
            Rotation::from_axis_angle(Vector::new(1.0, 2.0, 3.0).normalize(), 0.75),
        );

        #[cfg(feature = "dim2")]
        let local_pts = [
            Vector::new(-3.0, -1.0),
            Vector::new(3.0, -1.0),
            Vector::new(3.0, 1.0),
            Vector::new(-3.0, 1.0),
        ];
        #[cfg(feature = "dim3")]
        let local_pts = [
            Vector::new(-2.0, -2.0, -5.0),
            Vector::new(2.0, -2.0, -5.0),
            Vector::new(2.0, 2.0, -5.0),
            Vector::new(-2.0, 2.0, -5.0),
            Vector::new(-2.0, -2.0, 5.0),
            Vector::new(2.0, -2.0, 5.0),
            Vector::new(2.0, 2.0, 5.0),
            Vector::new(-2.0, 2.0, 5.0),
        ];

        let offset = Vector::splat(4.5);
        let world_pts: alloc::vec::Vec<Vector> = local_pts
            .iter()
            .map(|p| rot.transform_point(*p) + offset)
            .collect();

        let (pose, cuboid) = obb(&world_pts);
        for p in &world_pts {
            let local = pose.inverse_transform_point(*p);
            let excess = (local.abs() - cuboid.half_extents).max_element();
            assert!(excess <= 1.0e-4, "point outside OBB by {excess}: {local:?}");
        }

        // Single-point and empty-slice edge cases must remain finite and deterministic.
        let (single_pose, single_box) = obb(&[offset]);
        assert!((single_pose.translation - offset).length() <= 1.0e-5);
        assert!(single_box.half_extents.length() <= 1.0e-5);

        let (empty_pose, empty_box) = obb(&[]);
        assert_eq!(empty_pose, Pose::IDENTITY);
        assert_eq!(empty_box.half_extents, Vector::ZERO);
    }
}
