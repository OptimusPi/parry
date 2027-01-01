//! Rounded `TaperedCylinder`, and round shapes under a non-uniform scale.
//!
//! `KHR_implicit_shapes` shapes take the scale of the glTF node that carries them, so a sphere
//! can be an ellipsoid, and a cylinder or capsule can have an elliptical section.

use parry3d::mass_properties::MassProperties;
use parry3d::math::{Pose, Real, Rotation, Vector};
use parry3d::query::{
    self, ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher, PointQuery, Ray,
    RayCast,
};
use parry3d::shape::{
    Ball, Cone, Cuboid, Cylinder, HalfSpace, RoundCone, RoundCylinder, RoundTaperedCylinder,
    ScaledTaperedCapsule, ScaledTaperedCylinder, Shape, ShapeType, SharedShape, SupportMap,
    TaperedCapsule, TaperedCylinder,
};

const PI: Real = core::f64::consts::PI as Real;

fn near(a: Real, b: Real, eps: Real, what: &str) {
    assert!((a - b).abs() <= eps, "{what}: {a}, expected {b} +- {eps}");
}

fn near_vec(a: Vector, b: Vector, eps: Real, what: &str) {
    assert!((a - b).length() <= eps, "{what}: {a:?}, expected {b:?}");
}

/// Unit directions spread evenly over the sphere.
fn directions(n: usize) -> impl Iterator<Item = Vector> {
    let golden = PI * (3.0 - (5.0 as Real).sqrt());
    (0..n).map(move |i| {
        let y = 1.0 - 2.0 * (i as Real + 0.5) / n as Real;
        let (s, c) = (golden * i as Real).sin_cos();
        let r = (1.0 - y * y).sqrt();
        Vector::new(r * c, y, r * s)
    })
}

fn same_mass(a: MassProperties, b: MassProperties, eps: Real, what: &str) {
    near(a.mass() / b.mass(), 1.0, eps, what);
    near_vec(a.local_com, b.local_com, eps, what);
    let (ia, ib) = (
        a.reconstruct_inertia_matrix(),
        b.reconstruct_inertia_matrix(),
    );
    for axis in [Vector::X, Vector::Y, Vector::Z] {
        let scale = ib.mul_vec3(axis).length().max(1.0e-6);
        near_vec(
            ia.mul_vec3(axis) / scale,
            ib.mul_vec3(axis) / scale,
            eps,
            what,
        );
    }
}

fn manifold(
    pos12: &Pose,
    a: &dyn Shape,
    b: &dyn Shape,
    prediction: Real,
) -> ContactManifold<(), ()> {
    let mut m = ContactManifold::new();
    DefaultQueryDispatcher
        .contact_manifold_convex_convex(pos12, a, b, None, None, prediction, &mut m)
        .expect("supported pair");
    m
}

fn deepest(m: &ContactManifold<(), ()>) -> Real {
    m.points.iter().fold(Real::MAX, |d, pt| d.min(pt.dist))
}

// ---- Rounded tapered cylinder ----

fn round(h: Real, rb: Real, rt: Real, border_radius: Real) -> RoundTaperedCylinder {
    RoundTaperedCylinder {
        inner_shape: TaperedCylinder::new(h, rb, rt),
        border_radius,
    }
}

#[test]
fn round_tapered_cylinder_mass_matches_its_limits_and_its_surface() {
    let (h, r, b) = (0.5, 0.4, 0.1);
    let cylinder = RoundCylinder {
        inner_shape: Cylinder::new(h, r),
        border_radius: b,
    };
    same_mass(
        round(h, r, r, b).mass_properties(3.0),
        cylinder.mass_properties(3.0),
        1.0e-5,
        "cylinder",
    );
    let cone = RoundCone {
        inner_shape: Cone::new(h, r),
        border_radius: b,
    };
    same_mass(
        round(h, r, 0.0, b).mass_properties(3.0),
        cone.mass_properties(3.0),
        1.0e-5,
        "cone",
    );
    same_mass(
        round(h, r, 0.2, 0.0).mass_properties(3.0),
        TaperedCylinder::new(h, r, 0.2).mass_properties(3.0),
        1.0e-5,
        "no border",
    );

    // Steiner's formula for a convex body K of volume V, area S and mean width integral M:
    // V(K + bB) = V + S b + M b^2 + 4/3 pi b^3.
    let (h, rb, rt, b): (Real, Real, Real, Real) = (0.5, 0.4, 0.2, 0.1);
    let slant = (4.0 * h * h + (rb - rt) * (rb - rt)).sqrt();
    let angle = ((rb - rt) / slant).asin();
    let volume = PI * 2.0 * h / 3.0 * (rb * rb + rb * rt + rt * rt);
    let area = PI * (rb * rb + rt * rt + (rb + rt) * slant);
    let mean = PI * (2.0 * h + rb * (PI / 2.0 + angle) + rt * (PI / 2.0 - angle));
    let expected = volume + area * b + mean * b * b + 4.0 / 3.0 * PI * b * b * b;
    near(
        round(h, rb, rt, b).mass_properties(1.0).mass(),
        expected,
        1.0e-5,
        "Steiner",
    );
}

#[test]
fn round_tapered_cylinder_is_its_own_shape() {
    let shape = SharedShape::round_tapered_cylinder(0.5, 0.4, 0.2, 0.1);
    assert_eq!(shape.shape_type(), ShapeType::RoundTaperedCylinder);
    let same = shape.as_round_tapered_cylinder().unwrap();
    assert_eq!(
        (same.inner_shape.radius_top, same.border_radius),
        (0.2, 0.1)
    );
    let aabb = shape.compute_local_aabb();
    near_vec(aabb.maxs, Vector::new(0.5, 0.6, 0.5), 1.0e-6, "aabb");

    let down = Ray::new(Vector::new(0.1, 2.0, 0.0), -Vector::Y);
    let hit = shape
        .cast_local_ray_and_get_normal(&down, 10.0, true)
        .unwrap();
    near(hit.time_of_impact, 1.4, 1.0e-4, "top cap");
    // The rounding starts past the rim of the inner cap.
    let edge = Ray::new(Vector::new(0.26, 2.0, 0.0), -Vector::Y);
    let hit = shape
        .cast_local_ray_and_get_normal(&edge, 10.0, true)
        .unwrap();
    near(
        hit.time_of_impact,
        1.5 - (0.01 as Real - 0.0036).sqrt(),
        1.0e-4,
        "rounded edge",
    );

    // A mirrored shape keeps its rounding and swaps its ends.
    let flipped = shape.scale_dyn(Vector::new(1.0, -2.0, 1.0), 20).unwrap();
    let flipped = flipped.as_round_tapered_cylinder().unwrap();
    assert_eq!(
        (
            flipped.inner_shape.half_height,
            flipped.inner_shape.radius_bottom,
            flipped.border_radius
        ),
        (1.0, 0.2, 0.1)
    );
}

#[test]
fn round_tapered_cylinder_stands_on_its_cap() {
    let shape = round(0.5, 0.4, 0.2, 0.1);
    let floor = Cuboid::new(Vector::new(5.0, 0.5, 5.0));
    let m = manifold(
        &Pose::from_parts(Vector::new(0.0, 1.099, 0.0), Rotation::IDENTITY),
        &floor,
        &shape,
        0.02,
    );
    assert!(m.points.len() >= 4, "{} points", m.points.len());
    near(deepest(&m), -0.001, 1.0e-4, "depth");
    near_vec(m.local_n1, Vector::Y, 1.0e-5, "normal");
}

#[test]
fn round_tapered_cylinder_outline_lies_on_its_surface() {
    for shape in [
        round(0.5, 0.4, 0.2, 0.1),
        round(0.5, 0.0, 0.3, 0.1),
        round(0.5, 0.4, 0.2, 0.0),
    ] {
        let (vtx, idx) = shape.to_outline(16, 5);
        assert!(!idx.is_empty());
        assert!(idx.iter().flatten().all(|i| (*i as usize) < vtx.len()));
        for v in vtx {
            let inner = shape.inner_shape.project_local_point(v, true);
            near(
                (v - inner.point).length(),
                shape.border_radius,
                1.0e-4,
                "distance to the core",
            );
        }
    }
}

// ---- Scaled round shapes ----

fn ellipsoid(x: Real, y: Real, z: Real) -> ScaledTaperedCapsule {
    TaperedCapsule::new(0.0, 1.0, 1.0).scaled_exact(Vector::new(x, y, z))
}

#[test]
fn stretched_sphere_has_the_mass_of_an_ellipsoid() {
    // The sphere of radius 0.5 under scale [1, 2, 3] that khr3 tests.
    let egg = TaperedCapsule::new(0.0, 0.5, 0.5).scaled_exact(Vector::new(1.0, 2.0, 3.0));
    let props = egg.mass_properties(1.0);
    near(props.mass(), PI, 1.0e-5, "4/3 pi a b c");
    near_vec(props.local_com, Vector::ZERO, 1.0e-6, "centre");
    let i = props.reconstruct_inertia_matrix();
    let (a2, b2, c2) = (0.25, 1.0, 2.25);
    let m = PI / 5.0;
    near_vec(
        Vector::new(i.x_axis.x, i.y_axis.y, i.z_axis.z),
        Vector::new(m * (b2 + c2), m * (a2 + c2), m * (a2 + b2)),
        1.0e-5,
        "inertia",
    );
}

#[test]
fn scaled_shapes_keep_exact_bounds() {
    let egg = ellipsoid(1.0, 2.0, 3.0);
    near_vec(
        egg.compute_local_aabb().maxs,
        Vector::new(1.0, 2.0, 3.0),
        1.0e-6,
        "local aabb",
    );
    let turn = Pose::from_parts(Vector::X, Rotation::from_axis_angle(Vector::Z, PI / 4.0));
    let half = ((1.0 + 4.0) / 2.0 as Real).sqrt();
    near_vec(
        egg.compute_aabb(&turn).maxs,
        Vector::new(1.0 + half, half, 3.0),
        1.0e-5,
        "turned aabb",
    );
    let ball = egg.compute_local_bounding_sphere();
    for dir in directions(200) {
        let on = egg.local_support_point(dir);
        assert!((on - ball.center()).length() <= ball.radius() + 1.0e-5);
    }

    let cup = TaperedCylinder::new(0.5, 0.2, 0.4).scaled_exact(Vector::new(2.0, 1.0, 0.5));
    near_vec(
        cup.compute_local_aabb().maxs,
        Vector::new(0.8, 0.5, 0.2),
        1.0e-6,
        "elliptic cup",
    );
}

#[test]
fn a_mirrored_scale_swaps_the_ends() {
    let scale = Vector::new(2.0, -3.0, 0.5);
    let capsule = TaperedCapsule::new(0.5, 0.4, 0.2);
    let cup = TaperedCylinder::new(0.5, 0.4, 0.2);
    for dir in directions(200) {
        let expected = scale * capsule.local_support_point(scale * dir);
        near_vec(
            capsule.scaled_exact(scale).local_support_point(dir),
            expected,
            1.0e-5,
            "capsule",
        );
        let expected = scale * cup.local_support_point(scale * dir);
        near_vec(
            cup.scaled_exact(scale).local_support_point(dir),
            expected,
            1.0e-5,
            "cylinder",
        );
    }
}

#[test]
fn uniform_scale_is_the_plain_shape() {
    let capsule = TaperedCapsule::new(0.5, 0.4, 0.2);
    let double = TaperedCapsule::new(1.0, 0.8, 0.4);
    let scaled = capsule.scaled_exact(Vector::splat(2.0));
    same_mass(
        scaled.mass_properties(2.0),
        double.mass_properties(2.0),
        1.0e-5,
        "mass",
    );
    for dir in directions(100) {
        near_vec(
            scaled.local_support_point(dir),
            double.local_support_point(dir),
            1.0e-5,
            "support",
        );
    }
}

#[test]
fn scaled_mass_converges_to_the_mesh() {
    let scale = Vector::new(2.0, 0.7, 0.5);
    let (mut vtx, idx) = TaperedCapsule::new(0.35, 0.32, 0.18).to_trimesh(128, 64);
    vtx.iter_mut().for_each(|v| *v *= scale);
    same_mass(
        TaperedCapsule::new(0.35, 0.32, 0.18)
            .scaled_exact(scale)
            .mass_properties(5.0),
        MassProperties::from_trimesh(5.0, &vtx, &idx),
        4.0e-3,
        "capsule",
    );
    let (mut vtx, idx) = TaperedCylinder::new(0.35, 0.32, 0.18).to_trimesh(128);
    vtx.iter_mut().for_each(|v| *v *= scale);
    same_mass(
        TaperedCylinder::new(0.35, 0.32, 0.18)
            .scaled_exact(scale)
            .mass_properties(5.0),
        MassProperties::from_trimesh(5.0, &vtx, &idx),
        4.0e-3,
        "cylinder",
    );
}

#[test]
fn rays_hit_the_ellipsoid_itself() {
    let (a, b, c) = (1.0, 2.0, 3.0);
    let egg = ellipsoid(a, b, c);
    for dir in directions(200) {
        let q = Vector::new(dir.x / a, dir.y / b, dir.z / c);
        let surface = dir / q.length();
        let ray = Ray::new(surface + dir * 2.0, -dir * 0.5);
        let hit = egg
            .cast_local_ray_and_get_normal(&ray, 100.0, true)
            .unwrap();
        near(
            hit.time_of_impact,
            4.0,
            2.0e-5,
            "distance in units of the direction",
        );
        let normal = Vector::new(dir.x / (a * a), dir.y / (b * b), dir.z / (c * c)).normalize();
        near_vec(hit.normal, normal, 1.0e-4, "normal");
        // From inside, the hollow shape reports its far side.
        let out = egg
            .cast_local_ray_and_get_normal(&Ray::new(Vector::ZERO, dir), 100.0, false)
            .unwrap();
        near(out.time_of_impact, surface.length(), 1.0e-4, "exit");
        near_vec(out.normal, -normal, 1.0e-4, "exit normal");
    }
}

#[test]
fn points_project_along_the_surface_normal() {
    let shapes: [Box<dyn Shape>; 3] = [
        Box::new(ellipsoid(1.0, 2.0, 3.0)),
        Box::new(TaperedCapsule::new(0.5, 0.6, 0.3).scaled_exact(Vector::new(2.0, 1.0, 0.5))),
        Box::new(TaperedCylinder::new(0.5, 0.6, 0.3).scaled_exact(Vector::new(2.0, 1.0, 0.5))),
    ];
    for shape in &shapes {
        let support = shape.as_support_map().unwrap();
        for dir in directions(200) {
            let on = support.local_support_point(dir);
            for depth in [1.0, 0.1, 0.001] {
                let proj = shape.project_local_point(on + dir * depth, true);
                assert!(!proj.is_inside);
                near((proj.point - on).length(), 0.0, 2.0e-3, "outside");
                near(
                    (proj.point - (on + dir * depth)).length(),
                    depth,
                    1.0e-4,
                    "distance",
                );
            }
            let inside = on * 0.9;
            assert!(shape.contains_local_point(inside));
            let proj = shape.project_local_point(inside, false);
            assert!(proj.is_inside);
            let depth = (proj.point - inside).length();
            let out = (proj.point - inside) / depth;
            assert!(shape.contains_local_point(inside + out * depth * 0.999));
            assert!(!shape.contains_local_point(inside + out * depth * 1.001));
            // Nothing on the surface is nearer than the projection.
            for u in directions(1000) {
                let ray = Ray::new(inside, u);
                let nearby = shape.cast_local_ray(&ray, 100.0, false).unwrap();
                assert!(
                    depth <= nearby + 1.0e-3,
                    "{depth}, but {nearby} along {u:?}"
                );
            }
        }
    }
}

#[test]
fn ellipsoid_contacts_are_smooth() {
    let egg = ellipsoid(1.0, 0.5, 2.0);
    let floor = Cuboid::new(Vector::new(50.0, 0.5, 50.0));
    let plane = HalfSpace::new(Vector::Y);
    for axis in directions(100) {
        for angle in [0.0, 0.4, 1.3] {
            let turn = Rotation::from_axis_angle(axis, angle);
            let down = turn.inverse() * -Vector::Y;
            let low = -(turn * egg.local_support_point(down)).y;
            for depth in [-0.005, 0.002, 0.02] {
                let at = Pose::from_parts(Vector::new(0.0, 0.5 + low - depth, 0.0), turn);
                let m = manifold(&at, &floor, &egg, 0.05);
                near_vec(m.local_n1, Vector::Y, 2.0e-3, "normal on the box");
                near(deepest(&m), -depth, 1.0e-4, "depth in the box");
                let m = manifold(
                    &Pose::from_parts(Vector::Y * (low - depth), turn),
                    &plane,
                    &egg,
                    0.05,
                );
                near(deepest(&m), -depth, 1.0e-5, "depth in the plane");
            }
        }
    }
}

#[test]
fn elliptic_capsule_lies_on_its_flank_and_cylinder_on_its_cap() {
    let plane = HalfSpace::new(Vector::Y);
    let pill = TaperedCapsule::new(1.0, 0.3, 0.3).scaled_exact(Vector::new(1.0, 1.0, 2.0));
    let lying = Pose::from_parts(
        Vector::Y * 0.299,
        Rotation::from_axis_angle(Vector::Z, PI / 2.0),
    );
    let m = manifold(&lying, &plane, &pill, 0.02);
    assert_eq!(m.points.len(), 2);
    for pt in &m.points {
        near(pt.dist, -0.001, 1.0e-5, "flank");
    }
    let puck: ScaledTaperedCylinder =
        TaperedCylinder::new(0.5, 0.5, 0.4).scaled_exact(Vector::new(3.0, 1.0, 1.0));
    let floor = Cuboid::new(Vector::new(50.0, 0.5, 50.0));
    let m = manifold(
        &Pose::from_parts(Vector::Y * 0.999, Rotation::IDENTITY),
        &floor,
        &puck,
        0.02,
    );
    assert!(m.points.len() >= 4);
    let reach = m
        .points
        .iter()
        .fold(0.0 as Real, |r, pt| r.max(pt.local_p2.x.abs()));
    near(reach, 1.5, 1.0e-3, "the cap's long axis");
}

#[test]
fn scaled_shapes_answer_pair_queries() {
    let egg = SharedShape::ellipsoid(1.0, 2.0, 3.0);
    assert_eq!(egg.shape_type(), ShapeType::ScaledTaperedCapsule);
    let ball = Ball::new(0.5);
    let at = Pose::from_translation(Vector::new(0.0, 4.0, 0.0));
    let d = query::distance(&Pose::IDENTITY, &*egg, &at, &ball).unwrap();
    near(d.distance, 1.5, 1.0e-4, "distance");
    let hit = query::cast_shapes(
        &Pose::IDENTITY,
        Vector::ZERO,
        &*egg,
        &at,
        -Vector::Y,
        &ball,
        query::ShapeCastOptions::with_max_time_of_impact(10.0),
    )
    .unwrap()
    .unwrap();
    near(hit.time_of_impact, 1.5, 1.0e-3, "shape cast");
    assert!(
        !query::intersection_test(&Pose::IDENTITY, &*egg, &at, &ball)
            .unwrap()
            .intersecting
    );

    // Scaling again composes.
    let twice = egg.scale_dyn(Vector::new(2.0, 1.0, 1.0), 10).unwrap();
    near_vec(
        twice.compute_local_aabb().maxs,
        Vector::new(2.0, 2.0, 3.0),
        1.0e-6,
        "scaled twice",
    );
}

#[cfg(feature = "serde-serialize")]
#[test]
fn new_shapes_survive_serialization() {
    for shape in [
        SharedShape::round_tapered_cylinder(0.5, 0.4, 0.2, 0.1),
        SharedShape::ellipsoid(1.0, 2.0, 3.0),
        SharedShape::new(
            TaperedCylinder::new(0.5, 0.4, 0.2).scaled_exact(Vector::new(1.0, 2.0, 3.0)),
        ),
    ] {
        let text = serde_json::to_string(&shape).unwrap();
        let back: SharedShape = serde_json::from_str(&text).unwrap();
        assert_eq!(back.shape_type(), shape.shape_type());
        assert_eq!(back.compute_local_aabb(), shape.compute_local_aabb());
    }
}

#[test]
fn interior_projection_finds_the_nearest_cap_and_ellipsoid_point() {
    let cylinder = TaperedCylinder::new(0.5, 0.6, 0.3)
        .scaled_exact(Vector::new(2.0, 1.0, 0.5));
    let p = Vector::new(0.1, 0.45, 0.0);
    let cap = cylinder.project_local_point(p, false);
    assert!(cap.is_inside);
    near_vec(cap.point, Vector::new(0.1, 0.5, 0.0), 1.0e-5, "flat cap");

    // An inward step smaller than the minimum radius of curvature (1/3)
    // has a unique nearest point, even off the principal axes.
    let shape = ellipsoid(1.0, 2.0, 3.0);
    let center = shape.project_local_point(Vector::ZERO, false);
    near_vec(center.point.abs(), Vector::X, 1.0e-5, "shortest axis");
    let q = Vector::new(0.6, 1.6, 0.0);
    let n = Vector::new(0.6, 0.4, 0.0).normalize();
    let hit = shape.project_local_point(q - 0.1 * n, false);
    assert!(hit.is_inside);
    near_vec(hit.point, q, 1.0e-5, "ellipsoid normal");
}
