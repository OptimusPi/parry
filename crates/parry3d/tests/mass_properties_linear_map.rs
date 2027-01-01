//! Fixed-mass mass properties under non-uniform scale / linear maps.

use parry3d::mass_properties::MassProperties;
use parry3d::math::{Matrix, Rotation, Vector};
use parry3d::shape::{Cuboid, Shape};

fn sorted(v: Vector) -> [f32; 3] {
    let mut a = [v.x, v.y, v.z];
    a.sort_by(|x, y| x.partial_cmp(y).unwrap());
    a
}

fn approx(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
    a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= eps)
}

#[test]
fn fixed_mass_cube_scaled_2_1_1() {
    let mp = MassProperties::new(Vector::ZERO, 1.0, Vector::new(1.0, 1.0, 1.0));
    let out = mp.scaled_fixed_mass(Vector::new(2.0, 1.0, 1.0));
    let inertia = out.reconstruct_inertia_matrix();
    println!("cube [1,1,1] * [2,1,1] -> principal {:?}, tensor diag [{}, {}, {}]",
        out.principal_inertia(), inertia.x_axis.x, inertia.y_axis.y, inertia.z_axis.z);
    assert!((out.mass() - 1.0).abs() < 1e-6);
    assert!((inertia.x_axis.x - 1.0).abs() < 1e-5);
    assert!((inertia.y_axis.y - 2.5).abs() < 1e-5);
    assert!((inertia.z_axis.z - 2.5).abs() < 1e-5);
}

#[test]
fn locked_x_axis_survives_scale() {
    let mp = MassProperties::new(Vector::ZERO, 1.0, Vector::new(0.0, 2.0, 4.0));
    let out = mp.scaled_fixed_mass(Vector::new(1.0, 2.0, 1.0));
    let inv = out.reconstruct_inverse_inertia_matrix();
    println!("[0,2,4] * [1,2,1] -> principal {:?}, inv tensor {:?}", out.principal_inertia(), inv);
    // Zero inverse inertia along X: torque about X produces no angular acceleration.
    let ang_acc = inv * Vector::X;
    assert!(ang_acc.length() < 1e-6, "{ang_acc:?}");
    // Y is untouched by a Y scale (I_y = ∫ x²+z²).
    assert!((1.0 / inv.y_axis.y - 2.0).abs() < 1e-4);
}

#[test]
fn matches_scaled_cuboid_geometry() {
    // Fixed-mass transform of a unit cube must equal the inertia of the scaled box at the same mass.
    let unit = Cuboid::new(Vector::splat(0.5)).mass_properties(1.0);
    let scale = Vector::new(3.0, 0.5, 2.0);
    let mapped = unit.scaled_fixed_mass(scale);
    let mut truth = Cuboid::new(scale * 0.5).mass_properties(1.0);
    truth.set_mass(1.0, true);
    println!("mapped {:?} truth {:?}", mapped.principal_inertia(), truth.principal_inertia());
    assert!(approx(sorted(mapped.principal_inertia()), sorted(truth.principal_inertia()), 1e-5));
}

#[test]
fn rotated_frame_and_reflection_match_rotated_geometry() {
    // Box authored with a rotated principal frame, then reflected+scaled. Compare with direct tensor math.
    let rot = Rotation::from_axis_angle(Vector::new(1.0, 2.0, 3.0).normalize(), 0.7);
    let mp = MassProperties::with_principal_inertia_frame(Vector::new(0.1, -0.2, 0.3), 2.0, Vector::new(1.0, 2.0, 2.5), rot);
    let a = Matrix::from_diagonal(Vector::new(-1.5, 1.0, 0.75));
    let out = mp.transform_by_linear_map(&a);
    let i = mp.reconstruct_inertia_matrix();
    let tr = i.x_axis.x + i.y_axis.y + i.z_axis.z;
    let c = Matrix::from_diagonal(Vector::splat(tr * 0.5)) - i;
    let c2 = a * c * a.transpose();
    let tr2 = c2.x_axis.x + c2.y_axis.y + c2.z_axis.z;
    let expected = Matrix::from_diagonal(Vector::splat(tr2)) - c2;
    let got = out.reconstruct_inertia_matrix();
    println!("rotated+reflected got {got:?}\nexpected {expected:?}");
    for (g, e) in got.to_cols_array().iter().zip(expected.to_cols_array().iter()) {
        assert!((g - e).abs() < 1e-4, "{g} vs {e}");
    }
    assert!((out.local_com - Vector::new(-0.15, -0.2, 0.225)).length() < 1e-6);
    assert!((out.mass() - 2.0).abs() < 1e-6);
}

#[test]
fn locked_axis_in_rotated_frame_stays_locked() {
    let rot = Rotation::from_axis_angle(Vector::Z, 0.5);
    let mp = MassProperties::with_principal_inertia_frame(Vector::ZERO, 1.0, Vector::new(0.0, 2.0, 4.0), rot);
    let a = Matrix::from_diagonal(Vector::new(1.0, 2.0, 1.0));
    let out = mp.transform_by_linear_map(&a);
    let inv = out.reconstruct_inverse_inertia_matrix();
    // Locked direction maps as cof(A)·u.
    let u = Matrix::from_quat(rot).col(0);
    let cof = Matrix::from_cols(a.y_axis.cross(a.z_axis), a.z_axis.cross(a.x_axis), a.x_axis.cross(a.y_axis));
    let locked = (cof * u).normalize();
    println!("rotated locked: principal {:?}, inv*locked {:?}", out.principal_inertia(), inv * locked);
    assert!((inv * locked).length() < 1e-6);
    assert_eq!(out.principal_inertia().to_array().iter().filter(|v| **v == 0.0).count(), 1);
}

#[test]
fn lock_axes_in_rotated_frame() {
    // Lock a direction that is not a principal axis: result is P I P on the complement.
    let rot = Rotation::from_axis_angle(Vector::Z, 0.5);
    let mp = MassProperties::with_principal_inertia_frame(Vector::ZERO, 1.0, Vector::new(1.0, 2.0, 4.0), rot);
    let d = Vector::new(1.0, 1.0, 0.0).normalize();
    let out = mp.lock_axes(&[d]);
    let inv = out.reconstruct_inverse_inertia_matrix();
    let t = mp.reconstruct_inertia_matrix();
    let p = Matrix::IDENTITY - Matrix::from_cols(d * d.x, d * d.y, d * d.z);
    let expected = p * t * p;
    let got = out.reconstruct_inertia_matrix();
    println!("lock_axes rotated: principal {:?}, inv*d {:?}", out.principal_inertia(), inv * d);
    assert!((inv * d).length() < 1e-6);
    assert_eq!(out.principal_inertia().to_array().iter().filter(|v| **v == 0.0).count(), 1);
    for (g, e) in got.to_cols_array().iter().zip(expected.to_cols_array().iter()) {
        assert!((g - e).abs() < 1e-5, "{g} vs {e}");
    }
}
