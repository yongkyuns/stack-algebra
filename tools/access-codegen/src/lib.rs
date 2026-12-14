#![no_std]

use stack_algebra::{Matrix, Vector};

#[no_mangle]
pub fn named_x(vector: &Vector<3>) -> f32 {
    vector.x
}

#[no_mangle]
pub fn indexed_x(vector: &Vector<3>) -> f32 {
    vector[0]
}

#[no_mangle]
pub fn const_x(vector: &Vector<3>) -> f32 {
    *vector.at::<0, 0>()
}

#[no_mangle]
pub fn named_z_write(vector: &mut Vector<3>, value: f32) {
    vector.z = value;
}

#[no_mangle]
pub fn indexed_z_write(vector: &mut Vector<3>, value: f32) {
    vector[2] = value;
}

#[no_mangle]
pub fn const_z_write(vector: &mut Vector<3>, value: f32) {
    *vector.at_mut::<2, 0>() = value;
}

#[no_mangle]
pub fn indexed_matrix(matrix: &Matrix<3, 4>) -> f32 {
    matrix[(1, 2)]
}

#[no_mangle]
pub fn const_matrix(matrix: &Matrix<3, 4>) -> f32 {
    *matrix.at::<1, 2>()
}
