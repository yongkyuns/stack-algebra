#![no_std]

use stack_algebra::{Block, BlockMut, Map, MapMut, Matrix, StridedMap, StridedMapMut, Vector};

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

#[no_mangle]
pub fn const_block_matrix(matrix: &Matrix<3, 4>) -> f32 {
    *matrix.block_at::<2, 2, 0, 1>().at::<1, 1>()
}

#[no_mangle]
pub fn const_row_matrix(matrix: &Matrix<3, 4>) -> f32 {
    *matrix.row_at::<1>().at::<2>()
}

#[no_mangle]
pub fn const_column_matrix(matrix: &Matrix<3, 4>) -> f32 {
    *matrix.column_at::<2>().at::<1>()
}

#[no_mangle]
pub fn indexed_matrix_write(matrix: &mut Matrix<3, 4>, value: f32) {
    matrix[(1, 2)] = value;
}

#[no_mangle]
pub fn const_block_matrix_write(matrix: &mut Matrix<3, 4>, value: f32) {
    *matrix.block_mut_at::<2, 2, 0, 1>().at_mut::<1, 1>() = value;
}

#[no_mangle]
pub fn const_row_matrix_write(matrix: &mut Matrix<3, 4>, value: f32) {
    *matrix.row_mut_at::<1>().at_mut::<2>() = value;
}

#[no_mangle]
pub fn const_column_matrix_write(matrix: &mut Matrix<3, 4>, value: f32) {
    *matrix.column_mut_at::<2>().at_mut::<1>() = value;
}

#[no_mangle]
pub fn indexed_segment_x(vector: &Vector<6>) -> f32 {
    vector[3]
}

#[no_mangle]
pub fn const_segment_x(vector: &Vector<6>) -> f32 {
    vector.segment_at::<3, 3>().x
}

#[no_mangle]
pub fn indexed_segment_z_write(vector: &mut Vector<6>, value: f32) {
    vector[5] = value;
}

#[no_mangle]
pub fn const_segment_z_write(vector: &mut Vector<6>, value: f32) {
    vector.segment_mut_at::<3, 3>().z = value;
}

#[no_mangle]
pub fn indexed_array(storage: &[f32; 12]) -> f32 {
    storage[7]
}

#[no_mangle]
pub fn const_map_array(storage: &[f32; 12]) -> f32 {
    *Map::<3, 4, _>::from_slice(storage).unwrap().at::<1, 2>()
}

#[no_mangle]
pub fn indexed_array_write(storage: &mut [f32; 12], value: f32) {
    storage[7] = value;
}

#[no_mangle]
pub fn const_map_array_write(storage: &mut [f32; 12], value: f32) {
    *MapMut::<3, 4, _>::from_slice(storage)
        .unwrap()
        .at_mut::<1, 2>() = value;
}

#[no_mangle]
pub fn indexed_strided_array(storage: &[f32; 20]) -> f32 {
    storage[12]
}

#[no_mangle]
pub fn const_strided_array(storage: &[f32; 20]) -> f32 {
    *StridedMap::<3, 4, _>::from_slice(storage, 2, 5)
        .unwrap()
        .at::<1, 2>()
}

#[no_mangle]
pub fn indexed_strided_array_write(storage: &mut [f32; 20], value: f32) {
    storage[12] = value;
}

#[no_mangle]
pub fn const_strided_array_write(storage: &mut [f32; 20], value: f32) {
    *StridedMapMut::<3, 4, _>::from_slice(storage, 2, 5)
        .unwrap()
        .at_mut::<1, 2>() = value;
}

// These views were constructed outside the function. Their offsets and lengths
// are unknown here, so local access must reuse the validated view invariant.
#[no_mangle]
pub fn prevalidated_block(block: &Block<'_, 3, 4, 2, 2, f32>) -> f32 {
    *block.at::<1, 1>()
}

#[no_mangle]
pub fn prevalidated_block_write(block: &mut BlockMut<'_, 3, 4, 2, 2, f32>, value: f32) {
    *block.at_mut::<1, 1>() = value;
}

#[no_mangle]
pub fn prevalidated_map(map: &Map<'_, 3, 4, f32>) -> f32 {
    *map.at::<1, 2>()
}

#[no_mangle]
pub fn prevalidated_map_write(map: &mut MapMut<'_, 3, 4, f32>, value: f32) {
    *map.at_mut::<1, 2>() = value;
}

#[no_mangle]
pub fn prevalidated_strided(map: &StridedMap<'_, 3, 4, f32>) -> f32 {
    *map.at::<1, 2>()
}

#[no_mangle]
pub fn prevalidated_strided_write(map: &mut StridedMapMut<'_, 3, 4, f32>, value: f32) {
    *map.at_mut::<1, 2>() = value;
}

#[no_mangle]
pub fn scale_right(matrix: &Matrix<3, 3>, alpha: f32) -> Matrix<3, 3> {
    matrix * alpha
}

#[no_mangle]
pub fn scale_left(matrix: &Matrix<3, 3>, alpha: f32) -> Matrix<3, 3> {
    alpha * matrix
}

#[cfg(feature = "robotics")]
mod robotics {
    use stack_algebra::robotics::{Point3, Rotation, RotationMatrix, Vector3};
    use stack_algebra::Matrix;

    pub enum Sensor {}
    pub enum Earth {}
    pub enum Car {}

    #[no_mangle]
    pub fn cast_unframed(vector: &Vector3<Sensor>) -> Vector3<Sensor, f64> {
        Vector3::from_vector(vector.as_vector().cast::<f64>())
    }

    #[no_mangle]
    pub fn cast_framed(vector: &Vector3<Sensor>) -> Vector3<Sensor, f64> {
        vector.cast::<f64>()
    }

    #[no_mangle]
    pub fn vector_add(vector: &mut Vector3<Sensor>, delta: Vector3<Sensor>) {
        *vector = *vector + delta;
    }

    #[no_mangle]
    pub fn vector_add_assign(vector: &mut Vector3<Sensor>, delta: Vector3<Sensor>) {
        *vector += delta;
    }

    #[no_mangle]
    pub fn point_add(point: &mut Point3<Sensor>, delta: Vector3<Sensor>) {
        *point = *point + delta;
    }

    #[no_mangle]
    pub fn point_add_assign(point: &mut Point3<Sensor>, delta: Vector3<Sensor>) {
        *point += delta;
    }

    #[no_mangle]
    pub fn vector_scale_right(vector: Vector3<Sensor>, alpha: f32) -> Vector3<Sensor> {
        vector * alpha
    }

    #[no_mangle]
    pub fn vector_scale_left(vector: Vector3<Sensor>, alpha: f32) -> Vector3<Sensor> {
        alpha * vector
    }

    #[no_mangle]
    pub fn rotation_matrix_raw(rotation: &Rotation<Earth, Sensor>) -> Matrix<3, 3> {
        rotation.matrix()
    }

    #[no_mangle]
    pub fn rotation_matrix_framed(rotation: &Rotation<Earth, Sensor>) -> Matrix<3, 3> {
        rotation.to_rotation_matrix().into_matrix()
    }

    #[no_mangle]
    pub fn cached_rotate_raw(
        rotation: &RotationMatrix<Earth, Sensor>,
        vector: Vector3<Sensor>,
    ) -> Vector3<Earth> {
        Vector3::from_vector(rotation.as_matrix() * vector.as_vector())
    }

    #[no_mangle]
    pub fn cached_rotate_framed(
        rotation: &RotationMatrix<Earth, Sensor>,
        vector: Vector3<Sensor>,
    ) -> Vector3<Earth> {
        rotation * vector
    }

    #[no_mangle]
    pub fn cached_inverse_raw(rotation: &RotationMatrix<Earth, Sensor>) -> Matrix<3, 3> {
        rotation.as_matrix().T()
    }

    #[no_mangle]
    pub fn cached_inverse_framed(rotation: &RotationMatrix<Earth, Sensor>) -> Matrix<3, 3> {
        rotation.inverse().into_matrix()
    }

    #[no_mangle]
    pub fn cached_compose_raw(
        left: &RotationMatrix<Earth, Car>,
        right: &RotationMatrix<Car, Sensor>,
    ) -> Matrix<3, 3> {
        left.as_matrix() * right.as_matrix()
    }

    #[no_mangle]
    pub fn cached_compose_framed(
        left: &RotationMatrix<Earth, Car>,
        right: &RotationMatrix<Car, Sensor>,
    ) -> Matrix<3, 3> {
        (left * right).into_matrix()
    }

    #[no_mangle]
    pub fn cached_reuse_raw(
        rotation: &Rotation<Earth, Sensor>,
        a: Vector3<Sensor>,
        b: Vector3<Sensor>,
    ) -> [Vector3<Earth>; 2] {
        let matrix = rotation.matrix();
        [
            Vector3::from_vector(matrix * a.as_vector()),
            Vector3::from_vector(matrix * b.as_vector()),
        ]
    }

    #[no_mangle]
    pub fn cached_reuse_framed(
        rotation: &Rotation<Earth, Sensor>,
        a: Vector3<Sensor>,
        b: Vector3<Sensor>,
    ) -> [Vector3<Earth>; 2] {
        let matrix = rotation.to_rotation_matrix();
        [matrix * a, matrix * b]
    }
}
