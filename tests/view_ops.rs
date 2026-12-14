use approx::assert_relative_eq;
use stack_algebra::{
    matmul_view_into, matrix, matvec_view, Map, MapMut, Matrix, MatrixRead, MatrixWrite,
    StrideAxis, StridedMap, StridedMapMut, ViewError,
};

#[test]
fn view_matvec_matches_owned_matrix() {
    let storage = [1.0_f64, 4.0, 2.0, 5.0, 3.0, 6.0];
    let view = Map::<2, 3, _>::from_slice(&storage).unwrap();
    let vector = matrix![2.0_f64; 3.0; 4.0];

    let actual = matvec_view(&view, &vector);
    let expected = view.to_matrix().matvec(&vector);
    assert_relative_eq!(actual, expected, epsilon = 1e-12, max_relative = 1e-12);
}

#[test]
fn strided_views_matmul_without_repacking_inputs() {
    let lhs_storage = [1.0_f64, 2.0, 99.0, 3.0, 4.0, 88.0];
    let rhs_storage = [5.0_f64, 6.0, 7.0, 8.0];
    let lhs = StridedMap::<2, 2, _>::from_slice(&lhs_storage, 1, 3).unwrap();
    let rhs = Map::<2, 2, _>::from_slice(&rhs_storage).unwrap();
    let mut actual = stack_algebra::Matrix::<2, 2, f64>::zeros();

    matmul_view_into(&lhs, &rhs, &mut actual);

    let expected = lhs.to_matrix() * rhs.to_matrix();
    assert_relative_eq!(actual, expected, epsilon = 1e-12, max_relative = 1e-12);
}

#[test]
fn mapped_views_preserve_buffer_boundaries_and_mutation() {
    let storage = [1, 4, 2, 5, 3, 6, 99];
    let mapped = Map::<2, 3, _>::from_slice(&storage).unwrap();
    assert_eq!(mapped.as_slice(), &storage[..6]);
    assert_eq!(mapped[(1, 2)], 6);
    assert_eq!(mapped.at::<1, 2>(), &6);
    assert_eq!(mapped.get(2, 0), None);
    assert_eq!(mapped.get(0, 3), None);
    assert!(matches!(
        Map::<3, 3, _>::from_slice(&storage),
        Err(ViewError::BufferTooShort {
            required: 9,
            available: 7,
        })
    ));

    let mut mutable_storage = storage;
    {
        let mut mapped = MapMut::<2, 3, _>::from_slice(&mut mutable_storage).unwrap();
        *mapped.get_mut(1, 1).unwrap() = 50;
        mapped[(0, 2)] = 30;
        *mapped.at_mut::<0, 0>() = 10;

        let read_only = mapped.as_map();
        assert_eq!(read_only.to_matrix(), matrix![10, 2, 30; 4, 50, 6]);
    }
    assert_eq!(mutable_storage, [10, 4, 2, 50, 30, 6, 99]);

    let mut too_short = [0_i32; 5];
    assert!(matches!(
        MapMut::<2, 3, _>::from_slice(&mut too_short),
        Err(ViewError::BufferTooShort {
            required: 6,
            available: 5,
        })
    ));

    let empty: [u8; 0] = [];
    assert!(matches!(
        Map::<{ usize::MAX }, 2, _>::from_slice(&empty),
        Err(ViewError::SizeOverflow)
    ));

    let mut empty: [u8; 0] = [];
    assert!(matches!(
        MapMut::<{ usize::MAX }, 2, _>::from_slice(&mut empty),
        Err(ViewError::SizeOverflow)
    ));
}

#[test]
fn strided_mapped_views_validate_layout_and_reborrow_safely() {
    let storage = [1, 2, 3, 99, 4, 5, 6, 88];
    let mapped = StridedMap::<2, 3, _>::from_slice(&storage, 4, 1).unwrap();
    assert_eq!(mapped.to_matrix(), matrix![1, 2, 3; 4, 5, 6]);
    assert_eq!(mapped.at::<1, 2>(), &6);
    assert_eq!(mapped.as_slice(), &storage[..7]);
    assert_eq!(mapped.get(2, 0), None);
    assert_eq!(mapped.get(0, 3), None);

    let mut mutable_storage = storage;
    {
        let mut mapped = StridedMapMut::<2, 3, _>::from_slice(&mut mutable_storage, 4, 1).unwrap();
        *mapped.get_mut(1, 2).unwrap() = 60;
        mapped[(0, 1)] = 20;
        *mapped.at_mut::<0, 0>() = 10;

        let read_only = mapped.as_map();
        assert_eq!(read_only.to_matrix(), matrix![10, 20, 3; 4, 5, 60]);
    }
    assert_eq!(mutable_storage, [10, 20, 3, 99, 4, 5, 60, 88]);

    assert!(matches!(
        StridedMap::<2, 3, _>::from_slice(&storage[..6], 4, 1),
        Err(ViewError::BufferTooShort {
            required: 7,
            available: 6,
        })
    ));
    assert!(matches!(
        StridedMap::<2, 1, _>::from_slice(&storage, 0, 1),
        Err(ViewError::ZeroStride {
            axis: StrideAxis::Inner,
        })
    ));
    assert!(matches!(
        StridedMap::<1, 2, _>::from_slice(&storage, 1, 0),
        Err(ViewError::ZeroStride {
            axis: StrideAxis::Outer,
        })
    ));
    assert!(matches!(
        StridedMap::<2, 2, _>::from_slice(&storage, usize::MAX, 1),
        Err(ViewError::SizeOverflow)
    ));

    let mut mutable_storage = storage;
    assert!(matches!(
        StridedMapMut::<1, 2, _>::from_slice(&mut mutable_storage, 1, 0),
        Err(ViewError::ZeroStride {
            axis: StrideAxis::Outer,
        })
    ));
}

#[test]
fn block_views_update_only_their_declared_region() {
    let mut matrix = Matrix::<3, 4, i32>::from_rows([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]);
    let block = matrix.block::<2, 2>(1, 1).unwrap();
    assert_eq!(block.to_matrix(), matrix![6, 7; 10, 11]);
    assert_eq!(block.get(2, 0), None);
    assert!(matrix.block::<2, 2>(2, 3).is_none());
    assert!(matrix.block::<1, 1>(usize::MAX, 0).is_none());

    {
        let mut block = matrix.block_mut::<2, 2>(1, 1).unwrap();
        *block.get_mut(0, 1).unwrap() = 70;
        block[(1, 0)] = 100;
        assert_eq!(block.to_matrix(), matrix![6, 70; 100, 11]);
    }
    assert_eq!(matrix, matrix![1, 2, 3, 4; 5, 6, 70, 8; 9, 100, 11, 12]);
}

#[test]
fn row_and_column_views_reborrow_without_crossing_storage() {
    let mut matrix = Matrix::<3, 3, i32>::from_rows([[1, 2, 3], [4, 5, 6], [7, 8, 9]]);
    let row = matrix.row(1);
    assert_eq!([row[0], row[1], row[2]], [4, 5, 6]);
    let column = matrix.column(2);
    assert_eq!([column[0], column[1], column[2]], [3, 6, 9]);

    {
        let row = matrix.row_mut(1);
        row[0] = 40;
        row[2] = 60;
    }
    {
        let column = matrix.column_mut(1);
        column[0] = 20;
        column[2] = 80;
    }

    assert_eq!(matrix, matrix![1, 20, 3; 40, 5, 60; 7, 80, 9]);
}

#[test]
fn unified_products_accept_owned_and_borrowed_storage() {
    use stack_algebra::{MatrixRead, MatrixWrite};

    let lhs = matrix![1.0_f32, 2.0; 3.0, 4.0];
    let rhs = matrix![5.0_f32, 6.0; 7.0, 8.0];
    let backing = matrix![99.0_f32, 5.0, 6.0; 99.0, 7.0, 8.0];
    let block = backing.block_at::<2, 2, 0, 1>();
    let expected = lhs * rhs;
    assert_eq!(lhs * &block, expected);
    assert_eq!(&block * lhs, rhs * lhs);
    let padded = [5.0_f32, 6.0, 99.0, 7.0, 8.0, 88.0];
    let strided = StridedMap::<2, 2, _>::from_slice(&padded, 3, 1).unwrap();
    assert_eq!(lhs * &strided, expected);

    let mut destination = Matrix::<3, 3>::from_rows([[99.; 3]; 3]);
    lhs.mul_into(&block, &mut destination.block_mut_at::<2, 2, 1, 1>());
    assert_eq!(
        destination,
        matrix![99.0_f32, 99.0, 99.0; 99.0, 19.0, 22.0; 99.0, 43.0, 50.0]
    );
    block.mul_into(&lhs, &mut destination.block_mut_at::<2, 2, 1, 1>());
    assert_eq!(destination.block_at::<2, 2, 1, 1>().to_matrix(), rhs * lhs);

    let mut data = padded;
    let mut mapped = StridedMapMut::<2, 2, _>::from_slice(&mut data, 3, 1).unwrap();
    mapped.left_mul_in_place(&lhs);
    assert_eq!(mapped.to_matrix(), expected);
    mapped.right_mul_in_place(&rhs);
    assert_eq!(mapped.to_matrix(), expected * rhs);
    assert_eq!(data[2], 99.0);
    assert_eq!(data[5], 88.0);
}

#[test]
#[allow(clippy::op_ref)] // Exercise every owned/shared-reference operator combination.
fn rectangular_products_cover_every_builtin_storage_pair() {
    let lhs = matrix![1_i32, 2, 3; 4, 5, 6];
    let rhs = matrix![1_i32, 2, 3, 4; 5, 6, 7, 8; 9, 10, 11, 12];
    let expected = matrix![38_i32, 44, 50, 56; 83, 98, 113, 128];
    let mut lhs_parent = Matrix::<4, 5, i32>::from_rows([[97; 5]; 4]);
    let mut rhs_parent = Matrix::<5, 6, i32>::from_rows([[98; 6]; 5]);
    lhs_parent.block_mut_at::<2, 3, 1, 1>().copy_from(&lhs);
    rhs_parent.block_mut_at::<3, 4, 1, 1>().copy_from(&rhs);
    let lhs_parent_before = lhs_parent;
    let rhs_parent_before = rhs_parent;
    let mut lhs_column_major = [1, 4, 2, 5, 3, 6];
    let mut rhs_column_major = [1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12];
    let mut lhs_padded = [1, 2, 3, 99, 4, 5, 6, 88];
    let mut rhs_padded = [1, 5, 9, 99, 2, 6, 10, 99, 3, 7, 11, 99, 4, 8, 12, 99];

    macro_rules! assert_products {
        ($left:expr, $right:expr) => {{
            {
                let left = $left;
                let right = $right;
                assert_eq!(&left * &right, expected);
                assert_eq!(&left * right, expected);
            }
            {
                let left = $left;
                let right = $right;
                assert_eq!(left * &right, expected);
            }
            {
                let left = $left;
                let right = $right;
                assert_eq!(left * right, expected);
            }
        }};
    }
    macro_rules! assert_right_storage {
        ($left:expr) => {{
            assert_products!($left, rhs);
            assert_products!($left, rhs_parent.block_at::<3, 4, 1, 1>());
            assert_products!($left, rhs_parent.block_mut_at::<3, 4, 1, 1>());
            assert_products!(
                $left,
                Map::<3, 4, _>::from_slice(&rhs_column_major).unwrap()
            );
            assert_products!(
                $left,
                MapMut::<3, 4, _>::from_slice(&mut rhs_column_major).unwrap()
            );
            assert_products!(
                $left,
                StridedMap::<3, 4, _>::from_slice(&rhs_padded, 1, 4).unwrap()
            );
            assert_products!(
                $left,
                StridedMapMut::<3, 4, _>::from_slice(&mut rhs_padded, 1, 4).unwrap()
            );
        }};
    }
    assert_right_storage!(lhs);
    assert_right_storage!(lhs_parent.block_at::<2, 3, 1, 1>());
    assert_right_storage!(lhs_parent.block_mut_at::<2, 3, 1, 1>());
    assert_right_storage!(Map::<2, 3, _>::from_slice(&lhs_column_major).unwrap());
    assert_right_storage!(MapMut::<2, 3, _>::from_slice(&mut lhs_column_major).unwrap());
    assert_right_storage!(StridedMap::<2, 3, _>::from_slice(&lhs_padded, 4, 1).unwrap());
    assert_right_storage!(StridedMapMut::<2, 3, _>::from_slice(&mut lhs_padded, 4, 1).unwrap());

    assert_eq!(lhs_parent, lhs_parent_before);
    assert_eq!(rhs_parent, rhs_parent_before);
    assert_eq!(lhs_column_major, [1, 4, 2, 5, 3, 6]);
    assert_eq!(rhs_column_major, [1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12]);
    assert_eq!(lhs_padded, [1, 2, 3, 99, 4, 5, 6, 88]);
    assert_eq!(
        rhs_padded,
        [1, 5, 9, 99, 2, 6, 10, 99, 3, 7, 11, 99, 4, 8, 12, 99]
    );
}

#[test]
fn rectangular_in_place_products_preserve_each_layout_and_its_neighbors() {
    let lhs = matrix![1_i32, 2; 3, 4];
    let rhs = matrix![2_i32, 0, 1; 1, -1, 0; 0, 3, 2];
    let source = matrix![1_i32, 2, 3; 4, 5, 6];
    let expected_left = matrix![9_i32, 12, 15; 19, 26, 33];
    let expected_both = matrix![30_i32, 33, 39; 64, 73, 85];
    let mut owned = source;
    owned.left_mul_in_place(&lhs);
    assert_eq!(owned, expected_left);
    owned.right_mul_in_place(&rhs);
    assert_eq!(owned, expected_both);

    let mut parent = Matrix::<4, 5, i32>::from_rows([[99; 5]; 4]);
    {
        let mut block = parent.block_mut_at::<2, 3, 1, 1>();
        block.copy_from(&source);
        block.left_mul_in_place(&lhs);
        assert_eq!(block.to_matrix(), expected_left);
        block.right_mul_in_place(&rhs);
        assert_eq!(block.to_matrix(), expected_both);
    }
    assert_eq!(
        parent,
        matrix![99, 99, 99, 99, 99; 99, 30, 33, 39, 99; 99, 64, 73, 85, 99; 99, 99, 99, 99, 99]
    );

    let mut contiguous = [1, 4, 2, 5, 3, 6, 99];
    {
        let mut mapped = MapMut::<2, 3, _>::from_slice(&mut contiguous).unwrap();
        mapped.left_mul_in_place(&lhs);
        assert_eq!(mapped.to_matrix(), expected_left);
        mapped.right_mul_in_place(&rhs);
        assert_eq!(mapped.to_matrix(), expected_both);
    }
    assert_eq!(contiguous, [30, 64, 33, 73, 39, 85, 99]);

    let mut padded = [1, 2, 3, 99, 4, 5, 6, 88];
    {
        let mut mapped = StridedMapMut::<2, 3, _>::from_slice(&mut padded, 4, 1).unwrap();
        mapped.left_mul_in_place(&lhs);
        assert_eq!(mapped.to_matrix(), expected_left);
        mapped.right_mul_in_place(&rhs);
        assert_eq!(mapped.to_matrix(), expected_both);
    }
    assert_eq!(padded, [30, 33, 39, 99, 64, 73, 85, 88]);
}

#[test]
fn in_place_products_reject_overlapping_storage_before_writing() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    let twice = matrix![2_i32, 0; 0, 2];
    for multiply_on_left in [true, false] {
        let mut storage = [1, 2, 3];
        let mut view = StridedMapMut::<2, 2, _>::from_slice(&mut storage, 1, 1).unwrap();
        // Overlapping maps remain valid for element-at-a-time access.
        *view.at_mut::<0, 1>() = 5;
        assert_eq!(*view.at::<1, 0>(), 5);
        *view.at_mut::<1, 0>() = 2;
        assert_eq!(&view * twice, matrix![2, 4; 4, 6]);
        let result = catch_unwind(AssertUnwindSafe(|| {
            if multiply_on_left {
                view.left_mul_in_place(&twice);
            } else {
                view.right_mul_in_place(&twice);
            }
        }));
        assert!(result.is_err());
        assert_eq!(storage, [1, 2, 3]);
    }
}

struct CustomStorage<const M: usize, const N: usize>(Matrix<M, N, i32>);

impl<const M: usize, const N: usize> MatrixRead<M, N, i32> for CustomStorage<M, N> {
    fn get(&self, row: usize, column: usize) -> Option<&i32> {
        MatrixRead::get(&self.0, row, column)
    }
}

impl<const M: usize, const N: usize> MatrixWrite<M, N, i32> for CustomStorage<M, N> {
    fn get_mut(&mut self, row: usize, column: usize) -> Option<&mut i32> {
        MatrixWrite::get_mut(&mut self.0, row, column)
    }
}

#[test]
fn custom_storage_must_opt_in_to_nonempty_in_place_products() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    let source = matrix![1_i32, 2; 3, 4];
    let mut custom = CustomStorage(source);
    assert!(catch_unwind(AssertUnwindSafe(|| custom.left_mul_in_place(&source))).is_err());
    assert_eq!(custom.0, source);
    assert!(catch_unwind(AssertUnwindSafe(|| custom.right_mul_in_place(&source))).is_err());
    assert_eq!(custom.0, source);

    let mut empty = CustomStorage(Matrix::<0, 2, i32>::zeros());
    empty.left_mul_in_place(&Matrix::<0, 0, i32>::zeros());
    empty.right_mul_in_place(&source);
    let mut empty = CustomStorage(Matrix::<2, 0, i32>::zeros());
    empty.left_mul_in_place(&source);
    empty.right_mul_in_place(&Matrix::<0, 0, i32>::zeros());
}

#[test]
fn strided_nonoverlap_check_matches_enumerated_coordinate_addresses() {
    fn check<const M: usize, const N: usize>() {
        for inner in 1..=6 {
            for outer in 1..=6 {
                let mut storage = [0_i32; 64];
                let view =
                    StridedMapMut::<M, N, _>::from_slice(&mut storage, inner, outer).unwrap();
                let mut seen = [false; 64];
                let mut distinct = true;
                for column in 0..N {
                    for row in 0..M {
                        let offset = row * inner + column * outer;
                        distinct &= !seen[offset];
                        seen[offset] = true;
                    }
                }
                assert_eq!(
                    view.has_nonoverlapping_elements(),
                    distinct,
                    "shape {M}x{N}, strides ({inner}, {outer})"
                );
            }
        }
    }
    check::<0, 4>();
    check::<4, 0>();
    check::<1, 1>();
    check::<1, 4>();
    check::<4, 1>();
    check::<2, 2>();
    check::<2, 3>();
    check::<3, 2>();
    check::<3, 3>();
    check::<4, 4>();
}

#[test]
fn empty_products_overwrite_zero_inner_results_and_preserve_empty_outputs() {
    let lhs = StridedMap::<2, 0, i32>::from_slice(&[], usize::MAX, 0).unwrap();
    let rhs = Map::<0, 3, i32>::from_slice(&[]).unwrap();
    assert_eq!(&lhs * &rhs, Matrix::<2, 3, i32>::zeros());
    let mut output = [99_i32; 7];
    lhs.mul_into(
        &rhs,
        &mut MapMut::<2, 3, _>::from_slice(&mut output).unwrap(),
    );
    assert_eq!(output, [0, 0, 0, 0, 0, 0, 99]);

    let lhs = Map::<2, 0, i32>::from_slice(&[]).unwrap();
    let mut rhs_storage = [];
    let rhs = MapMut::<0, 3, i32>::from_slice(&mut rhs_storage).unwrap();
    let mut output = [99_i32; 7];
    lhs.mul_into(
        &rhs,
        &mut MapMut::<2, 3, _>::from_slice(&mut output).unwrap(),
    );
    assert_eq!(output, [0, 0, 0, 0, 0, 0, 99]);

    let matrix = matrix![1_i32, 2, 3; 4, 5, 6];
    let mut padding = [77_i32];
    let mut zero_columns =
        StridedMapMut::<3, 0, _>::from_slice(&mut padding, 0, usize::MAX).unwrap();
    assert_eq!(matrix * &zero_columns, Matrix::<2, 0, i32>::zeros());
    zero_columns.left_mul_in_place(&Matrix::<3, 3, i32>::zeros());
    zero_columns.right_mul_in_place(&Matrix::<0, 0, i32>::zeros());
    assert_eq!(padding, [77]);

    let zero_rows = StridedMap::<0, 2, i32>::from_slice(&[], 0, 0).unwrap();
    assert_eq!(&zero_rows * matrix, Matrix::<0, 3, i32>::zeros());
    let mut padding = [88_i32];
    zero_rows.mul_into(
        &matrix,
        &mut MapMut::<0, 3, _>::from_slice(&mut padding).unwrap(),
    );
    assert_eq!(padding, [88]);
}

#[test]
fn mutable_contiguous_hints_preserve_alignment_identity_and_empty_storage() {
    #[derive(Debug, PartialEq)]
    #[repr(align(64))]
    struct Aligned(u8);
    let mut storage = [Aligned(1), Aligned(2), Aligned(3), Aligned(4), Aligned(99)];
    let original_pointer = storage.as_ptr();
    {
        let mut view = MapMut::<2, 2, _>::from_slice(&mut storage).unwrap();
        assert_eq!(
            view.as_contiguous_matrix().unwrap().as_slice().as_ptr(),
            original_pointer
        );
        let matrix = view.as_contiguous_matrix_mut().unwrap();
        assert_eq!(matrix.as_slice().as_ptr(), original_pointer);
        matrix[(1, 1)].0 = 40;
    }
    {
        let mut view = StridedMapMut::<2, 2, _>::from_slice(&mut storage, 1, 2).unwrap();
        let matrix = view.as_contiguous_matrix_mut().unwrap();
        assert_eq!(matrix.as_slice().as_ptr(), original_pointer);
        matrix[(0, 1)].0 = 30;
    }
    assert_eq!(
        storage,
        [
            Aligned(1),
            Aligned(2),
            Aligned(30),
            Aligned(40),
            Aligned(99)
        ]
    );
    let mut empty: [Aligned; 0] = [];
    let mut view = MapMut::<3, 0, _>::from_slice(&mut empty).unwrap();
    assert!(view
        .as_contiguous_matrix_mut()
        .unwrap()
        .as_slice()
        .is_empty());

    #[derive(Clone, Copy)]
    #[repr(align(64))]
    struct AlignedZst;
    let mut zsts = [AlignedZst; 6];
    let mut view = StridedMapMut::<2, 3, _>::from_slice(&mut zsts, 1, 2).unwrap();
    let matrix = view.as_contiguous_matrix_mut().unwrap();
    assert_eq!(matrix.as_slice().len(), 6);
    assert_eq!(matrix.as_slice().as_ptr().align_offset(64), 0);
    *matrix.at_mut::<1, 2>() = AlignedZst;
}

#[test]
fn triangular_prefix_product_retains_all_output_columns() {
    let lhs = matrix![1.0_f32, 2.0; 3.0, 4.0];
    let upper = matrix![2.0_f32, 1.0, 7.0; 0.0, 3.0, 8.0; 0.0, 0.0, 9.0];
    let full = matrix![1.0_f32, 2.0, 0.0; 3.0, 4.0, 0.0];
    let mut actual = Matrix::<2, 3>::zeros();
    upper
        .upper_triangular()
        .premul_prefix_into(&lhs, &mut actual);
    assert_eq!(actual, full * upper);
}

#[test]
fn triangular_split_product_skips_disjoint_structural_zeros() {
    let lhs = matrix![2.0_f32, 3.0; 4.0, 5.0];
    let full = matrix![0.0_f32, 2.0, 0.0, 3.0; 0.0, 4.0, 0.0, 5.0];
    let upper = matrix![1.0_f32, 2.0, 3.0, 4.0; 0.0, 5.0, 6.0, 7.0; 0.0, 0.0, 8.0, 9.0; 0.0, 0.0, 0.0, 10.0];
    let mut actual = Matrix::<2, 4>::zeros();
    upper
        .upper_triangular()
        .premul_split_into::<2, 2, 1, 1, 3>(&lhs, &mut actual);
    assert_eq!(actual, full * upper);
}

#[test]
fn bounded_marginal_matches_full_scratch() {
    use stack_algebra::covariance::{marginal, marginal_bounded, Factor, NumericalError};
    use stack_algebra::Vector;

    let observation = Factor::<5, 5>::from_fn(|row, column| {
        if row == column {
            1.0
        } else {
            0.1 * (row + column) as f32
        }
    });
    let selected = [true, false, true, false, true];
    let full = marginal(&observation, 5, 5, &selected).unwrap();
    let bounded = marginal_bounded::<5, 5, 3>(&observation, 5, 5, &selected).unwrap();
    assert_eq!(full.indices(), bounded.indices());
    assert_eq!(
        full.mahalanobis_squared(&Vector::from_array([0.2, -0.5, 0.7, 0.0, 0.0]))
            .unwrap(),
        bounded
            .mahalanobis_squared(&Vector::from_array([0.2, -0.5, 0.7]))
            .unwrap(),
    );
    assert!(matches!(
        marginal_bounded::<5, 5, 2>(&observation, 5, 5, &selected),
        Err(NumericalError::InvalidDimension)
    ));
}
