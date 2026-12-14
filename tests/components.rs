use core::mem::{align_of, size_of};
use stack_algebra::{vector, Map, MapMut, Matrix, StridedMap, StridedMapMut, Wxyz, Xy, Xyz, Xyzw};
use std::cell::Cell;

fn assert_layout<T>() {
    assert_eq!(size_of::<Xy<T>>(), size_of::<[T; 2]>());
    assert_eq!(size_of::<Xyz<T>>(), size_of::<[T; 3]>());
    assert_eq!(size_of::<Xyzw<T>>(), size_of::<[T; 4]>());
    assert_eq!(size_of::<Wxyz<T>>(), size_of::<[T; 4]>());
    assert_eq!(align_of::<Xy<T>>(), align_of::<[T; 2]>());
    assert_eq!(align_of::<Xyz<T>>(), align_of::<[T; 3]>());
    assert_eq!(align_of::<Xyzw<T>>(), align_of::<[T; 4]>());
    assert_eq!(align_of::<Wxyz<T>>(), align_of::<[T; 4]>());
}

#[repr(align(64))]
#[derive(Default)]
struct Aligned(u8);

#[repr(align(64))]
struct AlignedZst;

#[test]
fn matrix_default_supports_numeric_non_copy_and_empty_storage() {
    assert_eq!(Matrix::<3, 2>::default(), Matrix::zeros());
    let strings = Matrix::<2, 2, String>::default();
    assert!(strings.iter().all(String::is_empty));
    assert!(Matrix::<0, 4, String>::default().as_slice().is_empty());
}

#[test]
fn component_views_match_array_layout() {
    assert_layout::<f32>();
    assert_layout::<f64>();
    assert_layout::<String>();
    assert_layout::<Aligned>();
    assert_layout::<()>();
    assert_layout::<AlignedZst>();
}

#[test]
fn named_fields_borrow_the_existing_vector_elements() {
    let mut two = vector![1; 2];
    assert!(core::ptr::eq(&two.x, &two[0]));
    assert!(core::ptr::eq(&two.y, &two[1]));
    two.x = 7;
    two.y = 8;
    assert_eq!(two.as_slice(), &[7, 8]);

    let mut three = vector![1; 2; 3];
    assert!(core::ptr::eq(&three.x, &three[0]));
    assert!(core::ptr::eq(&three.y, &three[1]));
    assert!(core::ptr::eq(&three.z, &three[2]));
    three.x = 7;
    three.y = 8;
    three.z = 9;
    assert_eq!(three.as_slice(), &[7, 8, 9]);
    three[1] = 20;
    assert_eq!(three.y, 20);

    let mut four = vector![1; 2; 3; 4];
    assert!(core::ptr::eq(&four.x, &four[0]));
    assert!(core::ptr::eq(&four.y, &four[1]));
    assert!(core::ptr::eq(&four.z, &four[2]));
    assert!(core::ptr::eq(&four.w, &four[3]));
    four.x = 7;
    four.y = 8;
    four.z = 9;
    four.w = 10;
    assert_eq!(four.as_slice(), &[7, 8, 9, 10]);
}

#[test]
fn quaternion_component_order_is_explicit() {
    let mut data = [10, 11, 12, 13];
    let quaternion = Wxyz::from_array(&data);
    let vector = Xyzw::from_array(&data);
    assert_eq!(
        (quaternion.w, quaternion.x, quaternion.y, quaternion.z),
        (10, 11, 12, 13)
    );
    assert_eq!((vector.x, vector.y, vector.z, vector.w), (10, 11, 12, 13));
    assert!(core::ptr::eq(&quaternion.w, &data[0]));
    assert!(core::ptr::eq(&quaternion.x, &data[1]));
    assert!(core::ptr::eq(&quaternion.y, &data[2]));
    assert!(core::ptr::eq(&quaternion.z, &data[3]));
    Wxyz::from_array_mut(&mut data).w = 20;
    assert_eq!(data, [20, 11, 12, 13]);
}

struct Tracked<'a> {
    id: usize,
    drops: &'a [Cell<usize>; 3],
}

impl Drop for Tracked<'_> {
    fn drop(&mut self) {
        self.drops[self.id].set(self.drops[self.id].get() + 1);
    }
}

#[test]
fn component_borrows_do_not_copy_or_drop_non_copy_values() {
    let drops = core::array::from_fn(|_| Cell::new(0));
    let mut vector = Matrix::<3, 1, Tracked<'_>>::from_fn(|id, _| Tracked { id, drops: &drops });
    let components: &mut Xyz<_> = &mut vector;
    core::mem::swap(&mut components.x, &mut components.z);
    assert_eq!((vector.x.id, vector.y.id, vector.z.id), (2, 1, 0));
    for count in &drops {
        assert_eq!(count.get(), 0);
    }
    drop(vector);
    for count in &drops {
        assert_eq!(count.get(), 1);
    }
}

#[test]
fn over_aligned_values_keep_their_offsets_and_alignment() {
    let mut data = core::array::from_fn::<_, 3, _>(|i| Aligned(i as u8));
    let view = Xyz::from_array(&data);
    assert!(core::ptr::eq(&view.x, &data[0]));
    assert!(core::ptr::eq(&view.y, &data[1]));
    assert!(core::ptr::eq(&view.z, &data[2]));
    Xyz::from_array_mut(&mut data).y.0 = 42;
    assert_eq!(data[1].0, 42);
}

#[test]
fn zero_sized_over_aligned_values_support_mutable_views() {
    let mut two = Matrix::from_columns([[AlignedZst, AlignedZst]]);
    two.x = AlignedZst;
    two.y = AlignedZst;
    let mut three = Matrix::from_columns([[AlignedZst, AlignedZst, AlignedZst]]);
    three.x = AlignedZst;
    three.y = AlignedZst;
    three.z = AlignedZst;
    let mut four = Matrix::from_columns([[AlignedZst, AlignedZst, AlignedZst, AlignedZst]]);
    four.x = AlignedZst;
    four.y = AlignedZst;
    four.z = AlignedZst;
    four.w = AlignedZst;
    assert_eq!(align_of::<Matrix<4, 1, AlignedZst>>(), 64);
    assert_eq!(size_of::<Matrix<4, 1, AlignedZst>>(), 0);
    assert!(core::ptr::eq(&three.z, &three[2]));
    assert!(core::ptr::eq(&four.w, &four[3]));

    let mut array = [AlignedZst, AlignedZst, AlignedZst, AlignedZst];
    Wxyz::from_array_mut(&mut array).w = AlignedZst;
    assert!(core::ptr::eq(&Wxyz::from_array(&array).z, &array[3]));
}

#[test]
fn constant_coordinates_borrow_and_mutate_column_major_storage() {
    let mut matrix = Matrix::from_rows([[1, 2, 3], [4, 5, 6]]);
    assert!(core::ptr::eq(matrix.at::<0, 2>(), &matrix[(0, 2)]));
    assert_eq!(*matrix.at::<1, 0>(), 4);
    *matrix.at_mut::<1, 2>() = 42;
    assert_eq!(matrix.as_slice(), &[1, 4, 2, 5, 3, 42]);
    let mut text = Matrix::from_columns([[String::from("x"), String::from("y")]]);
    text.at_mut::<1, 0>().push('!');
    assert_eq!(text.y, "y!");
    let mut zst = Matrix::from_columns([[AlignedZst]]);
    *zst.at_mut::<0, 0>() = AlignedZst;
    assert!(core::ptr::eq(zst.at::<0, 0>(), &zst[(0, 0)]));
}

#[test]
fn block_copy_preserves_surrounding_storage_and_accepts_empty_extents() {
    let raw = [1, 2, 3, 99, 99, 4, 5, 6];
    let source = stack_algebra::StridedMap::<2, 3, i32>::from_slice(&raw, 5, 1).unwrap();
    let mut destination = Matrix::<4, 5, i32>::from_fn(|_, _| -9);
    destination.block_mut_at::<2, 3, 1, 2>().copy_from(&source);
    let expected = Matrix::from_rows([
        [-9, -9, -9, -9, -9],
        [-9, -9, 1, 2, 3],
        [-9, -9, 4, 5, 6],
        [-9, -9, -9, -9, -9],
    ]);
    assert_eq!(destination, expected);

    destination
        .block_mut_at::<0, 3, 4, 2>()
        .copy_from(&Matrix::<0, 3, i32>::zeros());
    destination
        .block_mut_at::<2, 0, 1, 5>()
        .copy_from(&Matrix::<2, 0, i32>::zeros());
    assert_eq!(destination, expected);
}

#[test]
fn constant_rows_and_columns_reborrow_strided_and_empty_storage() {
    let mut matrix = Matrix::from_rows([[1, 2, 3], [4, 5, 6]]);
    assert_eq!(matrix.row_at::<1>(), &[4, 5, 6]);
    assert_eq!(matrix.column_at::<2>(), &[3, 6]);
    assert!(core::ptr::eq(&matrix.row_at::<1>()[2], &matrix[(1, 2)]));
    assert!(core::ptr::eq(&matrix.column_at::<2>()[1], &matrix[(1, 2)]));
    assert!(core::ptr::eq(
        matrix.row_at::<1>().at::<2>(),
        &matrix[(1, 2)]
    ));
    assert!(core::ptr::eq(
        matrix.column_at::<2>().at::<1>(),
        &matrix[(1, 2)]
    ));
    *matrix.row_mut_at::<1>().at_mut::<0>() = 40;
    *matrix.column_mut_at::<2>().at_mut::<0>() = 30;
    assert_eq!(matrix, Matrix::from_rows([[1, 2, 30], [40, 5, 6]]));

    let mut no_columns = Matrix::<3, 0, String>::from_columns([]);
    assert!(no_columns.row_at::<2>().is_empty());
    assert!(no_columns.row_mut_at::<0>().is_empty());
    let mut no_rows = Matrix::<0, 3, String>::from_columns([[], [], []]);
    assert!(no_rows.column_at::<2>().is_empty());
    assert!(no_rows.column_mut_at::<0>().is_empty());

    let mut aligned = Matrix::from_columns([[Aligned(1), Aligned(2)], [Aligned(3), Aligned(4)]]);
    aligned.row_mut_at::<1>().at_mut::<1>().0 = 42;
    assert_eq!(aligned.column_at::<1>().at::<1>().0, 42);
    let mut zst = Matrix::from_columns([[AlignedZst, AlignedZst], [AlignedZst, AlignedZst]]);
    *zst.row_mut_at::<1>().at_mut::<1>() = AlignedZst;
    *zst.column_mut_at::<0>().at_mut::<1>() = AlignedZst;
    assert_eq!(zst.row_at::<1>().len(), 2);

    // The same local accessor also works after a runtime row/column selection.
    assert_eq!(*matrix.row(1).at::<0>(), 40);
    assert_eq!(*matrix.column(2).at::<0>(), 30);
}

#[test]
fn vector_segments_borrow_without_copying_and_allow_empty_ranges() {
    let mut vector = vector![1; 2; 3; 4; 5; 6];
    let segment = vector.segment_at::<3, 2>();
    assert_eq!((segment.x, segment.y, segment.z), (3, 4, 5));
    assert!(core::ptr::eq(&segment.x, &vector[2]));
    assert!(core::ptr::eq(&segment.z, &vector[4]));
    vector.segment_mut_at::<3, 2>().y = 40;
    assert_eq!(vector.as_slice(), &[1, 2, 3, 40, 5, 6]);
    assert!(vector.segment_at::<0, 0>().as_slice().is_empty());
    assert!(vector.segment_at::<0, 6>().as_slice().is_empty());
    assert!(vector.segment_mut_at::<0, 6>().as_slice().is_empty());

    let mut empty = Matrix::<0, 1, Aligned>::from_columns([[]]);
    assert!(empty.segment_at::<0, 0>().as_slice().is_empty());
    assert!(empty.segment_mut_at::<0, 0>().as_slice().is_empty());
    let mut aligned = Matrix::from_columns([[Aligned(1), Aligned(2), Aligned(3)]]);
    aligned.segment_mut_at::<2, 1>().x.0 = 42;
    assert_eq!(aligned.segment_at::<2, 1>().x.0, 42);
    assert!(aligned.segment_at::<0, 3>().as_slice().is_empty());
    let mut zst = Matrix::from_columns([[AlignedZst, AlignedZst, AlignedZst]]);
    zst.segment_mut_at::<2, 1>().y = AlignedZst;
    assert_eq!(zst.segment_at::<2, 1>().as_slice().len(), 2);
    assert!(zst.segment_mut_at::<0, 3>().as_slice().is_empty());
}

#[test]
fn vector_segment_mutation_drops_each_original_value_once() {
    let drops = core::array::from_fn(|_| Cell::new(0));
    let mut vector = Matrix::<3, 1, Tracked<'_>>::from_fn(|id, _| Tracked { id, drops: &drops });
    let segment = vector.segment_mut_at::<2, 1>();
    let components: &mut Xy<_> = segment;
    core::mem::swap(&mut components.x, &mut components.y);
    assert_eq!((vector[0].id, vector[1].id, vector[2].id), (0, 2, 1));
    for count in &drops {
        assert_eq!(count.get(), 0);
    }
    drop(vector);
    for count in &drops {
        assert_eq!(count.get(), 1);
    }
}

#[test]
fn constant_view_coordinates_preserve_regions_and_private_layouts() {
    let mut matrix = Matrix::from_rows([[1, 2, 3], [4, 5, 6], [7, 8, 9]]);
    let block = matrix.block::<2, 2>(1, 1).unwrap();
    assert!(core::ptr::eq(block.at::<1, 1>(), &matrix[(2, 2)]));
    let mut block = matrix.block_mut::<2, 2>(1, 1).unwrap();
    assert_eq!(*block.at::<0, 1>(), 6);
    *block.at_mut::<1, 1>() = 90;
    assert_eq!(
        matrix,
        Matrix::from_rows([[1, 2, 3], [4, 5, 6], [7, 8, 90]])
    );

    let mut data = [1, 2, 3, 4, 99];
    let mapped = Map::<2, 2, _>::from_slice(&data).unwrap();
    assert!(core::ptr::eq(mapped.at::<1, 1>(), &data[3]));
    let mut mapped = MapMut::<2, 2, _>::from_slice(&mut data).unwrap();
    assert_eq!(*mapped.at::<0, 1>(), 3);
    *mapped.at_mut::<1, 1>() = 40;
    assert_eq!(*mapped.as_map().at::<1, 1>(), 40);
    assert_eq!(data, [1, 2, 3, 40, 99]);

    let mut padded = [1, 2, 99, 3, 4, 88];
    let mapped = StridedMap::<2, 2, _>::from_slice(&padded, 3, 1).unwrap();
    assert!(core::ptr::eq(mapped.at::<1, 1>(), &padded[4]));
    let mut mapped = StridedMapMut::<2, 2, _>::from_slice(&mut padded, 3, 1).unwrap();
    assert_eq!(*mapped.at::<1, 0>(), 3);
    *mapped.at_mut::<1, 1>() = 40;
    assert_eq!(*mapped.as_map().at::<1, 1>(), 40);
    assert_eq!(padded, [1, 2, 99, 3, 40, 88]);
}

#[test]
fn constant_view_coordinates_support_non_copy_and_overlapping_strides() {
    let mut data = core::array::from_fn::<_, 5, _>(|i| Aligned(i as u8));
    let mut mapped = StridedMapMut::<2, 2, _>::from_slice(&mut data, 1, 1).unwrap();
    mapped.at_mut::<1, 0>().0 = 42;
    // Logical coordinates may overlap. Each mutable access reborrows the
    // whole mapping, so they cannot produce simultaneous aliased references.
    assert_eq!(mapped.at::<0, 1>().0, 42);
    assert_eq!(data[3].0, 3);

    let mut zst = [AlignedZst, AlignedZst, AlignedZst, AlignedZst];
    *MapMut::<2, 2, _>::from_slice(&mut zst)
        .unwrap()
        .at_mut::<1, 1>() = AlignedZst;
    *StridedMapMut::<2, 2, _>::from_slice(&mut zst, 1, 1)
        .unwrap()
        .at_mut::<1, 1>() = AlignedZst;
    let _ = Map::<2, 2, _>::from_slice(&zst).unwrap().at::<1, 1>();
    let _ = StridedMap::<2, 2, _>::from_slice(&zst, 1, 1)
        .unwrap()
        .at::<1, 1>();
    let mut matrix = Matrix::from_columns([[AlignedZst, AlignedZst], [AlignedZst, AlignedZst]]);
    *matrix.block_mut_at::<1, 1, 1, 1>().at_mut::<0, 0>() = AlignedZst;
    let _ = matrix.block_at::<1, 1, 1, 1>().at::<0, 0>();
}
