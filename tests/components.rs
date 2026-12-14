use core::mem::{align_of, size_of};
use stack_algebra::{vector, Matrix, Wxyz, Xy, Xyz, Xyzw};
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
