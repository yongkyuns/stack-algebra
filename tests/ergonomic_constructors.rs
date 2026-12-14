//! Downstream contracts for inferred shapes and ordinary Rust scalar inference.

use core::any::{type_name, type_name_of_val};
use core::cell::Cell;
use stack_algebra::{diag, eye, mat, matrix, ones, vector, zeros, Matrix, RowVector, Vector, Zero};

#[test]
fn inferred_literals_keep_const_construction_and_column_major_storage() {
    const A: Matrix<2, 3, f32> = mat![1.0, 2.0, 3.0; 4.0, 5.0, 6.0];
    const COLUMN: Vector<3, f64> = vector![7.0; 8.0; 9.0];
    const ROW: RowVector<3, f64> = vector![7.0, 8.0, 9.0];
    const EMPTY: Matrix<3, 0, i16> = mat![];
    const EMPTY_SQUARE: Matrix<0, 0, f64> = matrix![];

    assert_eq!(A.as_slice(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    assert_eq!(COLUMN.as_slice(), ROW.as_slice());
    assert_eq!(core::mem::size_of_val(&A), 6 * core::mem::size_of::<f32>());
    assert!(EMPTY.as_slice().is_empty());
    assert!(EMPTY_SQUARE.as_slice().is_empty());
    assert_eq!(core::mem::size_of_val(&EMPTY), 0);

    let inferred = mat![1_i16, 2; 3, 4];
    let typed_later = matrix![1, 2; 3, 4_i16];
    assert_eq!(
        type_name_of_val(&inferred),
        type_name::<Matrix<2, 2, i16>>()
    );
    assert_eq!(inferred, typed_later);
}

#[test]
fn literals_accept_outer_generic_types_and_move_non_copy_values() {
    fn literal<T>(a: T, b: T, c: T, d: T) -> Matrix<2, 2, T> {
        mat![a, b; c, d]
    }

    fn diagonal<T: Zero + Copy>(a: T, b: T) -> Matrix<2, 2, T> {
        diag![a, b]
    }

    let owned = literal(
        "a".to_owned(),
        "b".to_owned(),
        "c".to_owned(),
        "d".to_owned(),
    );
    assert_eq!(owned.as_slice(), &["a", "c", "b", "d"]);
    assert_eq!(diagonal(2_i32, 3).as_slice(), &[2, 0, 0, 3]);
    assert_eq!(diagonal(2.0_f64, 3.0).as_slice(), &[2.0, 0.0, 0.0, 3.0]);
}

#[test]
fn unconstrained_literal_macros_follow_rust_numeric_defaults() {
    // Inspect the types without a numeric comparison constraining inference.
    for name in [
        type_name_of_val(&mat![1.0]),
        type_name_of_val(&matrix![1.0]),
        type_name_of_val(&vector![1.0]),
        type_name_of_val(&diag![1.0]),
        type_name_of_val(&diag![1.0; 1]),
    ] {
        assert_eq!(name, type_name::<Matrix<1, 1, f64>>());
    }
    for name in [
        type_name_of_val(&mat![1]),
        type_name_of_val(&matrix![1]),
        type_name_of_val(&vector![1]),
        type_name_of_val(&diag![1]),
        type_name_of_val(&diag![1; 1]),
    ] {
        assert_eq!(name, type_name::<Matrix<1, 1, i32>>());
    }
}

#[test]
fn scalar_types_come_from_entries_or_destination_context() {
    let matrix = mat![1.0, 2.0; 3.0, 4.0_f32];
    let vector = vector![1.0; 2.0_f64];
    let diagonal = diag![1, 2_i16];
    let repeated = diag![2_u8; 2];
    assert_eq!(type_name_of_val(&matrix), type_name::<Matrix<2, 2, f32>>());
    assert_eq!(type_name_of_val(&vector), type_name::<Vector<2, f64>>());
    assert_eq!(
        type_name_of_val(&diagonal),
        type_name::<Matrix<2, 2, i16>>()
    );
    assert_eq!(type_name_of_val(&repeated), type_name::<Matrix<2, 2, u8>>());

    let listed: Matrix<2, 2, f32> = diag![1.0, 2.0];
    let repeated: Matrix<2, 2, f64> = diag![2.0; 2];
    let integers: Matrix<2, 2, i16> = diag![2; 2];
    assert_eq!(listed.as_slice(), &[1.0_f32, 0.0, 0.0, 2.0]);
    assert_eq!(repeated.as_slice(), &[2.0_f64, 0.0, 0.0, 2.0]);
    assert_eq!(integers.as_slice(), &[2_i16, 0, 0, 2]);
}

#[test]
fn function_calls_are_valid_first_entries() {
    const MATRIX: Matrix<1, 2, f32> = matrix![f32::from_bits(1), f32::from_bits(2)];
    let scalar = mat![f64::from_bits(1)];
    let column = vector![f32::from_bits(1); f32::from_bits(2)];
    let diagonal = diag![f32::from_bits(1), f32::from_bits(2)];
    let repeated = diag![f32::from_bits(1); 2];

    assert_eq!(MATRIX[(0, 0)].to_bits(), 1);
    assert_eq!(MATRIX[(0, 1)].to_bits(), 2);
    assert_eq!(scalar[(0, 0)].to_bits(), 1);
    assert_eq!(column.into_array().map(f32::to_bits), [1, 2]);
    assert_eq!(diagonal[(0, 0)].to_bits(), 1);
    assert_eq!(diagonal[(1, 1)].to_bits(), 2);
    assert_eq!(repeated[(0, 0)].to_bits(), 1);
    assert_eq!(repeated[(1, 1)].to_bits(), 1);
}

#[test]
fn existing_untyped_fill_macros_keep_their_f32_defaults() {
    let zero_square = zeros!(2,);
    let zero_rectangular = zeros!(2, 3,);
    let one_square = ones!(2,);
    let one_rectangular = ones!(2, 3,);
    let identity = eye!(2,);

    // Inspect independently inferred types: an f32-typed argument or assertion
    // would hide a regression that changed the default to contextual inference.
    for name in [
        type_name_of_val(&zero_square),
        type_name_of_val(&one_square),
        type_name_of_val(&identity),
    ] {
        assert_eq!(name, type_name::<Matrix<2, 2, f32>>());
    }
    assert_eq!(
        type_name_of_val(&zero_rectangular),
        type_name::<Matrix<2, 3, f32>>()
    );
    assert_eq!(
        type_name_of_val(&one_rectangular),
        type_name::<Matrix<2, 3, f32>>()
    );
    assert_eq!(zero_rectangular.as_slice(), &[0.0; 6]);
    assert_eq!(one_rectangular.as_slice(), &[1.0; 6]);

    let typed_zero = zeros!(2, 3, i32,);
    let typed_one = ones!(2, 3, f64,);
    let typed_identity = eye!(2, f64,);
    assert_eq!(typed_zero.as_slice(), &[0; 6]);
    assert_eq!(typed_one.as_slice(), &[1.0_f64; 6]);
    assert_eq!(typed_identity.as_slice(), &[1.0_f64, 0.0, 0.0, 1.0]);
}

#[test]
fn diagonal_construction_supports_any_fixed_dimension_and_scalar() {
    let single = diag![2.0,];
    assert_eq!(type_name_of_val(&single), type_name::<Matrix<1, 1, f64>>());
    assert_eq!(single.as_slice(), &[2.0]);

    let large = diag![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,];
    assert_eq!(
        large * ones!(7, 1, f64),
        vector![1.0; 2.0; 3.0; 4.0; 5.0; 6.0; 7.0]
    );
    let repeated = diag![-3; 7];
    assert_eq!(repeated * ones!(7, 1, i32), Matrix::from_columns([[-3; 7]]));

    let inferred = Matrix::from_diagonal([2_i16, 3, 4]);
    assert_eq!(
        type_name_of_val(&inferred),
        type_name::<Matrix<3, 3, i16>>()
    );
    assert_eq!(inferred.as_slice(), &[2, 0, 0, 0, 3, 0, 0, 0, 4]);
    let empty = Matrix::from_diagonal([] as [f64; 0]);
    assert!(empty.as_slice().is_empty());
    assert_eq!(core::mem::size_of_val(&empty), 0);
}

#[test]
fn each_literal_expression_is_evaluated_once() {
    let mut calls = [0; 4];
    let mut order = Vec::new();
    let mut value = |index: usize| {
        calls[index] += 1;
        order.push(index);
        index as i32 + 1
    };
    let literal = mat![value(0), value(1); value(2), value(3)];
    assert_eq!(calls, [1; 4]);
    assert_eq!(order, [0, 2, 1, 3]);
    assert_eq!(literal.as_slice(), &[1, 3, 2, 4]);

    let sequence = Cell::new(0);
    let next = || {
        sequence.set(sequence.get() + 1);
        sequence.get()
    };
    let diagonal = diag![next(), next(), next()];
    assert_eq!(sequence.get(), 3);
    assert_eq!(diagonal.as_slice(), &[1, 0, 0, 0, 2, 0, 0, 0, 3]);
}

#[test]
fn repeated_diagonal_evaluates_once_even_when_empty() {
    let calls = Cell::new(0);
    let diagonal = diag![{
        calls.set(calls.get() + 1);
        0.5
    }; 3];
    assert_eq!(calls.get(), 1);
    assert_eq!(
        diagonal.as_slice(),
        &[0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5]
    );
    #[expect(
        clippy::zero_repeat_side_effects,
        reason = "verify that zero-length repetition evaluates its expression once"
    )]
    let empty: Matrix<0, 0, f64> = diag![{
        calls.set(calls.get() + 1);
        0.5
    }; 0];
    assert_eq!(calls.get(), 2);
    assert!(empty.as_slice().is_empty());
    assert_eq!(type_name_of_val(&empty), type_name::<Matrix<0, 0, f64>>());
}

#[test]
fn inferred_constructors_work_with_destinations_and_reused_outputs() {
    let a = mat![1.0_f64, 2.0, 3.0; 4.0, 5.0, 6.0];
    let x = vector![2.0; 3.0; 4.0];
    let mut output = zeros!();
    a.mul_into(&x, &mut output);
    assert_eq!(output, vector![20.0; 47.0]);

    let unchanged: Matrix<2, 3, f64> = a * eye!();
    assert_eq!(unchanged, a);
    let square = mat![1.0_f64, 2.0; 3.0, 4.0];
    assert_eq!(square + eye!(), mat![2.0, 2.0; 3.0, 5.0]);
    let offset: Matrix<2, 3, f64> = ones!();
    assert_eq!((a + offset).as_slice(), &[2.0, 5.0, 3.0, 6.0, 4.0, 7.0]);

    fn accepts_vector(value: Vector<2, i32>) -> i32 {
        value[0] + value[1]
    }
    assert_eq!(accepts_vector(zeros!()), 0);
    assert_eq!(accepts_vector(ones!()), 2);
}
