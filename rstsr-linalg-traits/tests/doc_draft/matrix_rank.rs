//! `doc_draft` twins for the [`matrix_rank`](rstsr_linalg_traits::traits_def::matrix_rank)
//! anchor docstring (`src/docs/matrix_rank.md`) and [`MatrixRankRtol`].
//!
//! Every displayed output of those docstrings originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string. Ranks are integers
//! and deterministic, so no tolerance is needed; the tolerance semantics are
//! exercised with diagonal matrices whose singular values are known exactly.
//!
//! `matrix_rank` exists on both `DeviceFaer` and `DeviceOpenBLAS`; the two
//! devices agree on every rank below except where a comment says otherwise.

use rstsr::prelude::linalg::MatrixRankRtol;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

/// `diag(1, 1e-8)` as row-major data.
const GRADED: [f64; 4] = [1.0, 0.0, 0.0, 1e-8];

/// Row-major stack `[diag(1, 1e-8), [[1, 2], [2, 4]], I]` with batch `[3]`.
const STACK: [f64; 12] = [1.0, 0.0, 0.0, 1e-8, 1.0, 2.0, 2.0, 4.0, 1.0, 0.0, 0.0, 1.0];

mod doc_matrix_rank {
    use super::*;

    #[test]
    fn doc_matrix_rank_basic_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let full = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let rank: Tensor<usize, DeviceFaer, IxD> = rt::linalg::matrix_rank(&full);
        println!("full rank:\n{rank}");
        assert_eq!(format!("{rank}"), "2");
        println!("full rank shape: {:?}", rank.shape());
        assert_eq!(format!("{:?}", rank.shape()), "[]");
        let value: usize = rank.to_scalar();
        assert_eq!(value, 2);

        // rows are proportional: rank 1; the zero matrix: rank 0
        let deficient = rt::asarray((vec![1.0_f64, 2.0, 2.0, 4.0], [2, 2].c(), &device));
        let r_def = rt::linalg::matrix_rank(&deficient);
        println!("rank-deficient rank:\n{r_def}");
        assert_eq!(format!("{r_def}"), "1");
        let zeros = rt::asarray((vec![0.0_f64; 4], [2, 2].c(), &device));
        let r_zero = rt::linalg::matrix_rank(&zeros);
        println!("zero matrix rank:\n{r_zero}");
        assert_eq!(format!("{r_zero}"), "0");

        // tall full column rank
        let tall = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0, 1.0, 1.0], [3, 2].c(), &device));
        let r_tall = rt::linalg::matrix_rank(&tall);
        println!("tall rank:\n{r_tall}");
        assert_eq!(format!("{r_tall}"), "2");

        // accepted input forms: read-only, view, owned, fallible
        let a_view = rt::linalg::matrix_rank(full.view());
        let a_owned = rt::linalg::matrix_rank(full.to_owned());
        let a_fallible = rt::linalg::matrix_rank_f(&full).unwrap();
        println!("forms: {rank} {a_view} {a_owned} {a_fallible}");
        assert_eq!(format!("{rank} {a_view} {a_owned} {a_fallible}"), "2 2 2 2");
        assert_eq!(full.raw().as_slice(), [1.0, 2.0, 3.0, 4.0].as_slice());

        // both devices share the same rank values
        let blas = DeviceOpenBLAS::default();
        let full_blas = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &blas));
        println!("faer/blas: {rank} / {}", rt::linalg::matrix_rank(&full_blas));
        assert_eq!(format!("{rank} / {}", rt::linalg::matrix_rank(&full_blas)), "2 / 2");
    }

    #[test]
    fn doc_matrix_rank_basic_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let full = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let rank: Tensor<usize, DeviceOpenBLAS, IxD> = rt::linalg::matrix_rank(&full);
        println!("full rank:\n{rank}");
        assert_eq!(format!("{rank}"), "2");
        println!("full rank shape: {:?}", rank.shape());
        assert_eq!(format!("{:?}", rank.shape()), "[]");
        let value: usize = rank.to_scalar();
        assert_eq!(value, 2);

        let deficient = rt::asarray((vec![1.0_f64, 2.0, 2.0, 4.0], [2, 2].c(), &device));
        println!("rank-deficient rank:\n{}", rt::linalg::matrix_rank(&deficient));
        assert_eq!(format!("{}", rt::linalg::matrix_rank(&deficient)), "1");
        let zeros = rt::asarray((vec![0.0_f64; 4], [2, 2].c(), &device));
        println!("zero matrix rank:\n{}", rt::linalg::matrix_rank(&zeros));
        assert_eq!(format!("{}", rt::linalg::matrix_rank(&zeros)), "0");

        let tall = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0, 1.0, 1.0], [3, 2].c(), &device));
        println!("tall rank:\n{}", rt::linalg::matrix_rank(&tall));
        assert_eq!(format!("{}", rt::linalg::matrix_rank(&tall)), "2");

        let a_view = rt::linalg::matrix_rank(full.view());
        let a_owned = rt::linalg::matrix_rank(full.to_owned());
        let a_fallible = rt::linalg::matrix_rank_f(&full).unwrap();
        println!("forms: {rank} {a_view} {a_owned} {a_fallible}");
        assert_eq!(format!("{rank} {a_view} {a_owned} {a_fallible}"), "2 2 2 2");
        assert_eq!(full.raw().as_slice(), [1.0, 2.0, 3.0, 4.0].as_slice());
    }

    #[test]
    fn doc_matrix_rank_rtol_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((GRADED.to_vec(), [2, 2].c(), &device));

        // default tolerance `max(M, N) * eps = 2 * eps` is far below 1e-8
        let r_default = rt::linalg::matrix_rank(&a);
        println!("default rank:\n{r_default}");
        assert_eq!(format!("{r_default}"), "2");
        let default_tol = 2.0 * f64::EPSILON;
        assert!(default_tol < 1e-8);
        let r_none = rt::linalg::matrix_rank((&a, MatrixRankRtol::<f64, DeviceFaer>::default()));
        println!("enum default rank:\n{r_none}");
        assert_eq!(format!("{r_none}"), "2");

        // scalar tolerances: `s_i <= rtol * s_max` is dropped (strict `>`)
        let r_1e7 = rt::linalg::matrix_rank((&a, 1e-7_f64));
        println!("rtol 1e-7 rank:\n{r_1e7}");
        assert_eq!(format!("{r_1e7}"), "1");
        let r_1e9 = rt::linalg::matrix_rank((&a, 1e-9_f64));
        println!("rtol 1e-9 rank:\n{r_1e9}");
        assert_eq!(format!("{r_1e9}"), "2");
        let r_boundary = rt::linalg::matrix_rank((&a, 1e-8_f64));
        println!("rtol 1e-8 rank (boundary):\n{r_boundary}");
        assert_eq!(format!("{r_boundary}"), "1");
        let r_zero = rt::linalg::matrix_rank((&a, 0.0_f64));
        println!("rtol 0 rank:\n{r_zero}");
        assert_eq!(format!("{r_zero}"), "2");
        let r_one = rt::linalg::matrix_rank((&a, 1.0_f64));
        println!("rtol 1 rank:\n{r_one}");
        assert_eq!(format!("{r_one}"), "0");
        // non-finite tolerances are accepted: NaN and +inf keep nothing, -inf keeps all
        let r_nan = rt::linalg::matrix_rank((&a, f64::NAN));
        println!("rtol NaN rank:\n{r_nan}");
        assert_eq!(format!("{r_nan}"), "0");
        let r_inf = rt::linalg::matrix_rank((&a, f64::INFINITY));
        println!("rtol +inf rank:\n{r_inf}");
        assert_eq!(format!("{r_inf}"), "0");
        let r_ninf = rt::linalg::matrix_rank((&a, f64::NEG_INFINITY));
        println!("rtol -inf rank:\n{r_ninf}");
        assert_eq!(format!("{r_ninf}"), "2");

        // accepted spellings of "no tolerance": `()`, `None`, enum `None`
        let r_parens = rt::linalg::matrix_rank((&a, ()));
        let r_none_opt = rt::linalg::matrix_rank((&a, None));
        let r_enum_none = rt::linalg::matrix_rank((&a, MatrixRankRtol::<f64, DeviceFaer>::None));
        println!("default spellings: {r_parens} {r_none_opt} {r_enum_none}");
        assert_eq!(format!("{r_parens} {r_none_opt} {r_enum_none}"), "2 2 2");

        // 0-d tensor and enum spellings of a scalar tolerance
        let r_0d = rt::linalg::matrix_rank((&a, rt::from_scalar(1e-7_f64, &device)));
        println!("0-d array rtol rank:\n{r_0d}");
        assert_eq!(format!("{r_0d}"), "1");
        let r_enum_float = rt::linalg::matrix_rank((&a, MatrixRankRtol::<f64, DeviceFaer>::Float(1e-7)));
        println!("enum float rtol rank:\n{r_enum_float}");
        assert_eq!(format!("{r_enum_float}"), "1");
        let r_enum_array =
            rt::linalg::matrix_rank((&a, MatrixRankRtol::<f64, DeviceFaer>::Array(rt::from_scalar(1e-7_f64, &device))));
        println!("enum array rtol rank:\n{r_enum_array}");
        assert_eq!(format!("{r_enum_array}"), "1");

        // f32 uses f32 machine epsilon: its default `2 * eps` is about 2.38e-7,
        // so the same matrix has default rank 1 and needs a smaller rtol for rank 2
        let a32 = rt::asarray((vec![1.0_f32, 0.0, 0.0, 1e-8], [2, 2].c(), &device));
        let r32_default = rt::linalg::matrix_rank(&a32);
        println!("f32 default rank:\n{r32_default}");
        assert_eq!(format!("{r32_default}"), "1");
        let r32_tight = rt::linalg::matrix_rank((&a32, 1e-9));
        println!("f32 rtol 1e-9 rank:\n{r32_tight}");
        assert_eq!(format!("{r32_tight}"), "2");
        let r32_loose = rt::linalg::matrix_rank((&a32, 1e-7));
        println!("f32 rtol 1e-7 rank:\n{r32_loose}");
        assert_eq!(format!("{r32_loose}"), "1");
        let r32_0d = rt::linalg::matrix_rank((&a32, rt::from_scalar(1e-9_f32, &device)));
        println!("f32 0-d rtol rank:\n{r32_0d}");
        assert_eq!(format!("{r32_0d}"), "2");

        // f32 stack `[diag(1, 1e-8), I]`: per-matrix tolerances broadcast over the batch
        let s32 = rt::asarray((vec![1.0_f32, 0.0, 0.0, 1e-8, 1.0, 0.0, 0.0, 1.0], [2, 2, 2].c(), &device));
        let r_s32_default = rt::linalg::matrix_rank(&s32);
        println!("f32 stack default rank:\n{r_s32_default}");
        assert_eq!(format!("{r_s32_default}"), "[ 1 2]");
        let r_s32_tight = rt::linalg::matrix_rank((&s32, rt::asarray((vec![1e-9_f32, 1e-9], [2].c(), &device))));
        println!("f32 stack tight array rtol rank:\n{r_s32_tight}");
        assert_eq!(format!("{r_s32_tight}"), "[ 2 2]");
        let r_s32_loose = rt::linalg::matrix_rank((&s32, rt::asarray((vec![1e-7_f32, 1e-7], [2].c(), &device))));
        println!("f32 stack loose array rtol rank:\n{r_s32_loose}");
        assert_eq!(format!("{r_s32_loose}"), "[ 1 2]");

        // complex input: every matrix is ranked from its SVD (no Hermitian fast path)
        let a_c = rt::asarray((
            vec![
                num::Complex::new(1.0_f64, 0.0),
                num::Complex::new(2.0, 0.0),
                num::Complex::new(2.0, 0.0),
                num::Complex::new(4.0, 0.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let r_c = rt::linalg::matrix_rank(&a_c);
        println!("c64 rank:\n{r_c}");
        assert_eq!(format!("{r_c}"), "1");
    }

    #[test]
    fn doc_matrix_rank_rtol_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((GRADED.to_vec(), [2, 2].c(), &device));

        let r_default = rt::linalg::matrix_rank(&a);
        println!("default rank:\n{r_default}");
        assert_eq!(format!("{r_default}"), "2");
        let default_tol = 2.0 * f64::EPSILON;
        assert!(default_tol < 1e-8);
        let r_none = rt::linalg::matrix_rank((&a, MatrixRankRtol::<f64, DeviceOpenBLAS>::default()));
        println!("enum default rank:\n{r_none}");
        assert_eq!(format!("{r_none}"), "2");

        let r_1e7 = rt::linalg::matrix_rank((&a, 1e-7_f64));
        println!("rtol 1e-7 rank:\n{r_1e7}");
        assert_eq!(format!("{r_1e7}"), "1");
        let r_1e9 = rt::linalg::matrix_rank((&a, 1e-9_f64));
        println!("rtol 1e-9 rank:\n{r_1e9}");
        assert_eq!(format!("{r_1e9}"), "2");
        let r_boundary = rt::linalg::matrix_rank((&a, 1e-8_f64));
        println!("rtol 1e-8 rank (boundary):\n{r_boundary}");
        assert_eq!(format!("{r_boundary}"), "1");
        let r_zero = rt::linalg::matrix_rank((&a, 0.0_f64));
        println!("rtol 0 rank:\n{r_zero}");
        assert_eq!(format!("{r_zero}"), "2");
        let r_one = rt::linalg::matrix_rank((&a, 1.0_f64));
        println!("rtol 1 rank:\n{r_one}");
        assert_eq!(format!("{r_one}"), "0");
        // non-finite tolerances are accepted: NaN and +inf keep nothing, -inf keeps all
        let r_nan = rt::linalg::matrix_rank((&a, f64::NAN));
        println!("rtol NaN rank:\n{r_nan}");
        assert_eq!(format!("{r_nan}"), "0");
        let r_inf = rt::linalg::matrix_rank((&a, f64::INFINITY));
        println!("rtol +inf rank:\n{r_inf}");
        assert_eq!(format!("{r_inf}"), "0");
        let r_ninf = rt::linalg::matrix_rank((&a, f64::NEG_INFINITY));
        println!("rtol -inf rank:\n{r_ninf}");
        assert_eq!(format!("{r_ninf}"), "2");

        let r_parens = rt::linalg::matrix_rank((&a, ()));
        let r_none_opt = rt::linalg::matrix_rank((&a, None));
        let r_enum_none = rt::linalg::matrix_rank((&a, MatrixRankRtol::<f64, DeviceOpenBLAS>::None));
        println!("default spellings: {r_parens} {r_none_opt} {r_enum_none}");
        assert_eq!(format!("{r_parens} {r_none_opt} {r_enum_none}"), "2 2 2");

        let r_0d = rt::linalg::matrix_rank((&a, rt::from_scalar(1e-7_f64, &device)));
        println!("0-d array rtol rank:\n{r_0d}");
        assert_eq!(format!("{r_0d}"), "1");
        let r_enum_float = rt::linalg::matrix_rank((&a, MatrixRankRtol::<f64, DeviceOpenBLAS>::Float(1e-7)));
        println!("enum float rtol rank:\n{r_enum_float}");
        assert_eq!(format!("{r_enum_float}"), "1");
        let r_enum_array = rt::linalg::matrix_rank((
            &a,
            MatrixRankRtol::<f64, DeviceOpenBLAS>::Array(rt::from_scalar(1e-7_f64, &device)),
        ));
        println!("enum array rtol rank:\n{r_enum_array}");
        assert_eq!(format!("{r_enum_array}"), "1");

        let a32 = rt::asarray((vec![1.0_f32, 0.0, 0.0, 1e-8], [2, 2].c(), &device));
        let r32_default = rt::linalg::matrix_rank(&a32);
        println!("f32 default rank:\n{r32_default}");
        assert_eq!(format!("{r32_default}"), "1");
        let r32_tight = rt::linalg::matrix_rank((&a32, 1e-9));
        println!("f32 rtol 1e-9 rank:\n{r32_tight}");
        assert_eq!(format!("{r32_tight}"), "2");
        let r32_loose = rt::linalg::matrix_rank((&a32, 1e-7));
        println!("f32 rtol 1e-7 rank:\n{r32_loose}");
        assert_eq!(format!("{r32_loose}"), "1");
        let r32_0d = rt::linalg::matrix_rank((&a32, rt::from_scalar(1e-9_f32, &device)));
        println!("f32 0-d rtol rank:\n{r32_0d}");
        assert_eq!(format!("{r32_0d}"), "2");

        let s32 = rt::asarray((vec![1.0_f32, 0.0, 0.0, 1e-8, 1.0, 0.0, 0.0, 1.0], [2, 2, 2].c(), &device));
        let r_s32_default = rt::linalg::matrix_rank(&s32);
        println!("f32 stack default rank:\n{r_s32_default}");
        assert_eq!(format!("{r_s32_default}"), "[ 1 2]");
        let r_s32_tight = rt::linalg::matrix_rank((&s32, rt::asarray((vec![1e-9_f32, 1e-9], [2].c(), &device))));
        println!("f32 stack tight array rtol rank:\n{r_s32_tight}");
        assert_eq!(format!("{r_s32_tight}"), "[ 2 2]");
        let r_s32_loose = rt::linalg::matrix_rank((&s32, rt::asarray((vec![1e-7_f32, 1e-7], [2].c(), &device))));
        println!("f32 stack loose array rtol rank:\n{r_s32_loose}");
        assert_eq!(format!("{r_s32_loose}"), "[ 1 2]");

        let a_c = rt::asarray((
            vec![
                num::Complex::new(1.0_f64, 0.0),
                num::Complex::new(2.0, 0.0),
                num::Complex::new(2.0, 0.0),
                num::Complex::new(4.0, 0.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let r_c = rt::linalg::matrix_rank(&a_c);
        println!("c64 rank:\n{r_c}");
        assert_eq!(format!("{r_c}"), "1");
    }

    #[test]
    fn doc_matrix_rank_default_tolerance_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // `5000 x 2` with singular values `[1, 1e-12]`: the default cutoff
        // `max(M, N) * eps = 5000 * eps ~ 1.11e-12` drops the second one
        let mut data = vec![0.0_f64; 5000 * 2];
        data[0] = 1.0;
        data[3] = 1e-12;
        let a = rt::asarray((data, [5000, 2].c(), &device));
        println!("default scale 5000*eps:\n{}", 5000.0 * f64::EPSILON);
        assert_eq!(format!("{}", 5000.0 * f64::EPSILON), "0.0000000000011102230246251565");
        println!("scale 2*eps:\n{}", 2.0 * f64::EPSILON);
        assert_eq!(format!("{}", 2.0 * f64::EPSILON), "0.0000000000000004440892098500626");
        let eps_two = 2.0 * f64::EPSILON;
        let eps_scaled = 5000.0 * f64::EPSILON;
        assert!(eps_two < 1e-12 && 1e-12 < eps_scaled);

        let r_default = rt::linalg::matrix_rank(&a);
        println!("default rank:\n{r_default}");
        assert_eq!(format!("{r_default}"), "1");
        let r_two_eps = rt::linalg::matrix_rank((&a, 2.0 * f64::EPSILON));
        println!("rtol 2*eps rank:\n{r_two_eps}");
        assert_eq!(format!("{r_two_eps}"), "2");
        let r_max_eps = rt::linalg::matrix_rank((&a, 5000.0 * f64::EPSILON));
        println!("rtol 5000*eps rank:\n{r_max_eps}");
        assert_eq!(format!("{r_max_eps}"), "1");
        let r_tight = rt::linalg::matrix_rank((&a, 1e-13_f64));
        println!("rtol 1e-13 rank:\n{r_tight}");
        assert_eq!(format!("{r_tight}"), "2");
    }

    #[test]
    fn doc_matrix_rank_default_tolerance_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let mut data = vec![0.0_f64; 5000 * 2];
        data[0] = 1.0;
        data[3] = 1e-12;
        let a = rt::asarray((data, [5000, 2].c(), &device));
        println!("default scale 5000*eps:\n{}", 5000.0 * f64::EPSILON);
        assert_eq!(format!("{}", 5000.0 * f64::EPSILON), "0.0000000000011102230246251565");
        println!("scale 2*eps:\n{}", 2.0 * f64::EPSILON);
        assert_eq!(format!("{}", 2.0 * f64::EPSILON), "0.0000000000000004440892098500626");
        let eps_two = 2.0 * f64::EPSILON;
        let eps_scaled = 5000.0 * f64::EPSILON;
        assert!(eps_two < 1e-12 && 1e-12 < eps_scaled);

        let r_default = rt::linalg::matrix_rank(&a);
        println!("default rank:\n{r_default}");
        assert_eq!(format!("{r_default}"), "1");
        let r_two_eps = rt::linalg::matrix_rank((&a, 2.0 * f64::EPSILON));
        println!("rtol 2*eps rank:\n{r_two_eps}");
        assert_eq!(format!("{r_two_eps}"), "2");
        let r_max_eps = rt::linalg::matrix_rank((&a, 5000.0 * f64::EPSILON));
        println!("rtol 5000*eps rank:\n{r_max_eps}");
        assert_eq!(format!("{r_max_eps}"), "1");
        let r_tight = rt::linalg::matrix_rank((&a, 1e-13_f64));
        println!("rtol 1e-13 rank:\n{r_tight}");
        assert_eq!(format!("{r_tight}"), "2");
    }

    #[test]
    fn doc_matrix_rank_stack_orders_faer() {
        // batch `[3]` under RowMajor (matrix axes trailing)
        let mut row = DeviceFaer::default();
        row.set_default_order(RowMajor);
        let a_row = rt::asarray((STACK.to_vec(), [3, 2, 2].c(), &row));
        let r_default = rt::linalg::matrix_rank(&a_row);
        println!("row stack default rank:\n{r_default}");
        assert_eq!(format!("{r_default}"), "[ 2 1 2]");
        println!("row stack rank shape: {:?}", r_default.shape());
        assert_eq!(format!("{:?}", r_default.shape()), "[3]");
        let r_arr = rt::linalg::matrix_rank((&a_row, rt::asarray((vec![1e-7_f64; 3], [3].c(), &row))));
        println!("row stack array rtol rank:\n{r_arr}");
        assert_eq!(format!("{r_arr}"), "[ 1 1 2]");
        // a length-1 array broadcasts over the batch
        let r_bcast = rt::linalg::matrix_rank((&a_row, rt::asarray((vec![1e-7_f64], [1].c(), &row))));
        println!("row stack broadcast array rtol rank:\n{r_bcast}");
        assert_eq!(format!("{r_bcast}"), "[ 1 1 2]");
        // a 0-d array applies to every matrix
        let r_0d = rt::linalg::matrix_rank((&a_row, rt::from_scalar(1e-7_f64, &row)));
        println!("row stack 0-d array rtol rank:\n{r_0d}");
        assert_eq!(format!("{r_0d}"), "[ 1 1 2]");

        // batch `[3]` under ColMajor (matrix axes leading): F-order flat data
        let mut col = DeviceFaer::default();
        col.set_default_order(ColMajor);
        let a_col = rt::asarray((STACK.to_vec(), [2, 2, 3].f(), &col));
        let rc_default = rt::linalg::matrix_rank(&a_col);
        println!("col stack default rank:\n{rc_default}");
        assert_eq!(format!("{rc_default}"), "[ 2 1 2]");
        println!("col stack rank shape: {:?}", rc_default.shape());
        assert_eq!(format!("{:?}", rc_default.shape()), "[3]");
        let rc_arr = rt::linalg::matrix_rank((&a_col, rt::asarray((vec![1e-7_f64; 3], [3].f(), &col))));
        println!("col stack array rtol rank:\n{rc_arr}");
        assert_eq!(format!("{rc_arr}"), "[ 1 1 2]");
        let rc_bcast = rt::linalg::matrix_rank((&a_col, rt::asarray((vec![1e-7_f64], [1].f(), &col))));
        println!("col stack broadcast array rtol rank:\n{rc_bcast}");
        assert_eq!(format!("{rc_bcast}"), "[ 1 1 2]");
        // the same logical matrix gets the same rank under both orders
        assert_eq!(r_default.raw().as_slice(), rc_default.raw().as_slice());
        assert_eq!(r_arr.raw().as_slice(), rc_arr.raw().as_slice());

        // zero-size matrix axes give a single rank 0; an empty batch stays empty
        let z_row: Tensor<f64, DeviceFaer, Ix2> = rt::zeros_f(([0usize, 3], &row)).unwrap().into_dim::<Ix2>();
        let rz = rt::linalg::matrix_rank(&z_row);
        println!("0x3 rank:\n{rz}");
        assert_eq!(format!("{rz}"), "0");
        println!("0x3 rank shape: {:?}", rz.shape());
        assert_eq!(format!("{:?}", rz.shape()), "[]");
        let eb_row: Tensor<f64, DeviceFaer, Ix3> = rt::zeros_f(([0usize, 2, 2], &row)).unwrap().into_dim::<Ix3>();
        let reb = rt::linalg::matrix_rank(&eb_row);
        println!("empty batch rank:\n{reb}");
        assert_eq!(format!("{reb}"), "[]");
        println!("empty batch rank shape: {:?}", reb.shape());
        assert_eq!(format!("{:?}", reb.shape()), "[0]");
        let z_col: Tensor<f64, DeviceFaer, Ix2> = rt::zeros_f(([3usize, 0], &col)).unwrap().into_dim::<Ix2>();
        let rzc = rt::linalg::matrix_rank(&z_col);
        println!("col 3x0 rank:\n{rzc}");
        assert_eq!(format!("{rzc}"), "0");
        let eb_col: Tensor<f64, DeviceFaer, Ix3> = rt::zeros_f(([2usize, 2, 0], &col)).unwrap().into_dim::<Ix3>();
        let rebc = rt::linalg::matrix_rank(&eb_col);
        println!("col empty batch rank:\n{rebc}");
        assert_eq!(format!("{rebc}"), "[]");
        assert_eq!(format!("{:?}", rebc.shape()), "[0]");
    }

    #[test]
    fn doc_matrix_rank_stack_orders_openblas() {
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let a_row = rt::asarray((STACK.to_vec(), [3, 2, 2].c(), &row));
        let r_default = rt::linalg::matrix_rank(&a_row);
        println!("row stack default rank:\n{r_default}");
        assert_eq!(format!("{r_default}"), "[ 2 1 2]");
        println!("row stack rank shape: {:?}", r_default.shape());
        assert_eq!(format!("{:?}", r_default.shape()), "[3]");
        let r_arr = rt::linalg::matrix_rank((&a_row, rt::asarray((vec![1e-7_f64; 3], [3].c(), &row))));
        println!("row stack array rtol rank:\n{r_arr}");
        assert_eq!(format!("{r_arr}"), "[ 1 1 2]");
        let r_bcast = rt::linalg::matrix_rank((&a_row, rt::asarray((vec![1e-7_f64], [1].c(), &row))));
        println!("row stack broadcast array rtol rank:\n{r_bcast}");
        assert_eq!(format!("{r_bcast}"), "[ 1 1 2]");
        let r_0d = rt::linalg::matrix_rank((&a_row, rt::from_scalar(1e-7_f64, &row)));
        println!("row stack 0-d array rtol rank:\n{r_0d}");
        assert_eq!(format!("{r_0d}"), "[ 1 1 2]");

        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);
        let a_col = rt::asarray((STACK.to_vec(), [2, 2, 3].f(), &col));
        let rc_default = rt::linalg::matrix_rank(&a_col);
        println!("col stack default rank:\n{rc_default}");
        assert_eq!(format!("{rc_default}"), "[ 2 1 2]");
        println!("col stack rank shape: {:?}", rc_default.shape());
        assert_eq!(format!("{:?}", rc_default.shape()), "[3]");
        let rc_arr = rt::linalg::matrix_rank((&a_col, rt::asarray((vec![1e-7_f64; 3], [3].f(), &col))));
        println!("col stack array rtol rank:\n{rc_arr}");
        assert_eq!(format!("{rc_arr}"), "[ 1 1 2]");
        let rc_bcast = rt::linalg::matrix_rank((&a_col, rt::asarray((vec![1e-7_f64], [1].f(), &col))));
        println!("col stack broadcast array rtol rank:\n{rc_bcast}");
        assert_eq!(format!("{rc_bcast}"), "[ 1 1 2]");
        assert_eq!(r_default.raw().as_slice(), rc_default.raw().as_slice());
        assert_eq!(r_arr.raw().as_slice(), rc_arr.raw().as_slice());

        let z_row: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::zeros_f(([0usize, 3], &row)).unwrap().into_dim::<Ix2>();
        let rz = rt::linalg::matrix_rank(&z_row);
        println!("0x3 rank:\n{rz}");
        assert_eq!(format!("{rz}"), "0");
        println!("0x3 rank shape: {:?}", rz.shape());
        assert_eq!(format!("{:?}", rz.shape()), "[]");
        let eb_row: Tensor<f64, DeviceOpenBLAS, Ix3> = rt::zeros_f(([0usize, 2, 2], &row)).unwrap().into_dim::<Ix3>();
        let reb = rt::linalg::matrix_rank(&eb_row);
        println!("empty batch rank:\n{reb}");
        assert_eq!(format!("{reb}"), "[]");
        println!("empty batch rank shape: {:?}", reb.shape());
        assert_eq!(format!("{:?}", reb.shape()), "[0]");
        let z_col: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::zeros_f(([3usize, 0], &col)).unwrap().into_dim::<Ix2>();
        let rzc = rt::linalg::matrix_rank(&z_col);
        println!("col 3x0 rank:\n{rzc}");
        assert_eq!(format!("{rzc}"), "0");
        let eb_col: Tensor<f64, DeviceOpenBLAS, Ix3> = rt::zeros_f(([2usize, 2, 0], &col)).unwrap().into_dim::<Ix3>();
        let rebc = rt::linalg::matrix_rank(&eb_col);
        println!("col empty batch rank:\n{rebc}");
        assert_eq!(format!("{rebc}"), "[]");
        assert_eq!(format!("{:?}", rebc.shape()), "[0]");
    }

    #[test]
    fn doc_matrix_rank_refusals_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let mut other = DeviceFaer::default();
        other.set_default_order(ColMajor);

        // fewer than two dimensions
        let v = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::matrix_rank_f(&v).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(format!("{err}").contains("expected at least 2 dimensions"), "{err}");

        // the infallible spelling unwraps the error and panics; `_f` is the
        // error-reporting form
        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = rt::linalg::matrix_rank(&v);
        }))
        .is_err();
        std::panic::set_hook(prev_hook);
        println!("infallible matrix_rank panicked on 1-D input: {panicked}");
        assert_eq!(format!("{panicked}"), "true");

        // an array tolerance on another device is refused, even for an empty input
        let a = rt::asarray((STACK.to_vec(), [3, 2, 2].c(), &device));
        let bad = rt::from_scalar(1e-7_f64, &other);
        let err = rt::linalg::matrix_rank_f((&a, bad.clone())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::DeviceMismatch(_)), "{err}");
        assert!(format!("{err}").contains("matrix_rank: rtol is on a different device"), "{err}");
        let empty: Tensor<f64, DeviceFaer, Ix3> = rt::zeros_f(([0usize, 2, 2], &device)).unwrap().into_dim::<Ix3>();
        let err = rt::linalg::matrix_rank_f((&empty, bad)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::DeviceMismatch(_)), "{err}");

        // a per-matrix tolerance that does not broadcast to the batch
        let bad_shape = rt::asarray((vec![1e-7_f64, 1e-7], [2].c(), &device));
        let err = rt::linalg::matrix_rank_f((&a, bad_shape)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(format!("{err}").contains("Broadcasting failed"), "{err}");

        // a single matrix accepts only a 0-d array tolerance; a shape `[1]` array
        // passes the up-front broadcast check and then fails in the generic
        // `broadcast_to` step (the exact message is device-specific)
        let single = rt::asarray((GRADED.to_vec(), [2, 2].c(), &device));
        let bad_single = rt::asarray((vec![1e-7_f64], [1].c(), &device));
        let err = rt::linalg::matrix_rank_f((&single, bad_single)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(format!("{err}").contains("Cannot broadcast to a shape with fewer dimensions"), "{err}");
    }

    #[test]
    fn doc_matrix_rank_refusals_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let mut other = DeviceOpenBLAS::default();
        other.set_default_order(ColMajor);

        let v = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::matrix_rank_f(&v).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(format!("{err}").contains("expected at least 2 dimensions"), "{err}");

        let a = rt::asarray((STACK.to_vec(), [3, 2, 2].c(), &device));
        let bad = rt::from_scalar(1e-7_f64, &other);
        let err = rt::linalg::matrix_rank_f((&a, bad.clone())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::DeviceMismatch(_)), "{err}");
        assert!(format!("{err}").contains("matrix_rank: rtol is on a different device"), "{err}");
        let empty: Tensor<f64, DeviceOpenBLAS, Ix3> = rt::zeros_f(([0usize, 2, 2], &device)).unwrap().into_dim::<Ix3>();
        let err = rt::linalg::matrix_rank_f((&empty, bad)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::DeviceMismatch(_)), "{err}");

        let bad_shape = rt::asarray((vec![1e-7_f64, 1e-7], [2].c(), &device));
        let err = rt::linalg::matrix_rank_f((&a, bad_shape)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(format!("{err}").contains("Broadcasting failed"), "{err}");

        // unlike the faer device, the BLAS validation rejects a non-batch-shaped
        // array tolerance for a single matrix up front with a dedicated message
        let single = rt::asarray((GRADED.to_vec(), [2, 2].c(), &device));
        let bad_single = rt::asarray((vec![1e-7_f64], [1].c(), &device));
        let err = rt::linalg::matrix_rank_f((&single, bad_single)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(format!("{err}").contains("matrix_rank: rtol shape [1] must broadcast to the batch shape []"), "{err}");
    }

    #[test]
    fn doc_matrix_rank_paired_orders_faer() {
        // the same shape `[2, 2, 3]` holds two 2x3 matrices under RowMajor and
        // three 2x2 matrices under ColMajor
        let mut row = DeviceFaer::default();
        row.set_default_order(RowMajor);
        let mut col = DeviceFaer::default();
        col.set_default_order(ColMajor);
        let data = vec![1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let a_row = rt::asarray((data.clone(), [2, 2, 3].c(), &row));
        let r_row = rt::linalg::matrix_rank(&a_row);
        let l1 = format!("row-major ranks: {}", r_row);
        println!("{l1}");
        assert_eq!(l1, "row-major ranks: [ 2 1]");
        let l2 = format!("row-major ranks shape: {:?}", r_row.shape());
        println!("{l2}");
        assert_eq!(l2, "row-major ranks shape: [2]");
        let a_col = rt::asarray((data, [2, 2, 3].f(), &col));
        let r_col = rt::linalg::matrix_rank(&a_col);
        let l3 = format!("column-major ranks: {}", r_col);
        println!("{l3}");
        assert_eq!(l3, "column-major ranks: [ 1 1 0]");
        let l4 = format!("column-major ranks shape: {:?}", r_col.shape());
        println!("{l4}");
        assert_eq!(l4, "column-major ranks shape: [3]");
    }
}
