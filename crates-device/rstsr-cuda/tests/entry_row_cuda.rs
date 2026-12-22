mod test_utils;

pub use rstsr::prelude::*;
pub use std::sync::LazyLock;
pub use test_utils::TestCfg;

pub use rstsr::cuda::prelude::DeviceCuda as DeviceType;

pub static TESTCFG: LazyLock<TestCfg<DeviceType>> = LazyLock::new(|| {
    let mut device = DeviceType::default();
    device.set_default_order(RowMajor);
    // NaN argmax/argmin on a non-C-contiguous operand is not supported by the
    // CUDA kernel (it asks the caller to `to_contig` first); skip these two.
    // Gapped multi-axis reductions (axes [0, 2] of a C-contiguous 3-D tensor) are
    // likewise outside the CUDA reduce planner's one-contiguous-block contract.
    TestCfg::init(
        device,
        vec![
            "reduction::custom_argmax_nan::test_nan_skipped",
            "reduction::custom_argmin_nan::test_nan_skipped",
            "reduction::custom_with_args::test_sum_keepdims_3d_gapped",
        ],
        None,
    )
});

#[test]
fn core_api_get_index() {
    let mut device = TESTCFG.device.clone();
    device.set_default_order(RowMajor);

    let a = rt::arange((6, &device)).into_shape([2, 3]);
    assert_eq!(a.get_index([1, 2]), 5);
    assert_eq!(a.get_index_f([1, 2]).unwrap(), 5);
    assert!(a.get_index_f([0]).is_err());
    assert!(a.get_index_f([2, 0]).is_err());
    assert_eq!(a.into_shape([6]).to_vec(), vec![0, 1, 2, 3, 4, 5]);

    // strided and offset 1-D views gather through the device copy
    let v = rt::arange((6, &device)).into_shape([2, 3]);
    assert_eq!(v.i((1, slice!(0, None, 2))).to_vec(), vec![3, 5]);
    assert_eq!(v.i((0, slice!(1, None, 1))).to_vec(), vec![1, 2]);
}

// Compile-time shared-test selection; paths resolve inside the `core_func` symlink.
#[allow(unused_imports)]
pub mod core_func {
    pub mod creation {
        pub static CATEGORY: &str = "creation";

        #[path = "test_from_scalar.rs"]
        pub mod test_from_scalar;

        #[path = "test_arange.rs"]
        pub mod test_arange;

        #[path = "test_eye.rs"]
        pub mod test_eye;

        #[path = "test_full.rs"]
        pub mod test_full;

        #[path = "test_linspace.rs"]
        pub mod test_linspace;

        #[path = "test_ones.rs"]
        pub mod test_ones;

        #[path = "test_zeros.rs"]
        pub mod test_zeros;

        #[path = "test_tril_triu.rs"]
        pub mod test_tril_triu;
    }
    pub mod creation_from_tensor {
        pub static CATEGORY: &str = "creation_from_tensor";

        #[path = "test_atleast.rs"]
        pub mod test_atleast;

        #[path = "test_concat.rs"]
        pub mod test_concat;

        #[path = "test_diag.rs"]
        pub mod test_diag;

        #[path = "test_hstack.rs"]
        pub mod test_hstack;

        #[path = "test_meshgrid.rs"]
        pub mod test_meshgrid;

        #[path = "test_stack.rs"]
        pub mod test_stack;

        #[path = "test_unstack.rs"]
        pub mod test_unstack;

        #[path = "test_vstack.rs"]
        pub mod test_vstack;
    }
    pub mod dtype {
        pub static CATEGORY: &str = "dtype";

        #[path = "test_astype.rs"]
        pub mod test_astype;
    }
    pub mod indexing {
        pub static CATEGORY: &str = "indexing";

        #[path = "test_array_index.rs"]
        pub mod test_array_index;

        #[path = "test_array_index_assign.rs"]
        pub mod test_array_index_assign;

        #[path = "test_indexing.rs"]
        pub mod test_indexing;

        #[path = "test_index_put_mask_assign.rs"]
        pub mod test_index_put_mask_assign;

        #[path = "test_put_along_axis.rs"]
        pub mod test_put_along_axis;

        #[path = "test_mask_select.rs"]
        pub mod test_mask_select;

        #[path = "test_take_along_axis.rs"]
        pub mod test_take_along_axis;

        #[path = "test_take_along_axis_sort.rs"]
        pub mod test_take_along_axis_sort;
    }
    pub mod linalg {
        pub static CATEGORY: &str = "linalg";

        #[path = "test_cross.rs"]
        pub mod test_cross;

        #[path = "test_matmul.rs"]
        pub mod test_matmul;

        #[path = "test_trace.rs"]
        pub mod test_trace;

        #[path = "test_matrix_transpose.rs"]
        pub mod test_matrix_transpose;

        #[path = "test_outer.rs"]
        pub mod test_outer;

        #[path = "test_vecdot.rs"]
        pub mod test_vecdot;
    }
    pub mod manipulation {
        pub static CATEGORY: &str = "manipulation";

        #[path = "test_broadcast.rs"]
        pub mod test_broadcast;

        #[path = "test_broadcast_shapes.rs"]
        pub mod test_broadcast_shapes;

        #[path = "test_diff.rs"]
        pub mod test_diff;

        #[path = "test_expand_dims.rs"]
        pub mod test_expand_dims;

        #[path = "test_flip.rs"]
        pub mod test_flip;

        #[path = "test_moveaxis.rs"]
        pub mod test_moveaxis;

        #[path = "test_repeat.rs"]
        pub mod test_repeat;

        #[path = "test_reshape.rs"]
        pub mod test_reshape;

        #[path = "test_roll.rs"]
        pub mod test_roll;

        #[path = "test_squeeze.rs"]
        pub mod test_squeeze;

        #[path = "test_tile.rs"]
        pub mod test_tile;

        #[path = "test_to_contig.rs"]
        pub mod test_to_contig;

        #[path = "test_to_layout.rs"]
        pub mod test_to_layout;

        #[path = "test_transpose.rs"]
        pub mod test_transpose;
    }
    pub mod math {
        pub static CATEGORY: &str = "math";

        #[path = "test_unary_math.rs"]
        pub mod test_unary_math;
    }
    pub mod operators {
        pub static CATEGORY: &str = "operators";

        #[path = "test_clip.rs"]
        pub mod test_clip;

        #[path = "test_arithmetic.rs"]
        pub mod test_arithmetic;

        #[path = "test_where.rs"]
        pub mod test_where;

        #[path = "test_comparison.rs"]
        pub mod test_comparison;

        #[path = "test_tri.rs"]
        pub mod test_tri;

        #[path = "test_assignment.rs"]
        pub mod test_assignment;
    }
    pub mod reduction {
        pub static CATEGORY: &str = "reduction";

        #[path = "test_all.rs"]
        pub mod test_all;

        #[path = "test_any.rs"]
        pub mod test_any;

        #[path = "test_argmax.rs"]
        pub mod test_argmax;

        #[path = "test_argmin.rs"]
        pub mod test_argmin;

        #[path = "test_count_nonzero.rs"]
        pub mod test_count_nonzero;

        #[path = "test_cumulative.rs"]
        pub mod test_cumulative;

        #[path = "test_cumulative_dtype.rs"]
        pub mod test_cumulative_dtype;

        #[path = "test_mean.rs"]
        pub mod test_mean;

        #[path = "test_max.rs"]
        pub mod test_max;

        #[path = "test_min.rs"]
        pub mod test_min;

        #[path = "test_nanargmax.rs"]
        pub mod test_nanargmax;

        #[path = "test_nanargmin.rs"]
        pub mod test_nanargmin;

        #[path = "test_prod.rs"]
        pub mod test_prod;

        #[path = "test_reduce_args.rs"]
        pub mod test_reduce_args;

        #[path = "test_reduce_dtype.rs"]
        pub mod test_reduce_dtype;

        #[path = "test_std.rs"]
        pub mod test_std;

        #[path = "test_sum.rs"]
        pub mod test_sum;

        #[path = "test_unraveled_arg.rs"]
        pub mod test_unraveled_arg;

        #[path = "test_var.rs"]
        pub mod test_var;
    }
    pub mod searching {
        pub static CATEGORY: &str = "searching";

        #[path = "test_nonzero.rs"]
        pub mod test_nonzero;

        #[path = "test_searchsorted.rs"]
        pub mod test_searchsorted;
    }
    pub mod set {
        pub static CATEGORY: &str = "set";

        #[path = "test_isin.rs"]
        pub mod test_isin;

        #[path = "test_unique.rs"]
        pub mod test_unique;
    }
    pub mod sorting {
        pub static CATEGORY: &str = "sorting";

        #[path = "test_argsort.rs"]
        pub mod test_argsort;

        #[path = "test_sort.rs"]
        pub mod test_sort;
    }
}

pub mod test_issues {
    #[path = "issue_83.rs"]
    pub mod issue_83;
}
