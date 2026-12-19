//! User-facing prelude of rstsr-core.
//!
//! - [`rstsr_traits`]: API traits backing the operations (e.g. `OpAddAPI`).
//! - [`rstsr_structs`]: tensor and device types ([`Tensor`], [`TensorView`], [`DeviceCpu`], ...).
//! - [`rstsr_funcs`]: free functions (the `rt::` surface: `arange`, `sin`, `sum`, ...).
//! - [`rstsr_macros`]: macros ([`tensor_from_nested!`], [`allclose!`]).
//!
//! The [`rt`] module re-exports all of the above for one-line access, e.g.
//! `rt::arange((3, &device))`.

pub mod rstsr_traits {
    //! Re-exports the API traits backing tensor operations, creation, storage, and devices.
    pub use rstsr_common::prelude::rstsr_traits::*;

    pub use crate::format::DeviceFormatAPI;
    pub use crate::storage::conversion::DeviceChangeAPI;
    pub use crate::storage::data::{DataAPI, DataCloneAPI, DataForceMutAPI, DataIntoCowAPI, DataMutAPI, DataOwnedAPI};
    pub use crate::storage::device::{DeviceAPI, DeviceBaseAPI, DeviceRawAPI, DeviceStorageAPI, DeviceToCpuAPI};
    pub use crate::tensor::asarray::AsArrayAPI;
    pub use crate::tensor::creation::{
        ArangeAPI, EmptyAPI, EmptyLikeAPI, EyeAPI, FromNestedArrayAPI, FullAPI, FullLikeAPI, LinspaceAPI, OnesAPI,
        OnesLikeAPI, TrilAPI, TriuAPI, ZerosAPI, ZerosLikeAPI,
    };
    pub use crate::tensor::creation_from_tensor::{
        ConcatAPI, DiagAPI, HStackAPI, MeshgridAPI, StackAPI, UnstackAPI, VStackAPI,
    };
    pub use crate::tensor::device_conversion::{TensorChangeFromDevice, TensorDeviceChangeAPI};
    pub use crate::tensor::ext_conversion::IntoRSTSR;
    pub use crate::tensor::manipulation::exports::BroadcastArraysAPI;
    pub use crate::tensor::operators::op_binary_common::{
        TensorATan2API, TensorCopySignAPI, TensorEqualAPI, TensorExtAddAPI, TensorExtBitAndAPI, TensorExtBitOrAPI,
        TensorExtBitXorAPI, TensorExtDivAPI, TensorExtMulAPI, TensorExtShlAPI, TensorExtShrAPI, TensorExtSubAPI,
        TensorFloorDivideAPI, TensorGreaterAPI, TensorGreaterEqualAPI, TensorHypotAPI, TensorLessAPI,
        TensorLessEqualAPI, TensorLogAddExpAPI, TensorMaximumAPI, TensorMinimumAPI, TensorNotEqualAPI, TensorPowAPI,
    };
    pub use crate::tensor::operators::op_clip::{ClipSideArg, TensorClipAPI};
    pub use crate::tensor::operators::op_unary_common::{
        TensorAbsAPI, TensorAcosAPI, TensorAcoshAPI, TensorAsinAPI, TensorAsinhAPI, TensorAtanAPI, TensorAtanhAPI,
        TensorCeilAPI, TensorConjAPI, TensorCosAPI, TensorCoshAPI, TensorExpAPI, TensorExpm1API, TensorExtNegAPI,
        TensorFloorAPI, TensorImagAPI, TensorInvAPI, TensorIsFiniteAPI, TensorIsInfAPI, TensorIsNanAPI, TensorLog10API,
        TensorLog1pAPI, TensorLog2API, TensorLogAPI, TensorRealAPI, TensorRoundAPI, TensorSignAPI, TensorSignBitAPI,
        TensorSinAPI, TensorSinhAPI, TensorSqrtAPI, TensorSquareAPI, TensorTanAPI, TensorTanhAPI, TensorTruncAPI,
    };
    pub use crate::tensor::operators::op_where::TensorWhereAPI;
    pub use crate::tensor::ownership_conversion::{TensorIntoOwnedAPI, TensorViewAPI, TensorViewMutAPI};
    pub use crate::tensor::reduction::TensorSumBoolAPI;

    #[cfg(feature = "rayon")]
    pub use crate::feature_rayon::DeviceRayonAPI;
}

pub mod rstsr_structs {
    //! Re-exports the tensor, view, mutable, device, layout, flag, and argument types.
    pub use rstsr_common::prelude::rstsr_structs::*;

    pub use crate::device_cpu_serial::device::DeviceCpuSerial;
    #[cfg(feature = "faer")]
    pub use crate::device_faer::device::DeviceFaer;
    pub use crate::DeviceCpu;

    pub use crate::tensor::tensor_mutable::{
        overwritable_convert, overwritable_convert_with_order, TensorMutable, TensorMutable1, TensorMutable2,
    };
    pub use crate::{
        Tensor, TensorAny, TensorArc, TensorBase, TensorCow, TensorMut, TensorRef, TensorReference, TensorView,
        TensorViewMut,
    };

    pub use rstsr_common::axis_index::{AxesIndex, AxisIndex};
    pub use rstsr_common::layout::indexer::Indexer;
    pub use rstsr_common::layout::slice::SliceI;

    pub use crate::tensor::array_indexer::{ArrayIndexArgs, ArrayIndexer};

    pub use crate::tensor::operators::op_clip::{ClipArgs, ClipSide};

    pub use crate::operators::searching::{SearchSide, SearchSortedArgs};
    pub use crate::operators::sorting::SortArgs;
    pub use crate::tensor::manipulation::exports::{RepeatArg, RepeatArgs, ReshapeArgs, RollArgs};
    pub use crate::tensor::reduction::{CumulativeArgs, ReduceArgs, VarArgs};
    pub use crate::tensor::set::{UniqueAll, UniqueCounts, UniqueInverse};
}

pub mod rstsr_funcs {
    //! Re-exports the free functions for tensor creation, indexing, manipulation,
    //! operators, reductions, searching, nonzero, diff, set, sorting, linalg, and ext linalg.
    pub use crate::tensor::adv_indexing::{
        bool_select, bool_select_f, index_put, index_put_f, index_select, index_select_f, mask_assign, mask_assign_f,
        mask_fill, mask_fill_f, mask_select, mask_select_f, put_along_axis, put_along_axis_f, take, take_along_axis,
        take_along_axis_f, take_f,
    };
    pub use crate::tensor::array_indexing::{array_index, array_index_assign, array_index_assign_f, array_index_f};
    pub use crate::tensor::asarray::{asarray, asarray_f};
    pub use crate::tensor::astype::{astype, astype_f};
    pub use crate::tensor::creation::{
        arange, arange_f, assume_init, assume_init_f, empty, empty_f, empty_like, empty_like_f, eye, eye_f,
        from_scalar, from_scalar_f, full, full_f, full_like, full_like_f, linspace, linspace_f, ones, ones_f,
        ones_like, ones_like_f, tril, tril_f, triu, triu_f, uninit, uninit_f, zeros, zeros_f, zeros_like, zeros_like_f,
    };
    pub use crate::tensor::creation_from_tensor::{
        atleast_1d, atleast_1d_f, atleast_2d, atleast_2d_f, atleast_3d, atleast_3d_f, concat, concat_f, concatenate,
        concatenate_f, diag, diag_f, hstack, hstack_f, into_atleast_1d, into_atleast_1d_f, into_atleast_2d,
        into_atleast_2d_f, into_atleast_3d, into_atleast_3d_f, meshgrid, meshgrid_f, stack, stack_f, unstack,
        unstack_f, vstack, vstack_f,
    };
    pub use crate::tensor::indexing::{
        diagonal, diagonal_f, diagonal_mut, diagonal_mut_f, into_diagonal, into_diagonal_f, into_diagonal_mut,
        into_diagonal_mut_f, into_slice, into_slice_f, slice, slice_f, slice_mut, slice_mut_f,
    };
    pub use crate::tensor::manipulation::exports::{
        broadcast_arrays, broadcast_arrays_f, broadcast_into, broadcast_into_f, broadcast_shapes, broadcast_shapes_f,
        broadcast_to, broadcast_to_f, change_contig, change_contig_f, change_layout, change_layout_f, change_prefer,
        change_prefer_f, change_shape, change_shape_f, change_shape_with_args, change_shape_with_args_f, expand_dims,
        expand_dims_f, flip, flip_f, into_broadcast, into_broadcast_f, into_compatible_shape, into_compatible_shape_f,
        into_contig, into_contig_f, into_dim, into_dim_f, into_dyn, into_expand_dims, into_expand_dims_f, into_flip,
        into_flip_f, into_layout, into_layout_f, into_moveaxis, into_moveaxis_f, into_permute_dims,
        into_permute_dims_f, into_prefer, into_prefer_f, into_reverse_axes, into_shape, into_shape_f,
        into_shape_with_args, into_shape_with_args_f, into_squeeze, into_squeeze_f, into_swapaxes, into_swapaxes_f,
        into_transpose, into_transpose_f, into_unsqueeze, into_unsqueeze_f, moveaxis, moveaxis_f, permute_dims,
        permute_dims_f, repeat, repeat_f, reshape, reshape_f, reshape_with_args, reshape_with_args_f,
        reshapeable_without_copy, reverse_axes, roll, roll_f, squeeze, squeeze_f, swapaxes, swapaxes_f, tile, tile_f,
        to_broadcast, to_broadcast_f, to_compatible_shape, to_compatible_shape_f, to_contig, to_contig_f, to_dim,
        to_dim_f, to_dyn, to_layout, to_layout_f, to_prefer, to_prefer_f, to_shape, to_shape_f, to_shape_with_args,
        to_shape_with_args_f, transpose, transpose_f, unsqueeze, unsqueeze_f,
    };

    // triangular pack/unpack
    pub use crate::tensor::operators::exports::{
        pack_tri, pack_tri_f, pack_tri_with_output, pack_tri_with_output_f, pack_tril, pack_tril_f, pack_triu,
        pack_triu_f, unpack_tri, unpack_tri_f, unpack_tri_with_output, unpack_tri_with_output_f, unpack_tril,
        unpack_tril_f, unpack_triu, unpack_triu_f,
    };
    // binary arithmetics
    pub use crate::tensor::operators::exports::{
        add, add_f, add_with_output, add_with_output_f, div, div_f, div_with_output, div_with_output_f, mul, mul_f,
        mul_with_output, mul_with_output_f, rem, rem_f, rem_with_output, rem_with_output_f, sub, sub_f,
        sub_with_output, sub_with_output_f,
    };
    // binary arithmetics with assignment
    pub use crate::tensor::operators::exports::{
        add_assign, add_assign_f, div_assign, div_assign_f, mul_assign, mul_assign_f, rem_assign, rem_assign_f,
        sub_assign, sub_assign_f,
    };
    // binary bitwise
    pub use crate::tensor::operators::exports::{
        bitand, bitand_f, bitand_with_output, bitand_with_output_f, bitor, bitor_f, bitor_with_output,
        bitor_with_output_f, bitxor, bitxor_f, bitxor_with_output, bitxor_with_output_f, shl, shl_f, shl_with_output,
        shl_with_output_f, shr, shr_f, shr_with_output, shr_with_output_f,
    };
    // binary bitwise with assignment
    pub use crate::tensor::operators::exports::{
        bitand_assign, bitand_assign_f, bitor_assign, bitor_assign_f, bitxor_assign, bitxor_assign_f, shl_assign,
        shl_assign_f, shr_assign, shr_assign_f,
    };
    // unary arithmetics
    pub use crate::tensor::operators::exports::{neg, neg_f, not, not_f, positive, positive_f};
    // unary common functions
    pub use crate::tensor::operators::exports::{
        abs, abs_f, acos, acos_f, acosh, acosh_f, asin, asin_f, asinh, asinh_f, atan, atan_f, atanh, atanh_f, ceil,
        ceil_f, conj, conj_f, cos, cos_f, cosh, cosh_f, exp, exp_f, expm1, expm1_f, ext_neg, ext_neg_f, floor, floor_f,
        imag, imag_f, inv, inv_f, is_finite, is_finite_f, is_inf, is_inf_f, is_nan, is_nan_f, log, log10, log10_f,
        log1p, log1p_f, log2, log2_f, log_f, real, real_f, reciprocal, reciprocal_f, round, round_f, sign, sign_f,
        signbit, signbit_f, sin, sin_f, sinh, sinh_f, sqrt, sqrt_f, square, square_f, tan, tan_f, tanh, tanh_f, trunc,
        trunc_f,
    };
    // binary common functions
    pub use crate::tensor::operators::exports::{
        atan2, atan2_f, clip, clip_f, copysign, copysign_f, eq, eq_f, equal, equal_f, equal_than, equal_than_f,
        ext_add, ext_add_f, ext_bitand, ext_bitand_f, ext_bitor, ext_bitor_f, ext_bitxor, ext_bitxor_f, ext_div,
        ext_div_f, ext_mul, ext_mul_f, ext_shl, ext_shl_f, ext_shr, ext_shr_f, ext_sub, ext_sub_f, floor_divide,
        floor_divide_f, ge, ge_f, greater, greater_equal, greater_equal_f, greater_equal_to, greater_equal_to_f,
        greater_f, greater_than, greater_than_f, gt, gt_f, hypot, hypot_f, le, le_f, less, less_equal, less_equal_f,
        less_equal_to, less_equal_to_f, less_f, less_than, less_than_f, log_add_exp, log_add_exp_f, lt, lt_f, maximum,
        maximum_f, minimum, minimum_f, ne, ne_f, nextafter, nextafter_f, not_equal, not_equal_f, not_equal_to,
        not_equal_to_f, pow, pow_f, r#where, where_f,
    };
    // reduction
    pub use crate::tensor::reduction::{
        all, all_all, all_all_f, all_axes, all_axes_f, all_f, all_with_args, all_with_args_f, allclose, allclose_all,
        allclose_all_f, allclose_f, any, any_all, any_all_f, any_axes, any_axes_f, any_f, any_with_args,
        any_with_args_f, argmax, argmax_all, argmax_all_f, argmax_axes, argmax_axes_f, argmax_f, argmax_with_args,
        argmax_with_args_f, argmin, argmin_all, argmin_all_f, argmin_axes, argmin_axes_f, argmin_f, argmin_with_args,
        argmin_with_args_f, count_nonzero, count_nonzero_all, count_nonzero_all_f, count_nonzero_axes,
        count_nonzero_axes_f, count_nonzero_f, count_nonzero_with_args, count_nonzero_with_args_f, cumulative_prod,
        cumulative_prod_f, cumulative_prod_with_dtype, cumulative_prod_with_dtype_f, cumulative_sum, cumulative_sum_f,
        cumulative_sum_with_dtype, cumulative_sum_with_dtype_f, l2_norm, l2_norm_all, l2_norm_all_f, l2_norm_axes,
        l2_norm_axes_f, l2_norm_f, l2_norm_with_args, l2_norm_with_args_f, max, max_all, max_all_f, max_axes,
        max_axes_f, max_f, max_with_args, max_with_args_f, mean, mean_all, mean_all_f, mean_axes, mean_axes_f, mean_f,
        mean_with_args, mean_with_args_f, mean_with_dtype, mean_with_dtype_f, min, min_all, min_all_f, min_axes,
        min_axes_f, min_f, min_with_args, min_with_args_f, nanargmax, nanargmax_all, nanargmax_all_f, nanargmax_axes,
        nanargmax_axes_f, nanargmax_f, nanargmax_with_args, nanargmax_with_args_f, nanargmin, nanargmin_all,
        nanargmin_all_f, nanargmin_axes, nanargmin_axes_f, nanargmin_f, nanargmin_with_args, nanargmin_with_args_f,
        prod, prod_all, prod_all_f, prod_axes, prod_axes_f, prod_f, prod_with_args, prod_with_args_f, prod_with_dtype,
        prod_with_dtype_f, reduce_all, reduce_all_f, reduce_axes, reduce_axes_f, reduce_with_args, reduce_with_args_f,
        std, std_all, std_all_f, std_axes, std_axes_f, std_f, std_with_args, std_with_args_f, std_with_dtype,
        std_with_dtype_f, sum, sum_all, sum_all_f, sum_axes, sum_axes_f, sum_f, sum_with_args, sum_with_args_f,
        sum_with_dtype, sum_with_dtype_f, unraveled_argmax, unraveled_argmax_all, unraveled_argmax_all_f,
        unraveled_argmax_axes, unraveled_argmax_axes_f, unraveled_argmax_f, unraveled_argmax_with_args,
        unraveled_argmax_with_args_f, unraveled_argmin, unraveled_argmin_all, unraveled_argmin_all_f,
        unraveled_argmin_axes, unraveled_argmin_axes_f, unraveled_argmin_f, unraveled_argmin_with_args,
        unraveled_argmin_with_args_f, var, var_all, var_all_f, var_axes, var_axes_f, var_f, var_with_args,
        var_with_args_f, var_with_dtype, var_with_dtype_f,
    };
    // searching
    pub use crate::tensor::searching::searchsorted;
    pub use crate::tensor::searching::searchsorted_f;
    // searching
    pub use crate::tensor::nonzero::nonzero;
    pub use crate::tensor::nonzero::nonzero_f;
    // diff
    pub use crate::tensor::diff::{diff, diff_f};
    // set functions
    pub use crate::tensor::set::{
        isin, isin_f, unique_all, unique_all_f, unique_counts, unique_counts_f, unique_inverse, unique_inverse_f,
        unique_values, unique_values_f,
    };
    // sorting
    pub use crate::tensor::sorting::{
        argsort, argsort_custom, argsort_custom_f, argsort_f, sort, sort_custom, sort_custom_f, sort_f,
    };
    // ext linalg (array-api promotion-compatible linalg operations)
    pub use crate::tensor::ext_linalg::exports::{
        ext_cross, ext_cross_f, ext_matmul, ext_matmul_f, ext_outer, ext_outer_f, ext_tensordot, ext_tensordot_f,
        ext_vecdot, ext_vecdot_f,
    };
    // linalg (array-api's basic linalg operations, not the rstsr-linalg-traits)
    pub use crate::tensor::linalg::exports::{
        cross, cross_f, into_matrix_transpose, into_matrix_transpose_f, matmul, matmul_f, matmul_from, matmul_from_f,
        matmul_with_output, matmul_with_output_f, matrix_transpose, matrix_transpose_f, outer, outer_f, outer_from,
        outer_from_f, tensordot, tensordot_f, tensordot_from, tensordot_from_f, trace, trace_f, trace_with_dtype,
        trace_with_dtype_f, vecdot, vecdot_f, vecdot_from, vecdot_from_f,
    };
}

pub mod rstsr_macros {
    //! Re-exports the `allclose!` and `tensor_from_nested!` macros plus `rstsr-common` macros.
    pub use crate::{allclose, tensor_from_nested};
    pub use rstsr_common::prelude::rstsr_macros::*;
}

// final re-exports

pub use rstsr_macros::*;
pub use rstsr_structs::*;
pub use rstsr_traits::*;

#[allow(unused_imports)]
pub mod rt {
    //! Re-exports this prelude's traits, structs, functions, and macros, plus
    //! the `rstsr-common` prelude.
    pub use rstsr_common::prelude::rt::*;

    pub use super::rstsr_funcs;
    pub use super::rstsr_macros;
    pub use super::rstsr_structs;
    pub use super::rstsr_traits;

    pub use super::rstsr_funcs::*;
    pub use super::rstsr_macros::*;
    pub use super::rstsr_structs::*;
    pub use super::rstsr_traits::*;
}
