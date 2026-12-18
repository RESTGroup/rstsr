//! Indexer and arguments of array indexing (fancy indexing).
//!
//! [`ArrayIndexer`] is the per-axis indexer of array indexing; it extends the
//! basic [`Indexer`] with integer-array indexers (the "array indexing" of
//! rstsr, i.e. fancy indexing) and boolean-array indexers, plus host-slice
//! carriers (`OneDim*`) that exist to widen the conversion surface and are
//! lowered to the array variants while parsing.
//!
//! [`ArrayIndexArgs`] is the argument group of [`array_index`]; the accepted
//! outer call forms are documented on that anchor.

use crate::prelude_dev::*;

/// Indexer of array indexing.
///
/// The indexers of [`array_index`]
/// mirror the per-axis indexers of NumPy's `x[...]`:
///
/// - [`ArrayIndexer::Basic`]: basic indexer, see [`Indexer`].
/// - [`ArrayIndexer::ArrayIndex`]: an integer tensor indexing one axis.
/// - [`ArrayIndexer::ArrayBool`]: a boolean tensor indexing axes.
/// - [`ArrayIndexer::OneDimIndex`] / [`ArrayIndexer::OneDimBool`]: host slices carried through the
///   `From` conversions; lowering turns them into the tensor variants.
pub enum ArrayIndexer<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    /// Basic indexer (slice / integer select / new axis / ellipsis).
    Basic(Indexer),
    /// Integer-array indexer: the tensor indexes one axis by its entries.
    ArrayIndex(Tensor<isize, B, IxD>),
    /// Boolean-array indexer: a mask, consuming as many axes as its rank (they
    /// must each equal the indexed axis size or be zero) and contributing one
    /// dimension of its `true` count.
    ///
    /// A zero-dimensional boolean is rejected.
    ArrayBool(Tensor<bool, B, IxD>),
    /// One-dimensional host integer list, lowered to
    /// [`ArrayIndexer::ArrayIndex`].
    OneDimIndex(Vec<isize>),
    /// One-dimensional host boolean list, lowered to
    /// [`ArrayIndexer::ArrayBool`].
    OneDimBool(Vec<bool>),
}

/// Arguments of array indexing: the per-axis indexers.
///
/// One entry per indexed axis, exactly like NumPy's `x[i, j, k]`; axes not
/// mentioned are taken in full. The accepted outer call forms (and the
/// list-versus-tuple and `None`-versus-`()` distinctions) are documented on
/// [`array_index`].
pub struct ArrayIndexArgs<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    /// The indexers, one per indexed axis.
    pub indexers: Vec<ArrayIndexer<B>>,
}

impl<B> ArrayIndexArgs<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    /// Arguments from an explicit list of indexers.
    pub fn new(indexers: Vec<ArrayIndexer<B>>) -> Self {
        Self { indexers }
    }
}

/* #region indexer conversions */

macro_rules! impl_from_slice_to_array_indexer {
    ($($t:ty),*) => {
        $(
            impl<B> From<$t> for ArrayIndexer<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: $t) -> Self {
                    Self::Basic(Indexer::Slice(value.into()))
                }
            }

            impl<B> From<$t> for ArrayIndexArgs<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: $t) -> Self {
                    Self::new(vec![value.into()])
                }
            }
        )*
    };
}

impl_from_slice_to_array_indexer!(
    SliceI,
    core::ops::Range<isize>,
    core::ops::RangeFrom<isize>,
    core::ops::RangeTo<isize>,
    core::ops::Range<usize>,
    core::ops::RangeFrom<usize>,
    core::ops::RangeTo<usize>,
    core::ops::Range<i32>,
    core::ops::RangeFrom<i32>,
    core::ops::RangeTo<i32>,
    core::ops::RangeFull
);

impl<B> From<Indexer> for ArrayIndexer<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    fn from(value: Indexer) -> Self {
        Self::Basic(value)
    }
}

impl<B> From<Indexer> for ArrayIndexArgs<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    fn from(value: Indexer) -> Self {
        Self::new(vec![value.into()])
    }
}

/// `None` is the new-axis indexer (as in basic slicing); `Some(n)` is rejected
/// as an error rather than panicking, so the fallible entry points stay
/// fallible.
impl<B> TryFrom<Option<usize>> for ArrayIndexer<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    type Error = Error;

    fn try_from(value: Option<usize>) -> Result<Self> {
        match value {
            None => Ok(Self::Basic(Indexer::Insert)),
            Some(_) => rstsr_raise!(
                InvalidValue,
                "Only `None` is accepted as a new axis in array indexing; use an integer to select an index."
            ),
        }
    }
}

impl<B> TryFrom<Option<usize>> for ArrayIndexArgs<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    type Error = Error;

    fn try_from(value: Option<usize>) -> Result<Self> {
        Ok(Self::new(vec![value.try_into()?]))
    }
}

macro_rules! impl_from_int_to_array_indexer {
    ($($t:ty),*) => {
        $(
            impl<B> From<$t> for ArrayIndexer<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: $t) -> Self {
                    Self::Basic(Indexer::Select(value as isize))
                }
            }

            impl<B> From<$t> for ArrayIndexArgs<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: $t) -> Self {
                    Self::new(vec![value.into()])
                }
            }
        )*
    };
}

impl_from_int_to_array_indexer!(usize, isize, u32, i32, u64, i64);

/* #endregion */

/* #region host one-dimensional list conversions */

macro_rules! impl_from_one_dim_to_array_indexer {
    ($($t:ty),*) => {
        $(
            impl<B> From<Vec<$t>> for ArrayIndexer<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: Vec<$t>) -> Self {
                    Self::OneDimIndex(value.into_iter().map(|v| v as isize).collect())
                }
            }

            impl<B> From<&Vec<$t>> for ArrayIndexer<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: &Vec<$t>) -> Self {
                    value.as_slice().into()
                }
            }

            impl<B> From<&[$t]> for ArrayIndexer<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: &[$t]) -> Self {
                    Self::OneDimIndex(value.iter().map(|&v| v as isize).collect())
                }
            }

            impl<B, const N: usize> From<[$t; N]> for ArrayIndexer<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: [$t; N]) -> Self {
                    Self::OneDimIndex(value.into_iter().map(|v| v as isize).collect())
                }
            }

            impl<B, const N: usize> From<&[$t; N]> for ArrayIndexer<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: &[$t; N]) -> Self {
                    value.as_slice().into()
                }
            }

            impl<B> From<Vec<$t>> for ArrayIndexArgs<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: Vec<$t>) -> Self {
                    Self::new(vec![value.into()])
                }
            }

            impl<B> From<&Vec<$t>> for ArrayIndexArgs<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: &Vec<$t>) -> Self {
                    Self::new(vec![value.into()])
                }
            }

            impl<B> From<&[$t]> for ArrayIndexArgs<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: &[$t]) -> Self {
                    Self::new(vec![value.into()])
                }
            }

            impl<B, const N: usize> From<[$t; N]> for ArrayIndexArgs<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: [$t; N]) -> Self {
                    Self::new(vec![value.into()])
                }
            }

            impl<B, const N: usize> From<&[$t; N]> for ArrayIndexArgs<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: &[$t; N]) -> Self {
                    Self::new(vec![value.into()])
                }
            }
        )*
    };
}

impl_from_one_dim_to_array_indexer!(isize, usize, u32, i32, u64, i64);

macro_rules! impl_from_bool_list_to_array_indexer {
    ($($t:ty),*) => {
        $(
            impl<B> From<$t> for ArrayIndexer<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: $t) -> Self {
                    Self::OneDimBool(value.to_vec())
                }
            }

            impl<B> From<$t> for ArrayIndexArgs<B>
            where
                B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            {
                fn from(value: $t) -> Self {
                    Self::new(vec![value.into()])
                }
            }
        )*
    };
}

impl_from_bool_list_to_array_indexer!(Vec<bool>, &Vec<bool>, &[bool]);
impl<B, const N: usize> From<[bool; N]> for ArrayIndexer<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    fn from(value: [bool; N]) -> Self {
        Self::OneDimBool(value.to_vec())
    }
}

impl<B, const N: usize> From<[bool; N]> for ArrayIndexArgs<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    fn from(value: [bool; N]) -> Self {
        Self::new(vec![value.into()])
    }
}

impl<B, const N: usize> From<&[bool; N]> for ArrayIndexer<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    fn from(value: &[bool; N]) -> Self {
        Self::OneDimBool(value.to_vec())
    }
}

impl<B, const N: usize> From<&[bool; N]> for ArrayIndexArgs<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    fn from(value: &[bool; N]) -> Self {
        Self::new(vec![value.into()])
    }
}

/* #endregion */

/* #region tensor conversions */

/// An integer tensor used as an array indexer.
///
/// A zero-dimensional tensor is *not* an array indexer: it is equivalent to
/// [`Indexer::Select`] of its only entry, and is lowered accordingly while
/// parsing (see [`array_index`]).
impl<R, B> From<TensorAny<R, isize, B, IxD>> for ArrayIndexer<B>
where
    R: DataCloneAPI<Data = <B as DeviceRawAPI<isize>>::Raw>,
    R::Data: Clone,
    B: DeviceAPI<isize>
        + DeviceRawAPI<bool>
        + DeviceRawAPI<MaybeUninit<isize>>
        + DeviceCreationAnyAPI<isize>
        + OpAssignAPI<isize, IxD>,
    <B as DeviceRawAPI<isize>>::Raw: Clone,
{
    fn from(value: TensorAny<R, isize, B, IxD>) -> Self {
        Self::ArrayIndex(value.into_owned())
    }
}

impl<R, B> From<&TensorAny<R, isize, B, IxD>> for ArrayIndexer<B>
where
    R: DataCloneAPI<Data = <B as DeviceRawAPI<isize>>::Raw>,
    R::Data: Clone,
    B: DeviceAPI<isize>
        + DeviceRawAPI<bool>
        + DeviceRawAPI<MaybeUninit<isize>>
        + DeviceCreationAnyAPI<isize>
        + OpAssignAPI<isize, IxD>,
    <B as DeviceRawAPI<isize>>::Raw: Clone,
{
    fn from(value: &TensorAny<R, isize, B, IxD>) -> Self {
        Self::ArrayIndex(value.to_owned())
    }
}

impl<R, B> From<TensorAny<R, bool, B, IxD>> for ArrayIndexer<B>
where
    R: DataCloneAPI<Data = <B as DeviceRawAPI<bool>>::Raw>,
    R::Data: Clone,
    B: DeviceAPI<bool>
        + DeviceRawAPI<isize>
        + DeviceRawAPI<MaybeUninit<bool>>
        + DeviceCreationAnyAPI<bool>
        + OpAssignAPI<bool, IxD>,
    <B as DeviceRawAPI<bool>>::Raw: Clone,
{
    fn from(value: TensorAny<R, bool, B, IxD>) -> Self {
        Self::ArrayBool(value.into_owned())
    }
}

impl<R, B> From<&TensorAny<R, bool, B, IxD>> for ArrayIndexer<B>
where
    R: DataCloneAPI<Data = <B as DeviceRawAPI<bool>>::Raw>,
    R::Data: Clone,
    B: DeviceAPI<bool>
        + DeviceRawAPI<isize>
        + DeviceRawAPI<MaybeUninit<bool>>
        + DeviceCreationAnyAPI<bool>
        + OpAssignAPI<bool, IxD>,
    <B as DeviceRawAPI<bool>>::Raw: Clone,
{
    fn from(value: &TensorAny<R, bool, B, IxD>) -> Self {
        Self::ArrayBool(value.to_owned())
    }
}

impl<R, B> From<TensorAny<R, isize, B, IxD>> for ArrayIndexArgs<B>
where
    R: DataCloneAPI<Data = <B as DeviceRawAPI<isize>>::Raw>,
    R::Data: Clone,
    B: DeviceAPI<isize>
        + DeviceRawAPI<bool>
        + DeviceRawAPI<MaybeUninit<isize>>
        + DeviceCreationAnyAPI<isize>
        + OpAssignAPI<isize, IxD>,
    <B as DeviceRawAPI<isize>>::Raw: Clone,
{
    fn from(value: TensorAny<R, isize, B, IxD>) -> Self {
        Self::new(vec![value.into()])
    }
}

impl<R, B> From<&TensorAny<R, isize, B, IxD>> for ArrayIndexArgs<B>
where
    R: DataCloneAPI<Data = <B as DeviceRawAPI<isize>>::Raw>,
    R::Data: Clone,
    B: DeviceAPI<isize>
        + DeviceRawAPI<bool>
        + DeviceRawAPI<MaybeUninit<isize>>
        + DeviceCreationAnyAPI<isize>
        + OpAssignAPI<isize, IxD>,
    <B as DeviceRawAPI<isize>>::Raw: Clone,
{
    fn from(value: &TensorAny<R, isize, B, IxD>) -> Self {
        Self::new(vec![value.into()])
    }
}

impl<R, B> From<TensorAny<R, bool, B, IxD>> for ArrayIndexArgs<B>
where
    R: DataCloneAPI<Data = <B as DeviceRawAPI<bool>>::Raw>,
    R::Data: Clone,
    B: DeviceAPI<bool>
        + DeviceRawAPI<isize>
        + DeviceRawAPI<MaybeUninit<bool>>
        + DeviceCreationAnyAPI<bool>
        + OpAssignAPI<bool, IxD>,
    <B as DeviceRawAPI<bool>>::Raw: Clone,
{
    fn from(value: TensorAny<R, bool, B, IxD>) -> Self {
        Self::new(vec![value.into()])
    }
}

impl<R, B> From<&TensorAny<R, bool, B, IxD>> for ArrayIndexArgs<B>
where
    R: DataCloneAPI<Data = <B as DeviceRawAPI<bool>>::Raw>,
    R::Data: Clone,
    B: DeviceAPI<bool>
        + DeviceRawAPI<isize>
        + DeviceRawAPI<MaybeUninit<bool>>
        + DeviceCreationAnyAPI<bool>
        + OpAssignAPI<bool, IxD>,
    <B as DeviceRawAPI<bool>>::Raw: Clone,
{
    fn from(value: &TensorAny<R, bool, B, IxD>) -> Self {
        Self::new(vec![value.into()])
    }
}

/* #endregion */

/* #region arguments conversions */

impl<B> From<ArrayIndexer<B>> for ArrayIndexArgs<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    fn from(value: ArrayIndexer<B>) -> Self {
        Self::new(vec![value])
    }
}

impl<B> From<Vec<ArrayIndexer<B>>> for ArrayIndexArgs<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    fn from(value: Vec<ArrayIndexer<B>>) -> Self {
        Self::new(value)
    }
}

impl<B> From<()> for ArrayIndexArgs<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    fn from(_: ()) -> Self {
        Self::new(vec![])
    }
}

impl<B> TryFrom<AxesIndex<ArrayIndexer<B>>> for ArrayIndexArgs<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
{
    type Error = Error;

    fn try_from(value: AxesIndex<ArrayIndexer<B>>) -> Result<Self> {
        match value {
            AxesIndex::Val(value) => Ok(Self::new(vec![value])),
            AxesIndex::Vec(value) => Ok(Self::new(value)),
            AxesIndex::None => {
                rstsr_raise!(InvalidValue, "array_index requires an explicit index; AxesIndex::None is not accepted.")?
            },
        }
    }
}

/// Tuple of indexers, one per indexed axis (like NumPy's `x[i, j, k]`).
///
/// Note the difference between a tuple (several indexers) and a host slice or
/// vector (a single one-dimensional index array): `(a, b)` indexes two axes by
/// two indexers, while `[a, b]` is a single index array indexing one axis.
macro_rules! impl_from_tuple_to_array_index_args {
    ($($f:ident),+) => {
        impl<B, $($f,)+> TryFrom<($($f,)+)> for ArrayIndexArgs<B>
        where
            B: DeviceRawAPI<isize> + DeviceRawAPI<bool>,
            $($f: TryInto<ArrayIndexer<B>, Error: Into<Error>>,)+
        {
            type Error = Error;

            fn try_from(value: ($($f,)+)) -> Result<Self> {
                #[allow(non_snake_case)]
                let ($($f,)+) = value;
                Ok(Self::new(vec![$($f.try_into().map_err(Into::into)?,)+]))
            }
        }
    };
}

impl_from_tuple_to_array_index_args!(F1);
impl_from_tuple_to_array_index_args!(F1, F2);
impl_from_tuple_to_array_index_args!(F1, F2, F3);
impl_from_tuple_to_array_index_args!(F1, F2, F3, F4);
impl_from_tuple_to_array_index_args!(F1, F2, F3, F4, F5);
impl_from_tuple_to_array_index_args!(F1, F2, F3, F4, F5, F6);

/* #endregion */
