//! Host reads through `DeviceChangeAPI`: a column-major GPU operand must reach
//! the host as the same logical matrix, whichever order the CPU device keeps,
//! and a padded or offset view must contribute only its visible elements.

use crate::backend::prelude_dev::*;
use rstsr::prelude::*;

/// The read the shared conformance body does: transfer keeping the operand
/// layout, then gather into the host device's own order.
fn read_host<'a, R, D>(t: &'a TensorAny<R, f64, DeviceCuda, D>, order: FlagOrder) -> Tensor<f64, DeviceCpuSerial, D>
where
    D: DimAPI,
    R: DataCloneAPI<Data = <DeviceCuda as DeviceRawAPI<f64>>::Raw>,
    DeviceCuda: DeviceChangeAPI<'a, DeviceCpuSerial, R, f64, D>,
    <DeviceCuda as DeviceChangeAPI<'a, DeviceCpuSerial, R, f64, D>>::ReprTo: DataIntoCowAPI<'a>,
{
    let mut cpu = DeviceCpuSerial::default();
    cpu.set_default_order(order);
    let host = DeviceChangeAPI::to_device(t, &cpu).rstsr_unwrap();
    host.into_contig(cpu.default_order())
}

#[test]
fn test_col_major_operand_to_row_major_cpu() {
    if !crate::backend::registry::is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
    let device = DeviceCuda::default();
    let a = rt::asarray((vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
    let a_c = a.into_contig(ColMajor);
    assert!(a_c.f_contig());

    let h = read_host(&a_c, RowMajor);
    assert_eq!(h.layout().stride(), &[3, 1]);
    assert_eq!(h.raw(), &vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "row-major host values");
    // an element whose flat position differs between the two orders, so a
    // buffer read that ignores the layout gives the wrong value
    assert_eq!(h[[1, 0]], 4.0, "indexes the logical element");

    let c = read_host(&a_c, ColMajor);
    assert_eq!(c.layout().stride(), &[1, 2]);
    assert_eq!(c.raw(), &vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0], "column-major host values");
    assert_eq!(c[[0, 1]], 2.0, "the logical matrix is the same");
}

#[test]
fn test_padded_operand_reads_visible_window() {
    if !crate::backend::registry::is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
    let device = DeviceCuda::default();
    // 3x4 storage: the leading 2x3 block is what a factorizer is given
    let full =
        rt::asarray((vec![11.0, 12.0, 13.0, 99.0, 21.0, 22.0, 23.0, 99.0, 0.0, 0.0, 0.0, 0.0], [3, 4].c(), &device));
    let a = full.slice((..2, ..3)).into_dim::<Ix2>();
    assert!(!a.c_contig(), "the operand is padded");

    let h = read_host(&a, RowMajor);
    assert_eq!(h.layout().shape(), &[2, 3]);
    assert_eq!(h.raw(), &vec![11.0, 12.0, 13.0, 21.0, 22.0, 23.0], "padded rows are not read");
}

#[test]
fn test_col_major_device_reads_device_order() {
    if !crate::backend::registry::is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
    let mut device = DeviceCuda::default();
    device.set_default_order(ColMajor);
    // no `.c()`: the shape alone lets the device order pick the layout, and the
    // flat data is then the storage order of that layout
    let a = rt::asarray((vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0], [2, 3], &device)).into_dim::<Ix2>();
    assert!(a.f_contig(), "operands are created in the device order");

    let h = read_host(&a, device.default_order());
    assert_eq!(h.raw(), &vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0], "the host copy keeps the device order");
    // fixture comparisons relayout first: row-major values whatever the device order
    assert_eq!(h.into_contig(RowMajor).raw(), &vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}
