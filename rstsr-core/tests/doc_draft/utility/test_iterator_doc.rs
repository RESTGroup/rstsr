//! Doc-draft twins of the iterator docstrings.

#[allow(unused_imports)]
use crate::test_utils::*;
use rstsr::prelude::*;

use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod doc_iter {
    use super::*;
    static FUNC: &str = "doc_iter";

    #[test]
    fn test_doc() {
        crate::specify_test!("test_doc");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((6, &device)).into_shape([2, 3]);
        let collected: Vec<i32> = a.view().iter().cloned().collect();
        println!("{collected:?}");
        // [0, 1, 2, 3, 4, 5]
        assert_eq!(collected, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(format!("{collected:?}"), "[0, 1, 2, 3, 4, 5]");

        // the traversal order follows the device default order
        device.set_default_order(ColMajor);
        let c = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
        let collected_col: Vec<i32> = c.view().iter().cloned().collect();
        println!("{collected_col:?}");
        // [0, 3, 1, 4, 2, 5]
        assert_eq!(format!("{collected_col:?}"), "[0, 3, 1, 4, 2, 5]");
        device.set_default_order(RowMajor);

        // indexed iteration yields logical indices
        let pairs: Vec<_> = a.view().indexed_iter().map(|(idx, v)| (idx.to_vec(), *v)).collect();
        println!("{pairs:?}");
        // [([0, 0], 0), ([0, 1], 1), ([0, 2], 2), ([1, 0], 3), ([1, 1], 4), ([1, 2], 5)]
        let expected =
            vec![(vec![0, 0], 0), (vec![0, 1], 1), (vec![0, 2], 2), (vec![1, 0], 3), (vec![1, 1], 4), (vec![1, 2], 5)];
        assert_eq!(pairs, expected);

        // iter_mut writes through
        let mut b: Tensor<i32, _> = rt::zeros(([2, 2], &device));
        for (i, x) in b.view_mut().iter_mut().enumerate() {
            *x = i as i32;
        }
        println!("{b}");
        // [[ 0 1]
        //  [ 2 3]]
        assert_eq!(format!("{b}"), "[[ 0 1]\n [ 2 3]]");
    }
}

#[cfg(test)]
mod doc_axes_iter {
    use super::*;
    static FUNC: &str = "doc_axes_iter";

    #[test]
    fn test_doc() {
        crate::specify_test!("test_doc");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::arange((6, &device)).into_shape([2, 3]);

        // iterate along axis 0: two views of shape (3,)
        for v in a.view().axes_iter(0) {
            println!("{v}");
        }
        // [ 0 1 2]
        // [ 3 4 5]

        // iterate along the last axis: three views of shape (2,)
        for v in a.view().axes_iter(-1) {
            println!("{v}");
        }
        // [ 0 3]
        // [ 1 4]
        // [ 2 5]

        // collect to check
        let rows: Vec<_> = a.view().axes_iter(0).map(|v| v.to_vec()).collect();
        assert_eq!(rows, vec![vec![0, 1, 2], vec![3, 4, 5]]);
        let cols: Vec<_> = a.view().axes_iter(-1).map(|v| v.to_vec()).collect();
        assert_eq!(cols, vec![vec![0, 3], vec![1, 4], vec![2, 5]]);

        // # Overload List snippet: one call per distinct behavior
        // single axis
        println!("{}", a.view().axes_iter(0).next().unwrap());
        // [ 0 1 2]
        // several axes: one view per index combination (0-dimensional here)
        println!("{}", a.view().axes_iter([0, 1]).count());
        // 6
        // empty axes: one whole-tensor view
        println!("{}", a.view().axes_iter(()).next().unwrap());
        // [[ 0 1 2]
        //  [ 3 4 5]]
        assert_eq!(format!("{}", a.view().axes_iter(0).next().unwrap()), "[ 0 1 2]");
        assert_eq!(a.view().axes_iter([0, 1]).count(), 6);
        assert_eq!(format!("{}", a.view().axes_iter(()).next().unwrap()), "[[ 0 1 2]\n [ 3 4 5]]");

        // axes_iter_mut writes through
        let mut b: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        for mut v in b.view_mut().axes_iter_mut(0) {
            v += 1;
        }
        println!("{b}");
        // [[ 1 1 1]
        //  [ 1 1 1]]
        assert_eq!(format!("{b}"), "[[ 1 1 1]\n [ 1 1 1]]");
    }
}

#[cfg(test)]
mod doc_indexed_axes_iter {
    use super::*;
    static FUNC: &str = "doc_indexed_axes_iter";

    #[test]
    fn test_doc() {
        crate::specify_test!("test_doc");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);

        // one axis: each step yields the axis position and the row view
        let rows: Vec<String> = a.view().indexed_axes_iter(0).map(|(idx, view)| format!("{idx:?} {view}")).collect();
        println!("{}", rows.join("\n"));
        // [0] [ 0 1 2]
        // [1] [ 3 4 5]
        assert_eq!(rows, ["[0] [ 0 1 2]", "[1] [ 3 4 5]"]);
        assert_eq!(rows.join("\n"), "[0] [ 0 1 2]\n[1] [ 3 4 5]");

        // several axes: traversal follows the device default order (RowMajor -> C)
        let cells: Vec<String> =
            a.view().indexed_axes_iter([0, 1]).map(|(idx, view)| format!("{idx:?} {view}")).collect();
        println!("{}", cells.join("\n"));
        // [0, 0] 0
        // [0, 1] 1
        // [0, 2] 2
        // [1, 0] 3
        // [1, 1] 4
        // [1, 2] 5
        assert_eq!(cells, ["[0, 0] 0", "[0, 1] 1", "[0, 2] 2", "[1, 0] 3", "[1, 1] 4", "[1, 2] 5"]);
        assert_eq!(cells.join("\n"), "[0, 0] 0\n[0, 1] 1\n[0, 2] 2\n[1, 0] 3\n[1, 1] 4\n[1, 2] 5");

        // ColMajor device default order
        device.set_default_order(ColMajor);
        let a_col = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);

        // one axis: the visit order is the same under either device order
        let rows_col: Vec<String> =
            a_col.view().indexed_axes_iter(0).map(|(idx, view)| format!("{idx:?} {view}")).collect();
        println!("{}", rows_col.join("\n"));
        // [0] [ 0 1 2]
        // [1] [ 3 4 5]
        assert_eq!(rows_col, rows);

        // several axes: traversal follows the device default order (ColMajor -> F)
        let cells_col: Vec<String> =
            a_col.view().indexed_axes_iter([0, 1]).map(|(idx, view)| format!("{idx:?} {view}")).collect();
        println!("{}", cells_col.join("\n"));
        // [0, 0] 0
        // [1, 0] 3
        // [0, 1] 1
        // [1, 1] 4
        // [0, 2] 2
        // [1, 2] 5
        assert_eq!(cells_col, ["[0, 0] 0", "[1, 0] 3", "[0, 1] 1", "[1, 1] 4", "[0, 2] 2", "[1, 2] 5"]);
        assert_eq!(cells_col.join("\n"), "[0, 0] 0\n[1, 0] 3\n[0, 1] 1\n[1, 1] 4\n[0, 2] 2\n[1, 2] 5");
        assert_ne!(cells_col, cells);

        device.set_default_order(RowMajor);
    }
}

#[cfg(test)]
mod doc_indexed_axes_iter_mut {
    use super::*;
    static FUNC: &str = "doc_indexed_axes_iter_mut";

    #[test]
    fn test_doc() {
        crate::specify_test!("test_doc");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        // one axis: add 1 to every row view
        let mut b: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let mut order_axis0 = vec![];
        for (idx, mut view) in b.view_mut().indexed_axes_iter_mut(0) {
            order_axis0.push(idx);
            view += 1;
        }
        println!("{order_axis0:?}");
        // [[0], [1]]
        println!("{b}");
        // [[ 1 1 1]
        //  [ 1 1 1]]
        assert_eq!(format!("{order_axis0:?}"), "[[0], [1]]");
        assert_eq!(format!("{b}"), "[[ 1 1 1]\n [ 1 1 1]]");

        // several axes: write the visit step into each cell; traversal follows
        // the device default order (RowMajor -> C)
        let mut c: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let mut order_cells = vec![];
        for (step, (idx, mut view)) in c.view_mut().indexed_axes_iter_mut([0, 1]).enumerate() {
            order_cells.push(format!("{step} {idx:?}"));
            view.fill(step as i32);
        }
        println!("{}", order_cells.join("\n"));
        // 0 [0, 0]
        // 1 [0, 1]
        // 2 [0, 2]
        // 3 [1, 0]
        // 4 [1, 1]
        // 5 [1, 2]
        println!("{c}");
        // [[ 0 1 2]
        //  [ 3 4 5]]
        assert_eq!(order_cells, ["0 [0, 0]", "1 [0, 1]", "2 [0, 2]", "3 [1, 0]", "4 [1, 1]", "5 [1, 2]"]);
        assert_eq!(order_cells.join("\n"), "0 [0, 0]\n1 [0, 1]\n2 [0, 2]\n3 [1, 0]\n4 [1, 1]\n5 [1, 2]");
        assert_eq!(format!("{c}"), "[[ 0 1 2]\n [ 3 4 5]]");

        // ColMajor device default order
        device.set_default_order(ColMajor);

        // one axis: same visit order and same written tensor under both orders
        let mut b_col: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let mut order_axis0_col = vec![];
        for (idx, mut view) in b_col.view_mut().indexed_axes_iter_mut(0) {
            order_axis0_col.push(idx);
            view += 1;
        }
        println!("{order_axis0_col:?}");
        // [[0], [1]]
        println!("{b_col}");
        // [[ 1 1 1]
        //  [ 1 1 1]]
        assert_eq!(format!("{order_axis0_col:?}"), "[[0], [1]]");
        assert_eq!(format!("{b_col}"), "[[ 1 1 1]\n [ 1 1 1]]");
        assert_eq!(order_axis0_col, order_axis0);

        // several axes: traversal follows the device default order (ColMajor -> F)
        let mut c_col: Tensor<i32, _> = rt::zeros(([2, 3], &device));
        let mut order_cells_col = vec![];
        for (step, (idx, mut view)) in c_col.view_mut().indexed_axes_iter_mut([0, 1]).enumerate() {
            order_cells_col.push(format!("{step} {idx:?}"));
            view.fill(step as i32);
        }
        println!("{}", order_cells_col.join("\n"));
        // 0 [0, 0]
        // 1 [1, 0]
        // 2 [0, 1]
        // 3 [1, 1]
        // 4 [0, 2]
        // 5 [1, 2]
        println!("{c_col}");
        // [[ 0 2 4]
        //  [ 1 3 5]]
        assert_eq!(order_cells_col, ["0 [0, 0]", "1 [1, 0]", "2 [0, 1]", "3 [1, 1]", "4 [0, 2]", "5 [1, 2]"]);
        assert_eq!(order_cells_col.join("\n"), "0 [0, 0]\n1 [1, 0]\n2 [0, 1]\n3 [1, 1]\n4 [0, 2]\n5 [1, 2]");
        assert_eq!(format!("{c_col}"), "[[ 0 2 4]\n [ 1 3 5]]");
        assert_ne!(order_cells_col, order_cells);

        device.set_default_order(RowMajor);
    }
}
