//! Listings for the CPU threading and parallel BLAS page.
//!
//! CPU-only: the rayon pools of `DeviceFaer` and `DeviceOpenBLAS`, and the
//! thread control of the linked OpenBLAS library. No GPU device is constructed.

use rstsr::prelude::*;

#[test]
fn example_thread_pool() {
    // ANCHOR: thread_pool_01
    use rt::blas::BlasThreadAPI;

    // A CPU threaded device value owns a rayon pool; `new(n)` sets its width.
    let faer2 = DeviceFaer::new(2);
    let blas = DeviceOpenBLAS::new(2);
    assert_eq!(faer2.get_num_threads(), 2);
    assert_eq!(blas.get_num_threads(), 2);
    assert_eq!(faer2.get_pool().current_num_threads(), 2);
    assert!(std::ptr::eq(faer2.get_current_pool().unwrap(), faer2.get_pool()));

    // `new(0)` and `default()` copy the current rayon pool width.
    let auto_faer = DeviceFaer::new(0);
    let auto_blas = DeviceOpenBLAS::default();
    assert_eq!(auto_faer.get_num_threads(), rayon::current_num_threads());
    assert_eq!(auto_blas.get_num_threads(), rayon::current_num_threads());

    // The pool belongs to the device value: clones share it, a new value builds
    // one of its own.
    let faer_clone = faer2.clone();
    let same_pool_on_clone = std::ptr::eq(faer_clone.get_pool(), faer2.get_pool());
    let fresh_pool_on_new = !std::ptr::eq(DeviceFaer::new(2).get_pool(), faer2.get_pool());
    assert!(same_pool_on_clone);
    assert!(fresh_pool_on_new);

    // `set_num_threads` replaces the owned pool with one of the new width.
    let mut faer_rebuilt = DeviceFaer::new(1);
    faer_rebuilt.set_num_threads(3);
    assert_eq!(faer_rebuilt.get_num_threads(), 3);
    assert_eq!(faer_rebuilt.get_pool().current_num_threads(), 3);

    // The pool covers RSTSR's own rayon-backed operations. It does not set the
    // external BLAS library's thread count, which `BlasThreadAPI` controls.
    let blas_threads = blas.with_blas_num_threads(1, || blas.get_blas_num_threads());
    assert_eq!(blas_threads, 1);
    assert_eq!(blas.get_num_threads(), 2);

    // Rebuilding the pool does not change the BLAS library's count either.
    let blas_before = blas.get_blas_num_threads();
    let mut blas_rebuilt = DeviceOpenBLAS::new(2);
    blas_rebuilt.set_num_threads(3);
    assert_eq!(blas_rebuilt.get_num_threads(), 3);
    let blas_after = blas_rebuilt.get_blas_num_threads();
    assert_eq!(blas_after, blas_before);

    println!("DeviceFaer::new(2): pool threads = {}", faer2.get_num_threads());
    println!(
        "DeviceFaer::new(0) follows the current rayon pool = {}",
        auto_faer.get_num_threads() == rayon::current_num_threads()
    );
    println!(
        "DeviceOpenBLAS::default() follows the current rayon pool = {}",
        auto_blas.get_num_threads() == rayon::current_num_threads()
    );
    println!("clone shares the pool = {same_pool_on_clone}, new(2) builds its own pool = {fresh_pool_on_new}");
    println!("set_num_threads(3): pool threads = {}", faer_rebuilt.get_num_threads());
    println!(
        "set_num_threads(3) on DeviceOpenBLAS: pool threads = {}, BLAS threads unchanged = {}",
        blas_rebuilt.get_num_threads(),
        blas_after == blas_before
    );
    println!(
        "DeviceOpenBLAS::new(2): pool threads = {}, BLAS threads inside with_blas_num_threads(1) = {}",
        blas.get_num_threads(),
        blas_threads
    );
    // output:
    // DeviceFaer::new(2): pool threads = 2
    // DeviceFaer::new(0) follows the current rayon pool = true
    // DeviceOpenBLAS::default() follows the current rayon pool = true
    // clone shares the pool = true, new(2) builds its own pool = true
    // set_num_threads(3): pool threads = 3
    // set_num_threads(3) on DeviceOpenBLAS: pool threads = 3, BLAS threads unchanged = true
    // DeviceOpenBLAS::new(2): pool threads = 2, BLAS threads inside with_blas_num_threads(1) = 1
    // ANCHOR_END: thread_pool_01
}

#[test]
fn example_blas_thread_api() {
    // ANCHOR: thread_blas_01
    use rt::blas::BlasThreadAPI;

    // `new(2)` sets the device's rayon pool; it does not touch the BLAS library.
    let device = DeviceOpenBLAS::new(2);
    let initial = device.get_blas_num_threads();
    assert_eq!(device.get_num_threads(), 2);

    // For this device, the trait reads and writes OpenBLAS's thread count.
    let inside_1 = device.with_blas_num_threads(1, || device.get_blas_num_threads());
    let after_1 = device.get_blas_num_threads();
    assert_eq!(inside_1, 1);
    assert_eq!(after_1, initial);

    device.set_blas_num_threads(2);
    let read_back = device.get_blas_num_threads();
    assert_eq!(read_back, 2);

    // On an OpenMP build this writes the calling thread's OpenMP ICV; on a
    // pthread build it writes OpenBLAS's process-global count. The rayon pool is
    // unchanged. The closure form restores the previous value unless it panics.
    let inside_3 = device.with_blas_num_threads(3, || device.get_blas_num_threads());
    let after_3 = device.get_blas_num_threads();
    assert_eq!(inside_3, 3);
    assert_eq!(after_3, 2);
    assert_eq!(device.get_num_threads(), 2);

    device.set_blas_num_threads(initial);
    assert_eq!(device.get_blas_num_threads(), initial);

    // An inner wrapper replaces an outer wrapper while it runs, then the
    // outer value is restored. RSTSR's matmul wrapper acts as an inner call;
    // BLAS linalg ref_impls honor an active outer pin instead.
    let (nested_inside, nested_after) = device.with_blas_num_threads(1, || {
        let nested_inside = device.with_blas_num_threads(2, || device.get_blas_num_threads());
        (nested_inside, device.get_blas_num_threads())
    });
    assert_eq!(nested_inside, 2);
    assert_eq!(nested_after, 1);
    assert_eq!(device.get_blas_num_threads(), initial);

    println!("with_blas_num_threads(1): inside = {inside_1}, then restored to initial = {}", after_1 == initial);
    println!("set_blas_num_threads(2): read back = {read_back}, rayon pool = {}", device.get_num_threads());
    println!("with_blas_num_threads(3): inside = {inside_3}, then restored to 2 = {}", after_3 == 2);
    println!("nested wrapper: inner = {nested_inside}, outer after = {nested_after}");
    // output:
    // with_blas_num_threads(1): inside = 1, then restored to initial = true
    // set_blas_num_threads(2): read back = 2, rayon pool = 2
    // with_blas_num_threads(3): inside = 3, then restored to 2 = true
    // nested wrapper: inner = 2, outer after = 1
    // ANCHOR_END: thread_blas_01
}

#[test]
fn example_parallel_iter() {
    // ANCHOR: thread_parallel_iter_01
    use rayon::prelude::*;

    // Unpinned matmul and linalg paths size each BLAS call with this expression.
    fn call_threads(device: &DeviceOpenBLAS) -> usize {
        device.get_current_pool().map_or(1, |pool| pool.current_num_threads())
    }

    let device = DeviceOpenBLAS::new(2);
    let pool_width = device.get_num_threads();
    // Two axis tasks per pool worker: the task count comes from the pool width,
    // not from an assumed number of rayon workers.
    let n_tasks = 2 * pool_width;
    let a = rt::arange(((n_tasks * 3 * 4) as f64, &device)).into_shape([n_tasks, 3, 4]);
    let b = rt::arange((16.0, &device)).into_shape([4, 4]);

    // Outside a rayon worker, the device's own pool is selected, so a top-level
    // matmul or linalg call sets the BLAS width to the pool width for its call.
    let outside_pool = device.get_current_pool().is_some();
    let outside_threads = call_threads(&device);
    assert!(outside_pool);
    assert_eq!(outside_threads, pool_width);

    // In any rayon worker `get_current_pool()` is `None`: RSTSR's own kernels use
    // the parent pool or run serially, and matmul or linalg sets the BLAS width to
    // 1 for its call, then restores the previous setting.
    let per_task: Vec<(bool, usize, f64)> = device.get_pool().install(|| {
        a.axes_iter(0)
            .into_par_iter()
            .map(|slice| {
                let has_pool = device.get_current_pool().is_some();
                let threads = call_threads(&device);
                let c = &slice % &b;
                (has_pool, threads, c[[2, 3]])
            })
            .collect()
    });
    assert_eq!(per_task.len(), n_tasks);
    assert!(per_task.iter().all(|&(has_pool, threads, _)| !has_pool && threads == 1));
    let expected: Vec<f64> = (0..n_tasks)
        .map(|i| {
            let c = &a.slice(i) % &b;
            c[[2, 3]]
        })
        .collect();
    assert_eq!(per_task.iter().map(|&(_, _, v)| v).collect::<Vec<_>>(), expected);

    let any_pool = per_task.iter().any(|&(has_pool, _, _)| has_pool);
    let threads_seen: Vec<usize> = per_task.iter().map(|&(_, threads, _)| threads).collect();
    let values: Vec<String> = per_task.iter().map(|&(_, _, v)| format!("{v:.0}")).collect();

    // The printed widths are the requested values of `call_threads`, not read-backs.
    println!("outside a rayon worker: device pool selected = {outside_pool}, requested BLAS width = {outside_threads}");
    println!(
        "inside the {pool_width}-worker device pool, {n_tasks} axis tasks: device pool selected = {any_pool}, requested BLAS width = {threads_seen:?}"
    );
    println!("axis results c[2, 3]: {}", values.join(" "));
    // output:
    // outside a rayon worker: device pool selected = true, requested BLAS width = 2
    // inside the 2-worker device pool, 4 axis tasks: device pool selected = false, requested BLAS width = [1, 1, 1, 1]
    // axis results c[2, 3]: 362 794 1226 1658
    // ANCHOR_END: thread_parallel_iter_01
}

#[test]
fn example_oversubscribe() {
    // ANCHOR: thread_oversubscribe_01
    use rayon::prelude::*;
    use rt::blas::{BlasThreadAPI, GEMM};

    // Independent rayon tasks, each calling a raw multi-threaded BLAS routine.
    // The raw GEMM entry uses the ambient BLAS width; each task sets its own.
    let device = DeviceOpenBLAS::new(2);
    let a: Tensor<f64, DeviceOpenBLAS, Ix2> =
        rt::linspace((0.0, 1.0, 128 * 128, &device)).into_shape([128, 128]).into_dim::<Ix2>();
    let b: Tensor<f64, DeviceOpenBLAS, Ix2> =
        rt::linspace((0.0, 1.0, 128 * 128, &device)).into_shape([128, 128]).into_dim::<Ix2>();
    let tasks = 4usize;
    let inner = 2usize;
    let pool_width = device.get_num_threads();
    assert_eq!(pool_width, 2);
    // More tasks than pool threads, so at most `pool_width` BLAS calls run at once.
    assert!(tasks > pool_width);

    let run_gemm = || GEMM::default().a(a.view()).b(b.view()).build().unwrap().run().unwrap().into_owned();

    // (1) Oversubscribing structure: `tasks` tasks x `inner` BLAS threads, of which
    // at most `pool_width` calls run at once.
    let oversubscribed: Vec<Vec<usize>> = device.get_pool().install(|| {
        (0..tasks)
            .into_par_iter()
            .map(|_| device.with_blas_num_threads(inner, || run_gemm().shape().to_vec()))
            .collect()
    });
    assert!(oversubscribed.iter().all(|shape| shape == &[128, 128]));

    // (2) Outer-parallel alternative: one BLAS thread per task.
    let outer: Vec<Vec<usize>> = device.get_pool().install(|| {
        (0..tasks).into_par_iter().map(|_| device.with_blas_num_threads(1, || run_gemm().shape().to_vec())).collect()
    });
    assert!(outer.iter().all(|shape| shape == &[128, 128]));

    // (3) Inner-parallel alternative: one call using `tasks * inner` threads.
    let inner_requested = tasks * inner;
    let (inner_read_back, inner_shape) = device.with_blas_num_threads(inner_requested, || {
        let c = run_gemm();
        (device.get_blas_num_threads(), c.shape().to_vec())
    });
    // The rule fixes the requested width; a host cap can lower the read-back, so
    // bound it by the request. This listing sets no OpenBLAS pin.
    assert!(inner_read_back >= 1 && inner_read_back <= inner_requested);
    assert_eq!(inner_shape, vec![128, 128]);

    // (4) Batched matmul chooses from the batch size: for a matrix inner product,
    // `n_task >= 4 * pool width` uses outer parallel with 1 BLAS thread per
    // batch; otherwise it keeps the batch loop sequential with pool-width BLAS.
    let pool = pool_width;
    let batch_outer = rt::linspace((0.0, 1.0, 8 * 128 * 128, &device)).into_shape([8, 128, 128]);
    let batch_inner = rt::linspace((0.0, 1.0, 2 * 128 * 128, &device)).into_shape([2, 128, 128]);
    let outer_branch = batch_outer.shape()[0] >= 4 * pool;
    let inner_branch = batch_inner.shape()[0] < 4 * pool;
    assert!(outer_branch);
    assert!(inner_branch);
    let out_outer = &batch_outer % &b;
    let out_inner = &batch_inner % &b;
    assert_eq!(out_outer.shape(), &[8, 128, 128]);
    assert_eq!(out_inner.shape(), &[2, 128, 128]);

    // The branch values are derived from the source rule above, not observed.
    println!(
        "oversubscribing structure: {tasks} tasks x {inner} BLAS threads on a {pool_width}-thread pool: \
         at most {pool_width} calls at once, {} BLAS threads requested",
        pool_width * inner
    );
    println!(
        "outer-parallel alternative: {tasks} tasks x 1 BLAS thread on a {pool_width}-thread pool: \
         at most {pool_width} calls at once, {pool_width} BLAS threads requested"
    );
    println!("inner-parallel alternative: 1 call x {inner_requested} BLAS threads");
    println!(
        "batched [8, 128, 128] @ [128, 128]: shape {:?}, batch rule selects outer-parallel branch (source rule) = {outer_branch}",
        out_outer.shape()
    );
    println!(
        "batched [2, 128, 128] @ [128, 128]: shape {:?}, batch rule selects inner-parallel branch (source rule) = {inner_branch}",
        out_inner.shape()
    );
    // output:
    // oversubscribing structure: 4 tasks x 2 BLAS threads on a 2-thread pool: at most 2 calls at once, 4 BLAS threads requested
    // outer-parallel alternative: 4 tasks x 1 BLAS thread on a 2-thread pool: at most 2 calls at once, 2 BLAS threads requested
    // inner-parallel alternative: 1 call x 8 BLAS threads
    // batched [8, 128, 128] @ [128, 128]: shape [8, 128, 128], batch rule selects outer-parallel branch (source rule) = true
    // batched [2, 128, 128] @ [128, 128]: shape [2, 128, 128], batch rule selects inner-parallel branch (source rule) = true
    // ANCHOR_END: thread_oversubscribe_01
}

#[test]
fn example_thread_identity() {
    // ANCHOR: thread_identity_01
    let d2 = DeviceOpenBLAS::new(2);
    let d4 = DeviceOpenBLAS::new(4);
    assert!(!d2.same_device(&d4));
    assert!(d2.same_device(&DeviceOpenBLAS::new(2)));

    // The thread count is part of the identity, so RSTSR's checked calls refuse
    // operands on different thread counts.
    let a_values = vec![2.0, 0.0, 0.0, 4.0];
    let b_values = vec![8.0, 4.0, 2.0, 6.0];
    let a = rt::asarray((&a_values, [2, 2], &d2));
    let b = rt::asarray((&b_values, [2, 2], &d4));
    assert!(!a.device().same_device(b.device()));

    let result = rt::linalg::solve_general_f((a.view(), b.view()));
    assert!(result.is_err());
    let err = result.err().unwrap();
    assert!(format!("{:?}", err.inner).contains("DeviceMismatch"));

    // Re-homing `b` to the 2-thread device makes the same call valid.
    let b_on_2 = b.change_device(&d2);
    assert!(a.device().same_device(b_on_2.device()));
    let x = rt::linalg::solve_general_f((a.view(), b_on_2.view())).unwrap();
    assert!(x.device().same_device(&d2));
    assert_eq!(x.shape(), &[2, 2]);
    assert_eq!(x[[0, 0]], 4.0);
    assert_eq!(x[[0, 1]], 2.0);
    assert_eq!(x[[1, 0]], 0.5);
    assert_eq!(x[[1, 1]], 1.5);

    println!("same_device(new(2), new(4)) = {}", d2.same_device(&d4));
    println!("same_device(new(2), new(2)) = {}", d2.same_device(&DeviceOpenBLAS::new(2)));
    println!("solve_general_f on thread counts 2 and 4: DeviceMismatch");
    println!("{x}");
    // output:
    // same_device(new(2), new(4)) = false
    // same_device(new(2), new(2)) = true
    // solve_general_f on thread counts 2 and 4: DeviceMismatch
    // [[ 4 2]
    //  [ 0.5 1.5]]
    // ANCHOR_END: thread_identity_01
}

#[test]
fn example_thread_environment() {
    // ANCHOR: thread_env_01
    use rt::blas::BlasThreadAPI;

    // `new(0)` follows the current rayon pool; an explicit count wins.
    let auto = DeviceFaer::new(0);
    let explicit = DeviceFaer::new(3);
    assert_eq!(auto.get_num_threads(), rayon::current_num_threads());
    assert_eq!(explicit.get_num_threads(), 3);

    // A per-call BLAS setting replaces the current setting, then restores it.
    let device = DeviceOpenBLAS::new(2);
    let before = device.get_blas_num_threads();
    let requested = 4;
    let inside = device.with_blas_num_threads(requested, || device.get_blas_num_threads());
    let after = device.get_blas_num_threads();
    // The rule fixes the requested width; a host cap can lower the read-back, so
    // bound the read-back by the request. This listing sets no OpenBLAS pin.
    let inside_within_request = inside >= 1 && inside <= requested;
    let restored_ok = after == before;
    assert!(inside_within_request);
    assert!(restored_ok);

    // Documentation-derived scope, not a measurement: cap and override
    // variables mean a requested thread count alone does not describe a run.
    let auto_ok = auto.get_num_threads() == rayon::current_num_threads();
    let explicit_ok = explicit.get_num_threads() == 3;

    println!("new(0) follows the current rayon pool: {auto_ok}");
    println!("new(3) ignores the rayon pool width: {explicit_ok}");
    println!(
        "with_blas_num_threads({requested}): requested {requested}, read-back at most requested = {inside_within_request}, restored = {restored_ok}"
    );
    println!("documented environment controls:");
    println!("RAYON_NUM_THREADS: influences rayon's global pool; new(0) copies");
    println!("  rayon::current_num_threads() at construction, new(n) uses n");
    println!("OPENBLAS_NUM_THREADS: OpenBLAS process default; it does not set the explicit-setter pin");
    println!("OMP_NUM_THREADS: OpenMP team default; the OpenMP build's setter writes the calling thread's ICV");
    println!("OMP_THREAD_LIMIT: hard cap on the OpenMP team; omp_set_num_threads cannot raise it");
    println!("OMP_DYNAMIC: may reduce the OpenMP team below the requested width");
    println!("OMP_ADAPTIVE: OpenBLAS-specific; cannot override OMP_THREAD_LIMIT or nested serialization");
    println!("BLIS_NUM_THREADS: AOCL/BLIS stores a per-thread width; AOCL then ignores");
    println!("  omp_set_num_threads on that thread until bli_thread_reset()");
    println!("VECLIB_MAXIMUM_THREADS: Accelerate process-wide cap, read once at the first");
    println!("  Accelerate call; only 1 changes behaviour and it cannot raise the width");
    // output:
    // new(0) follows the current rayon pool: true
    // new(3) ignores the rayon pool width: true
    // with_blas_num_threads(4): requested 4, read-back at most requested = true, restored = true
    // documented environment controls:
    // RAYON_NUM_THREADS: influences rayon's global pool; new(0) copies
    //   rayon::current_num_threads() at construction, new(n) uses n
    // OPENBLAS_NUM_THREADS: OpenBLAS process default; it does not set the explicit-setter pin
    // OMP_NUM_THREADS: OpenMP team default; the OpenMP build's setter writes the calling thread's ICV
    // OMP_THREAD_LIMIT: hard cap on the OpenMP team; omp_set_num_threads cannot raise it
    // OMP_DYNAMIC: may reduce the OpenMP team below the requested width
    // OMP_ADAPTIVE: OpenBLAS-specific; cannot override OMP_THREAD_LIMIT or nested serialization
    // BLIS_NUM_THREADS: AOCL/BLIS stores a per-thread width; AOCL then ignores
    //   omp_set_num_threads on that thread until bli_thread_reset()
    // VECLIB_MAXIMUM_THREADS: Accelerate process-wide cap, read once at the first
    //   Accelerate call; only 1 changes behaviour and it cannot raise the width
    // ANCHOR_END: thread_env_01
}

#[test]
fn example_thread_measurement() {
    // ANCHOR: thread_measure_01
    use rstsr_openblas::{openblas_config, threading::get_parallel};
    use rt::blas::{BlasThreadAPI, GEMM};

    // A condition block to record before comparing local runs. It prints
    // conditions only: shapes, layouts, backend build, thread counts, environment.
    let device = DeviceOpenBLAS::new(4);
    let a = rt::linspace((0.0, 1.0, 256 * 256, &device)).into_shape([256, 256]).into_dim::<Ix2>();
    let b = rt::linspace((0.0, 1.0, 256 * 256, &device)).into_shape([256, 256]).into_dim::<Ix2>();
    assert_eq!(a.shape(), &[256, 256]);
    assert_eq!(a.stride(), &[256, 1]);
    assert_eq!(a.layout().offset(), 0);
    assert_eq!(b.shape(), &[256, 256]);
    assert_eq!(b.stride(), &[256, 1]);
    assert_eq!(b.layout().offset(), 0);
    assert_eq!(device.get_num_threads(), 4);
    let order = device.default_order();

    // For this 2-D matmul, RSTSR sets the BLAS width to the pool width (4);
    // an outer with_blas_num_threads wrapper is overridden while the call runs.
    let c = &a % &b;
    assert_eq!(c.shape(), &[256, 256]);
    assert_eq!(c.stride(), &[256, 1]);
    assert_eq!(c.layout().offset(), 0);

    // Raw `rt::blas` drivers have no such wrapper: the per-call setting is in
    // force during the call and can be read back there.
    let (raw_threads, raw_c) = device.with_blas_num_threads(2, || {
        let raw_c = GEMM::default().a(a.view()).b(b.view()).build().unwrap().run().unwrap().into_owned();
        (device.get_blas_num_threads(), raw_c)
    });
    assert_eq!(raw_threads, 2);
    assert_eq!(raw_c.shape(), &[256, 256]);
    assert_eq!(raw_c.stride(), &[256, 1]);

    let available = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0);
    let env_or_unset = |name: &str| std::env::var(name).unwrap_or_else(|_| "<unset>".to_string());

    println!("backend: DeviceOpenBLAS");
    println!("openblas config: {}", openblas_config());
    println!("parallel mode: {:?}", get_parallel());
    println!("available parallelism: {available}");
    println!("dtype: f64");
    println!("device default order: {order:?}");
    println!("pool threads: {}", device.get_num_threads());
    println!("BLAS width set by top-level matmul (pool width): {}", device.get_num_threads());
    println!("BLAS width in raw call under with_blas_num_threads(2): {raw_threads}");
    println!("a: shape {:?}, stride {:?}, offset {}", a.shape(), a.stride(), a.layout().offset());
    println!("b: shape {:?}, stride {:?}, offset {}", b.shape(), b.stride(), b.layout().offset());
    println!("c: shape {:?}, stride {:?}, offset {}", c.shape(), c.stride(), c.layout().offset());
    for name in [
        "RAYON_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "OMP_DYNAMIC",
        "OMP_ADAPTIVE",
        "OMP_PROC_BIND",
        "OMP_PLACES",
        "OMP_WAIT_POLICY",
        "GOMP_SPINCOUNT",
        "GOMP_CPU_AFFINITY",
        "KMP_BLOCKTIME",
        "KMP_AFFINITY",
    ] {
        println!("env {name}={}", env_or_unset(name));
    }
    // output:
    // backend: DeviceOpenBLAS
    // openblas config: OpenBLAS 0.3.32 NO_LAPACKE DYNAMIC_ARCH NO_AFFINITY USE_OPENMP Cooperlake MAX_THREADS=128
    // parallel mode: OpenMP
    // available parallelism: 16
    // dtype: f64
    // device default order: C
    // pool threads: 4
    // BLAS width set by top-level matmul (pool width): 4
    // BLAS width in raw call under with_blas_num_threads(2): 2
    // a: shape [256, 256], stride [256, 1], offset 0
    // b: shape [256, 256], stride [256, 1], offset 0
    // c: shape [256, 256], stride [256, 1], offset 0
    // env RAYON_NUM_THREADS=16
    // env OPENBLAS_NUM_THREADS=16
    // env OMP_NUM_THREADS=16
    // env OMP_THREAD_LIMIT=<unset>
    // env OMP_DYNAMIC=<unset>
    // env OMP_ADAPTIVE=<unset>
    // env OMP_PROC_BIND=<unset>
    // env OMP_PLACES=<unset>
    // env OMP_WAIT_POLICY=<unset>
    // env GOMP_SPINCOUNT=<unset>
    // env GOMP_CPU_AFFINITY=<unset>
    // env KMP_BLOCKTIME=<unset>
    // env KMP_AFFINITY=<unset>
    // ANCHOR_END: thread_measure_01
}
