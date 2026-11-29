//! Einsum / tensordot benchmark cells: the GEMM shapes against the cuBLAS
//! matmul chain (the acceptance yardstick), the non-GEMM contractions
//! (batched, multi-operand paths, the tblis docstring form), and the
//! per-call host cost (planning on a small shape vs the plan-cache hit).
//!
//! Output: one `family,dtype,shape,path,median_ms,metric` CSV line per cell
//! (TFLOP/s for the GEMM-shaped cells, GB/s for the reduction, us for the
//! host-cost cells), then the same as a markdown table. `RSTSR_BENCH_TIME`
//! is the time budget per repeat in seconds (default 0.2) and
//! `RSTSR_BENCH_REPEAT` the number of repeats (default 5).
//!
//! Run: cargo bench --bench bench_einsum   (or: cargo run --release --bench bench_einsum)

// The einsum layer exists only under the `cutensor_bindings` cfg (CUDA >= 12.0 pins).
#![cfg_attr(not(cutensor_bindings), allow(dead_code, unused_imports))]

use num::Complex;
use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;
use rstsr_cuda::registry::is_available;
use std::time::Instant;

fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

/// Time `f` on `d`: the iteration count from one timed call, then the median
/// of `repeat` runs.
fn bench_cell<T>(d: &DeviceCuda, mut f: impl FnMut() -> T) -> f64 {
    let budget = std::env::var("RSTSR_BENCH_TIME").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.2);
    let repeat = std::env::var("RSTSR_BENCH_REPEAT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(5);
    for _ in 0..3 {
        let _ = f();
    }
    d.synchronize();
    let t0 = Instant::now();
    let _ = f();
    d.synchronize();
    let one = t0.elapsed().as_secs_f64().max(1e-7);
    let n_iter = ((budget / one) as usize).clamp(1, 5000);
    let mut samples = Vec::with_capacity(repeat);
    for _ in 0..repeat {
        let t0 = Instant::now();
        for _ in 0..n_iter {
            let _ = f();
        }
        d.synchronize();
        samples.push(t0.elapsed().as_secs_f64() / n_iter as f64);
    }
    samples.sort_by(|x, y| x.total_cmp(y));
    samples[samples.len() / 2]
}

/// Wall time of the FIRST call (cold: planning, cache fill) and then the
/// median of the warm repeats.
fn cold_warm_ms<T>(d: &DeviceCuda, mut f: impl FnMut() -> T) -> (f64, f64) {
    let repeat = std::env::var("RSTSR_BENCH_REPEAT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(5);
    let mut samples = Vec::with_capacity(repeat);
    d.synchronize();
    let t0 = Instant::now();
    let _ = f();
    d.synchronize();
    let cold = t0.elapsed().as_secs_f64() * 1e3;
    for _ in 0..repeat {
        d.synchronize();
        let t0 = Instant::now();
        let _ = f();
        d.synchronize();
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(|x, y| x.total_cmp(y));
    (cold, samples[samples.len() / 2])
}

/// One bench cell: the closure and its display name.
type Cell<'a> = (&'a str, Box<dyn FnMut() + 'a>);

struct Row {
    family: &'static str,
    dtype: &'static str,
    shape: String,
    path: String,
    ms: f64,
    metric: f64,
}

#[cfg(cutensor_bindings)]
fn main() {
    if !is_available() {
        eprintln!("no CUDA device");
        return;
    }
    let dev = DeviceCuda::new(0);
    let Some(handle) = dev.ordinal_obj().cutensor().cloned() else {
        eprintln!("libcutensor is not loadable");
        return;
    };
    eprintln!("cuTENSOR runtime version: {:?}", handle.version());
    let mut rows: Vec<Row> = Vec::new();

    // ---- GEMM shapes: einsum / tensordot vs the cuBLAS-chain matmul --------
    for (dtype, (m, k, n)) in [
        ("f64", (1024usize, 1024, 1024)),
        ("f32", (1024, 1024, 1024)),
        ("f64", (2048, 2048, 2048)),
        ("c64", (1024, 1024, 1024)),
    ] {
        let flop_scale = if dtype == "c64" { 4.0 } else { 1.0 };
        macro_rules! gemm_cells {
            ($t:ty, $conv:expr, $seed_off:expr) => {{
                let conv = $conv;
                let av: Vec<$t> = data(m * k, 70 + $seed_off).into_iter().map(conv).collect();
                let bv: Vec<$t> = data(k * n, 71 + $seed_off).into_iter().map(conv).collect();
                let a = rt::asarray((av, &dev)).into_shape([m, k]).into_dim::<IxD>();
                let b = rt::asarray((bv, &dev)).into_shape([k, n]).into_dim::<IxD>();
                let cells: Vec<Cell<'_>> = vec![
                    (
                        "einsum (cached)",
                        Box::new(|| {
                            let _ = rt::cuda::einsum("ij,jk->ik", (&a, &b), true, None);
                        }),
                    ),
                    (
                        "tensordot",
                        Box::new(|| {
                            let _ = rt::cuda::tensordot(a.view(), b.view(), 1);
                        }),
                    ),
                    (
                        "cublas chain",
                        Box::new(|| {
                            let _ = rt::matmul(&a, &b);
                        }),
                    ),
                ];
                for (path, f) in cells {
                    let ms = bench_cell(&dev, f) * 1e3;
                    let tflops = 2.0 * flop_scale * m as f64 * k as f64 * n as f64 / (ms * 1e-3) / 1e12;
                    rows.push(Row {
                        family: "gemm",
                        dtype,
                        shape: format!("{m}x{k}x{n}"),
                        path: path.to_string(),
                        ms,
                        metric: tflops,
                    });
                }
            }};
        }
        match dtype {
            "f64" => gemm_cells!(f64, (|x: f64| x) as fn(f64) -> f64, 0),
            "f32" => gemm_cells!(f32, (|x: f64| x as f32) as fn(f64) -> f32, 10),
            "c64" => gemm_cells!(Complex<f64>, (|x: f64| Complex::new(x, 0.0)) as fn(f64) -> Complex<f64>, 20),
            _ => unreachable!(),
        }
    }

    // ---- GEMM through a strided operand: B as a transposed view -----------
    {
        let (m, k, n) = (1024usize, 1024, 1024);
        let av = data(m * k, 99);
        let bv = data(k * n, 100);
        let a = rt::asarray((av, &dev)).into_shape([m, k]).into_dim::<IxD>();
        let b = rt::asarray((bv, &dev)).into_shape([k, n]).into_dim::<IxD>();
        let cells: Vec<Cell<'_>> = vec![
            (
                "einsum (cached)",
                Box::new(|| {
                    let _ = rt::cuda::einsum("ij,kj->ik", (&a, b.view().transpose([1, 0])), true, None);
                }),
            ),
            (
                "cublas chain",
                Box::new(|| {
                    let _ = rt::matmul(&a, b.view().transpose([1, 0]));
                }),
            ),
        ];
        for (path, f) in cells {
            let ms = bench_cell(&dev, f) * 1e3;
            let tflops = 2.0 * m as f64 * k as f64 * n as f64 / (ms * 1e-3) / 1e12;
            rows.push(Row {
                family: "gemm-strided",
                dtype: "f64",
                shape: format!("{m}x{k}x{n}"),
                path: path.to_string(),
                ms,
                metric: tflops,
            });
        }
    }

    // ---- non-GEMM: batched, a permuted-K contraction, the 5-operand path ---
    {
        // batched: 64 x (256, 256) "pnk,pkm->pnm"
        let (p, n_, k_, m_) = (64usize, 256, 256, 256);
        let av = data(p * n_ * k_, 90);
        let bv = data(p * k_ * m_, 91);
        let a = rt::asarray((av, &dev)).into_shape([p, n_, k_]).into_dim::<IxD>();
        let b = rt::asarray((bv, &dev)).into_shape([p, k_, m_]).into_dim::<IxD>();
        let ms = bench_cell(&dev, || {
            let _ = rt::cuda::einsum("pnk,pkm->pnm", (&a, &b), true, None);
        }) * 1e3;
        let gbps = 2.0 * p as f64 * n_ as f64 * k_ as f64 * m_ as f64 / (ms * 1e-3) / 1e12;
        rows.push(Row {
            family: "non-gemm",
            dtype: "f64",
            shape: format!("{p}x({n_},{k_})x({k_},{m_})"),
            path: "pnk,pkm->pnm".to_string(),
            ms,
            metric: gbps,
        });

        // permuted K: "abc,cbd->ad" at 16^3-ish operands
        let (d1, d2, d3) = (16usize, 16, 16);
        let av = data(d1 * d2 * d3, 92);
        let bv = data(d2 * d3 * d3, 93);
        let a = rt::asarray((av, &dev)).into_shape([d1, d2, d3]).into_dim::<IxD>();
        let b = rt::asarray((bv, &dev)).into_shape([d2, d3, d3]).into_dim::<IxD>();
        let ms = bench_cell(&dev, || {
            let _ = rt::cuda::einsum("abc,cbd->ad", (&a, &b), true, None);
        }) * 1e3;
        let gbps = 2.0 * d1 as f64 * d2 as f64 * d3 as f64 * d3 as f64 / (ms * 1e-3) / 1e12;
        rows.push(Row {
            family: "non-gemm",
            dtype: "f64",
            shape: format!("({d1},{d2},{d3})x({d2},{d3},{d3})"),
            path: "abc,cbd->ad".to_string(),
            ms,
            metric: gbps,
        });

        // a five-operand path (the tblis docstring contraction) at nao = 32
        let nao = 32usize;
        let c = rt::asarray((data(nao * nao, 94), &dev)).into_shape([nao, nao]).into_dim::<IxD>();
        let e = rt::asarray((data(nao * nao * nao * nao, 95), &dev)).into_shape([nao; 4]).into_dim::<IxD>();
        let ms = bench_cell(&dev, || {
            let _ = rt::cuda::einsum("μi,νa,μνκλ,κj,λb->iajb", (&c, &c, &e, &c, &c), true, None);
        }) * 1e3;
        let tflops = 2.0 * (nao as f64).powi(6) / (ms * 1e-3) / 1e12;
        rows.push(Row {
            family: "non-gemm",
            dtype: "f64",
            shape: format!("nao={nao}"),
            path: "μi,νa,μνκλ,κj,λb->iajb".to_string(),
            ms,
            metric: tflops,
        });

        // reduction family: "ij->j" on (4096, 4096)
        let a = rt::asarray((data(4096 * 4096, 96), &dev)).into_shape([4096, 4096]).into_dim::<IxD>();
        let ms = bench_cell(&dev, || {
            let _ = rt::cuda::einsum("ij->j", (&a,), true, None);
        }) * 1e3;
        let gbps = (4096 * 4096 * 8) as f64 / (ms * 1e-3) / 1e9;
        rows.push(Row {
            family: "reduce",
            dtype: "f64",
            shape: "4096x4096".to_string(),
            path: "ij->j".to_string(),
            ms,
            metric: gbps,
        });
    }

    // ---- host cost: planning (cold) vs the plan-cache hit (warm) -----------
    {
        let (m, k, n) = (64usize, 64, 64);
        let av = data(m * k, 97);
        let bv = data(k * n, 98);
        let a = rt::asarray((av, &dev)).into_shape([m, k]).into_dim::<IxD>();
        let b = rt::asarray((bv, &dev)).into_shape([k, n]).into_dim::<IxD>();
        let (cold, warm) = cold_warm_ms(&dev, || {
            let _ = rt::cuda::einsum("ij,jk->ik", (&a, &b), true, None);
        });
        rows.push(Row {
            family: "host-cost",
            dtype: "f64",
            shape: "64x64x64".to_string(),
            path: "cold (plan)".to_string(),
            ms: cold,
            metric: cold * 1e3,
        });
        rows.push(Row {
            family: "host-cost",
            dtype: "f64",
            shape: "64x64x64".to_string(),
            path: "warm (cache hit)".to_string(),
            ms: warm,
            metric: warm * 1e3,
        });
    }

    println!("family,dtype,shape,path,median_ms,metric");
    for r in &rows {
        println!("{},{},{},{},{:.3},{:.1}", r.family, r.dtype, r.shape, r.path, r.ms, r.metric);
    }
    println!("\n| family | dtype | shape | path | median ms | TFLOP/s, GB/s or us |");
    println!("|---|---|---|---|---|---|");
    for r in &rows {
        println!("| {} | {} | {} | {} | {:.3} | {:.1} |", r.family, r.dtype, r.shape, r.path, r.ms, r.metric);
    }
}

#[cfg(not(cutensor_bindings))]
fn main() {
    eprintln!("compiled without the cutensor bindings");
}
