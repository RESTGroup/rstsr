//! Gauss-Legendre quadrature nodes by Newton's iteration on `P_m`.

/// The `m` Gauss-Legendre nodes on `[-1, 1]` and their weights (`m <= 16`),
/// by Newton's iteration on the Legendre polynomial `P_m` started from the
/// Chebyshev nodes; the pair is symmetric, so only half is iterated.
/// The values agree with `scipy.special.p_roots(m)` to `5e-15`.
pub fn gauss_legendre_nodes(m: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(m >= 1, "gauss_legendre: the degree must be positive");
    assert!(m <= 32, "gauss_legendre: the degree is bounded at 32");
    let mut nodes = Vec::with_capacity(m);
    let mut weights = Vec::with_capacity(m);
    // iterate only the positive half (x > 0) and mirror it
    let half = m.div_ceil(2);
    for i in 0..half {
        // Chebyshev start: x = cos(pi (i + 0.75) / (m + 0.5)) is descending;
        // the positive half comes first for i < half
        let k = i; // indices 0..half cover the largest nodes
        let mut x = (std::f64::consts::PI * (k as f64 + 0.75) / (m as f64 + 0.5)).cos();
        let (mut p, mut dp) = legendre_with_derivative(m, x);
        let mut dx;
        let mut it = 0;
        loop {
            dx = -p / dp;
            x += dx;
            let (p_new, dp_new) = legendre_with_derivative(m, x);
            p = p_new;
            dp = dp_new;
            it += 1;
            if dx.abs() <= 1e-16 || it > 100 {
                break;
            }
        }
        // weight = 2 / ((1 - x^2) P_m'(x)^2)
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        nodes.push(x);
        weights.push(w);
    }
    // mirror to the negative half (the pair is symmetric)
    let taken = nodes.len();
    for i in 0..(m - taken) {
        nodes.push(-nodes[m - taken - 1 - i]);
        weights.push(weights[m - taken - 1 - i]);
    }
    // sort ascending so the pair matches scipy.special.p_roots
    let mut paired: Vec<(f64, f64)> = nodes.into_iter().zip(weights).collect();
    paired.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let (sorted_nodes, sorted_weights): (Vec<f64>, Vec<f64>) = paired.into_iter().unzip();
    nodes = sorted_nodes;
    weights = sorted_weights;
    // the reference pair keeps the odd symmetry exactly
    if m % 2 == 1 {
        let mid = m / 2;
        nodes[mid] = 0.0;
    }
    (nodes, weights)
}

/// `P_m(x)` and its derivative `P_m'(x)` by the three-term recurrence.
fn legendre_with_derivative(m: usize, x: f64) -> (f64, f64) {
    let mut p0 = 1.0f64;
    let mut p1 = x;
    for k in 1..m {
        let kf = k as f64;
        let p2 = ((2.0 * kf + 1.0) * x * p1 - kf * p0) / (kf + 1.0);
        p0 = p1;
        p1 = p2;
    }
    let derivative = if m == 0 {
        0.0
    } else {
        let mf = m as f64;
        mf * (x * p1 - p0) / (x * x - 1.0)
    };
    (if m == 0 { 1.0 } else { p1 }, derivative)
}

#[cfg(test)]
mod test {
    use super::*;

    fn fingerprint(v: &[f64]) -> f64 {
        let cos: Vec<f64> = (0..v.len()).map(|i| (i as f64).cos()).collect();
        v.iter().zip(cos).map(|(x, c)| x * c).sum()
    }

    #[test]
    fn test_gauss_legendre_nodes_16() {
        // scipy.special.p_roots(16) (the reference pair, full precision)
        let (nodes, weights) = gauss_legendre_nodes(16);
        assert_eq!(nodes.len(), 16);
        // fp(nodes) = -0.31123956324530655_f64, fp(weights) = 0.010356975866652874_f64
        assert!((fingerprint(&nodes) - -0.31123956324530655_f64).abs() < 1e-14, "{}", fingerprint(&nodes));
        assert!((fingerprint(&weights) - 0.010356975866652874_f64).abs() < 1e-14, "{}", fingerprint(&weights));
        // symmetry and the unit sum of the weights
        for i in 0..8 {
            assert!((nodes[i] + nodes[15 - i]).abs() < 1e-15);
            assert!((weights[i] - weights[15 - i]).abs() < 1e-15);
        }
        let total: f64 = weights.iter().sum();
        assert!((total - 2.0_f64).abs() < 1e-14);
    }

    #[test]
    fn test_gauss_legendre_small_degrees() {
        // m = 1: the midpoint rule on [-1, 1]
        let (nodes, weights) = gauss_legendre_nodes(1);
        assert!(nodes[0].abs() < 1e-15 && (weights[0] - 2.0_f64).abs() < 1e-15);
        // m = 2: +- 1/sqrt(3), weights 1
        let (nodes, weights) = gauss_legendre_nodes(2);
        assert!((nodes[0] + 1.0_f64 / 3.0f64.sqrt()).abs() < 1e-15);
        assert!((nodes[1] - 1.0_f64 / 3.0f64.sqrt()).abs() < 1e-15);
        assert!(weights.iter().all(|&w| (w - 1.0_f64).abs() < 1e-14));
        // m = 3: node 0 with weight 8/9, +- 0.6_f64 with weights 5/9
        let (nodes, weights) = gauss_legendre_nodes(3);
        assert!(nodes[1].abs() < 1e-15);
        assert!((nodes[2] - 3.0f64.sqrt() / 5.0f64.sqrt()).abs() < 1e-15);
        assert!((weights[1] - 8.0_f64 / 9.0_f64).abs() < 1e-14);
        assert!((weights[2] - 5.0_f64 / 9.0_f64).abs() < 1e-14);
    }
}
