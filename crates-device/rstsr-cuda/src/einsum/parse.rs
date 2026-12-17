//! Subscript parsing: the label table, the global extents, and the
//! per-operand prepared layouts (diagonal and broadcast resolved into the
//! layout, so the executor hands cuTENSOR one mode per axis).
//!
//! Parsing itself is [`opt_einsum_path::parser::parse_einsum_input`] (the
//! NumPy rules: whitespace, `...`, implicit output, operand and label
//! counts); this module maps its output onto the operands' layouts and adds
//! the checks the executor relies on: one extent per label (extent 1
//! broadcasts), equal extents for a repeated label (the diagonal), at most
//! 64 modes per operand (cuTENSOR's limit), and the zero-extent
//! classification that lets a call finish without running a step.

use crate::backend::BACKEND_LOWER as backend;
// The executor (`engine.rs`) consumes these next batch; the units test them now.

use crate::prelude_dev::*;
use std::collections::{BTreeMap, HashMap};

/// The parsed problem: labels, extents, and cuTENSOR mode ids.
pub(crate) struct Problem {
    /// The expanded input subscripts (ellipsis resolved), comma separated.
    pub(crate) input_subscripts: String,
    /// The expanded output subscript (empty for a scalar output).
    pub(crate) output_subscript: String,
    /// Global extent of every label (NumPy broadcasting: any extent yields to
    /// a larger one; `0` stays).
    pub(crate) sizes: BTreeMap<char, usize>,
    /// cuTENSOR mode label of every problem label, first appearance first.
    pub(crate) mode_of: HashMap<char, i32>,
}

impl Problem {
    /// The cuTENSOR mode label of one problem label.
    pub(crate) fn mode(&self, c: char) -> i32 {
        self.mode_of[&c]
    }

    /// The output's shape, in the output subscript's order.
    pub(crate) fn output_shape(&self) -> Vec<usize> {
        self.output_subscript.chars().map(|c| self.sizes[&c]).collect()
    }
}

/// The zero-extent classification of one problem (decides whether a step
/// runs at all).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ZeroCase {
    /// Every extent is positive: run the path.
    None,
    /// A label of the output has extent 0: the output is empty, nothing to
    /// write.
    OutputEmpty,
    /// Some summed label has extent 0 and the output is not empty: the
    /// result is all zeros (a sum over an empty set).
    Zerofill,
}

impl Problem {
    pub(crate) fn zero_case(&self) -> ZeroCase {
        if !self.sizes.values().any(|&s| s == 0) {
            return ZeroCase::None;
        }
        if self.output_shape().contains(&0) {
            ZeroCase::OutputEmpty
        } else {
            ZeroCase::Zerofill
        }
    }
}

/// Parse `subscripts` against the operand `shapes`: the opt-einsum-path
/// rules, plus the label table, the global extents (broadcasting) and the
/// mode ids.
pub(crate) fn parse(subscripts: &str, shapes: &[Vec<usize>]) -> Result<Problem> {
    let (input_subscripts, output_subscript, _) = opt_einsum_path::parser::parse_einsum_input(subscripts, shapes)
        .map_err(|e| rstsr_error!(InvalidValue, "{backend} einsum: {e}"))?;
    let terms: Vec<&str> = input_subscripts.split(',').collect();

    // Global extents with the broadcasting rule, and the per-term checks
    // (lengths, diagonal, mode limit) this module is the authority for.
    let mut sizes: BTreeMap<char, usize> = BTreeMap::new();
    for (t, (&term, shape)) in terms.iter().zip(shapes.iter()).enumerate() {
        let labels: Vec<char> = term.chars().collect();
        if labels.len() != shape.len() {
            return Err(rstsr_error!(
                InvalidValue,
                "{backend} einsum: term {t} ('{term}') has {} labels but the operand has {} dimensions",
                labels.len(),
                shape.len()
            ));
        }
        for (&c, &e) in labels.iter().zip(shape.iter()) {
            match sizes.get(&c) {
                None => {
                    sizes.insert(c, e);
                },
                Some(&1) => {
                    sizes.insert(c, e);
                },
                Some(&existing) if e == 1 || e == existing => {},
                Some(&existing) => {
                    return Err(rstsr_error!(
                        InvalidValue,
                        "{backend} einsum: label '{c}' has extent {e} in operand {t} but {existing} elsewhere"
                    ));
                },
            }
        }
    }

    // Diagonal labels: every occurrence in one term must carry the same
    // extent (opt-einsum-path's map lets (1, n) slip as a broadcast; NumPy
    // requires equal dims).
    for (t, &term) in terms.iter().enumerate() {
        let labels: Vec<char> = term.chars().collect();
        let shape = &shapes[t];
        for (p, &c) in labels.iter().enumerate() {
            if let Some(q) = labels[..p].iter().position(|&x| x == c) {
                if shape[p] != shape[q] {
                    return Err(rstsr_error!(
                        InvalidValue,
                        "{backend} einsum: diagonal label '{c}' in operand {t} has extents {} and {} \
                         (a diagonal requires equal extents)",
                        shape[q],
                        shape[p]
                    ));
                }
            }
        }
        if labels.iter().collect::<std::collections::BTreeSet<_>>().len() > MAX_MODES {
            return Err(rstsr_error!(
                InvalidValue,
                "{backend} einsum: operand {t} has more than {MAX_MODES} distinct labels ({}'s limit)",
                crate::backend::TENSOR
            ));
        }
    }

    let output_labels: Vec<char> = output_subscript.chars().collect();
    if output_labels.iter().collect::<std::collections::BTreeSet<_>>().len() > MAX_MODES {
        return Err(rstsr_error!(
            InvalidValue,
            "{backend} einsum: the output has more than {MAX_MODES} distinct labels ({}'s limit)",
            crate::backend::TENSOR
        ));
    }

    // Mode ids: inputs in order, then any output-only labels (none for a
    // valid einsum, but keep the map total).
    let mut mode_of: HashMap<char, i32> = HashMap::new();
    for c in input_subscripts.chars().filter(|&c| c != ',').chain(output_subscript.chars()) {
        let next = mode_of.len() as i32;
        mode_of.entry(c).or_insert(next);
    }

    Ok(Problem { input_subscripts, output_subscript, sizes, mode_of })
}

/// The cuTENSOR per-operand mode limit.
pub(crate) const MAX_MODES: usize = 64;

/// One operand prepared for a step: the layout whose axes are the term's
/// labels (diagonal and broadcast resolved), and the matching mode labels.
#[derive(Clone, Debug)]
pub(crate) struct OperandPlan {
    /// The layout over the operand's own storage: axis `i` is the term's
    /// `i`-th distinct label.
    pub(crate) layout: Layout<IxD>,
    /// The cuTENSOR mode label of each layout axis.
    pub(crate) modes: Vec<i32>,
    /// Whether any axis is a stride-0 broadcast (an old cuTENSOR declines
    /// those; on any decline the executor materializes all operands and
    /// retries).
    pub(crate) has_stride0: bool,
}

/// Prepare one operand of a step: map the term's labels onto the operand's
/// layout.
///
/// - a repeated label becomes one axis with the summed stride (the diagonal view; extents checked
///   equal by [`parse`]);
/// - a label of extent 1 against a larger global extent becomes that extent at stride 0 (the
///   broadcast view; the *output* never gets one — the output's plan comes from the step, whose
///   labels are all present).
///
/// Rust layouts may carry negative strides (flipped or stepped views), and a
/// repeated label's summed diagonal stride may be negative as well. The
/// prepared layout preserves the stride without checking or normalizing it, so
/// the tensor descriptor raises `InvalidValue` (`tensor descriptor: negative
/// stride ...`) when the step reaches it; the step engine's stride-0 retry is
/// its only operand copy and is not specific to negative strides.
pub(crate) fn plan_operand(term: &str, lay: &Layout<IxD>, problem: &Problem) -> Result<OperandPlan> {
    let shape: &[usize] = lay.shape().as_ref();
    let strides: &[isize] = lay.stride().as_ref();
    let labels: Vec<char> = term.chars().collect();
    if labels.len() != shape.len() {
        return Err(rstsr_error!(
            InvalidValue,
            "{backend} einsum: operand term '{term}' has {} labels but the operand has {} dimensions",
            labels.len(),
            shape.len()
        ));
    }
    // Distinct labels in first-appearance order, with their positions.
    let mut order: Vec<char> = Vec::new();
    let mut positions: HashMap<char, Vec<usize>> = HashMap::new();
    for (p, &c) in labels.iter().enumerate() {
        let slot = positions.entry(c).or_default();
        if slot.is_empty() {
            order.push(c);
        }
        slot.push(p);
    }

    let mut out_shape: Vec<usize> = Vec::with_capacity(order.len());
    let mut out_strides: Vec<isize> = Vec::with_capacity(order.len());
    let mut modes: Vec<i32> = Vec::with_capacity(order.len());
    let mut has_stride0 = false;
    for &c in &order {
        let ps = &positions[&c];
        let global = problem.sizes[&c];
        let (mut extent, mut stride) = if ps.len() > 1 {
            // Diagonal: the summed stride (extents checked equal in `parse`).
            (shape[ps[0]], ps.iter().map(|&p| strides[p]).sum::<isize>())
        } else {
            (shape[ps[0]], strides[ps[0]])
        };
        if extent == 1 && global > 1 {
            // Broadcast: one element fanned out over the global extent.
            extent = global;
            stride = 0;
            has_stride0 = true;
        } else if extent != global {
            return Err(rstsr_error!(
                InvalidValue,
                "{backend} einsum: label '{c}' has extent {extent} in an operand but {global} in the problem"
            ));
        }
        if stride == 0 && extent > 1 {
            // The operand arrived as a stride-0 broadcast view (extent > 1):
            // an old cuTENSOR declines it at the descriptor like our own.
            has_stride0 = true;
        }
        out_shape.push(extent);
        out_strides.push(stride);
        modes.push(problem.mode(c));
    }

    let layout = Layout::<IxD>::new(out_shape, out_strides, lay.offset())?;
    Ok(OperandPlan { layout, modes, has_stride0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(shape: &[usize], strides: &[isize]) -> Layout<IxD> {
        Layout::<IxD>::new(shape.to_vec(), strides.to_vec(), 0).unwrap()
    }

    fn problem(subscripts: &str, shapes: &[Vec<usize>]) -> Problem {
        parse(subscripts, shapes).unwrap()
    }

    #[test]
    fn parse_counts_and_sizes() {
        let p = problem("ij,jk->ik", &[vec![3, 4], vec![4, 5]]);
        assert_eq!(p.input_subscripts, "ij,jk");
        assert_eq!(p.output_subscript, "ik");
        assert_eq!(p.sizes[&'i'], 3);
        assert_eq!(p.sizes[&'j'], 4);
        assert_eq!(p.sizes[&'k'], 5);
        assert_eq!(p.output_shape(), vec![3, 5]);
        assert_eq!(p.mode('i'), 0);
        assert_eq!(p.mode('j'), 1);
        assert_eq!(p.mode('k'), 2);
    }

    #[test]
    fn parse_ellipsis_and_implicit_output() {
        // same ellipsis rank: both operands share one generated label
        let p = problem("...a, ...a", &[vec![1, 4], vec![3, 4]]);
        assert_eq!(p.input_subscripts, "ca,ca");
        assert_eq!(p.output_subscript, "c", "implicit output: the broadcast ellipsis dim");
        assert_eq!(p.sizes[&'c'], 3, "extent 1 yields to 3");
        assert_eq!(p.sizes[&'a'], 4);
        // different ellipsis ranks: one generated label per missing dim
        let p = problem("...a, ...a -> ...a", &[vec![2, 4], vec![3, 2, 4]]);
        assert_eq!(p.input_subscripts, "da,cda");
        assert_eq!(p.output_subscript, "cda");
        assert_eq!(p.sizes[&'d'], 2);
        assert_eq!(p.sizes[&'c'], 3);
        // two non-broadcastable ellipsis extents are rejected, as NumPy does
        assert!(parse("...a, ...a", &[vec![2, 4], vec![3, 4]]).is_err());
    }

    #[test]
    fn parse_rejects() {
        // operand count mismatch
        assert!(parse("ij,jk->ik", &[vec![2, 3]]).is_err());
        // a label with conflicting extents
        assert!(parse("ij,jk->ik", &[vec![2, 3], vec![4, 5]]).is_err());
        // output label in no input
        assert!(parse("ij->ix", &[vec![2, 3]]).is_err());
        // output label twice
        assert!(parse("ij->ii", &[vec![2, 3]]).is_err());
        // wrong term length
        assert!(parse("ijk->ik", &[vec![2, 3]]).is_err());
    }

    #[test]
    fn parse_diagonal_requires_equal_extents() {
        assert!(parse("ii->i", &[vec![3, 3]]).is_ok());
        assert!(parse("ii->i", &[vec![3, 4]]).is_err());
        // the (1, n) case opt-einsum-path lets through as a broadcast
        assert!(parse("ii->i", &[vec![1, 4]]).is_err());
    }

    #[test]
    fn zero_cases() {
        let p = problem("ij,jk->ik", &[vec![0, 3], vec![3, 4]]);
        // 'i' has extent 0 and is in the output -> output empty
        assert_eq!(p.zero_case(), ZeroCase::OutputEmpty);
        let p = problem("ij,jk->k", &[vec![0, 3], vec![3, 4]]);
        // 'i' is summed away -> zeros
        assert_eq!(p.zero_case(), ZeroCase::Zerofill);
        let p = problem("ij,jk->ik", &[vec![2, 3], vec![3, 4]]);
        assert_eq!(p.zero_case(), ZeroCase::None);
    }

    #[test]
    fn plan_row_major() {
        let p = problem("ij,jk->ik", &[vec![3, 4], vec![4, 5]]);
        let plan = plan_operand("ij", &layout(&[3, 4], &[4, 1]), &p).unwrap();
        assert_eq!(plan.modes, vec![0, 1]);
        assert_eq!(plan.layout.shape().as_slice(), &[3, 4]);
        assert_eq!(plan.layout.stride().as_slice(), &[4, 1]);
        assert!(!plan.has_stride0);
    }

    #[test]
    fn plan_diagonal() {
        let p = problem("ii->i", &[vec![3, 3]]);
        let plan = plan_operand("ii", &layout(&[3, 3], &[3, 1]), &p).unwrap();
        assert_eq!(plan.modes, vec![0]);
        assert_eq!(plan.layout.shape().as_slice(), &[3]);
        assert_eq!(plan.layout.stride().as_slice(), &[4], "summed strides");
        assert!(!plan.has_stride0);
    }

    #[test]
    fn plan_broadcast() {
        // extent 1 against global 3 -> stride 0, extent 3
        let p = problem("ij,i->ij", &[vec![3, 5], vec![1]]);
        let plan = plan_operand("i", &layout(&[1], &[1]), &p).unwrap();
        assert_eq!(plan.layout.shape().as_slice(), &[3]);
        assert_eq!(plan.layout.stride().as_slice(), &[0]);
        assert!(plan.has_stride0);
    }

    #[test]
    fn plan_ellipsis_broadcast() {
        // "...a, ...a": term 'ca' on a (1, 4) operand against global c = 3
        let p = problem("...a, ...a", &[vec![1, 4], vec![3, 4]]);
        let plan = plan_operand("ca", &layout(&[1, 4], &[4, 1]), &p).unwrap();
        assert_eq!(plan.modes, vec![p.mode('c'), p.mode('a')]);
        assert_eq!(plan.layout.shape().as_slice(), &[3, 4]);
        assert_eq!(plan.layout.stride().as_slice(), &[0, 1]);
        assert!(plan.has_stride0);
    }

    #[test]
    fn plan_offset_kept() {
        let p = problem("ij,jk->ik", &[vec![3, 4], vec![4, 5]]);
        let lay = Layout::<IxD>::new(vec![3, 4], vec![4, 1], 2).unwrap();
        let plan = plan_operand("ij", &lay, &p).unwrap();
        assert_eq!(plan.layout.offset(), 2);
    }
}
