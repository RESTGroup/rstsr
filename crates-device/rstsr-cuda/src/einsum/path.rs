//! The `opt-einsum-path` contraction path: subscripts and shapes -> the
//! ordered steps.
//!
//! One or two operands give a single step (the engine classifies it:
//! contract / reduce / permute); three or more give the optimizer's pairwise
//! steps. Each step's subscript terms are the operands to contract (with the
//! labels that later steps or the output still need kept, the rest summed)
//! and the output is the step's result subscript — the last step carries the
//! user's output subscript, so the final step writes the output layout
//! directly.

use crate::backend::BACKEND_LOWER as backend;
use opt_einsum_path::paths::PathOptimizer;
use opt_einsum_path::typing::SizeLimitType;
use rstsr_core::prelude_dev::*;

/// One step of the contraction path.
#[derive(Debug)]
pub(crate) struct Step {
    /// The step's input subscript terms (one or two).
    pub(crate) inputs: Vec<String>,
    /// The step's output subscript.
    pub(crate) output: String,
    /// The operand indices this step contracts, ascending, into the operand
    /// list as it stood before the step.
    pub(crate) operand_indices: Vec<usize>,
}

/// Plan the contraction path.
///
/// The opt-einsum-path rules apply as-is: the extent check (one extent per
/// label, extent 1 broadcasts) is its parse, `optimize` and `memory_limit`
/// go to the path search only.
pub(crate) fn plan(
    subscripts: &str,
    shapes: &[Vec<usize>],
    optimize: impl PathOptimizer,
    memory_limit: impl Into<SizeLimitType>,
) -> Result<Vec<Step>> {
    let (_, info) = opt_einsum_path::contract_path(subscripts, shapes, optimize, memory_limit)
        .map_err(|e| rstsr_error!(InvalidValue, "{backend} einsum: {e}"))?;
    info.contraction_list
        .iter()
        .map(|ct| {
            let (inputs, output) = ct.einsum_str.split_once("->").ok_or_else(|| {
                rstsr_error!(RuntimeError, "{backend} einsum: malformed path step '{}'", ct.einsum_str)
            })?;
            Ok(Step {
                inputs: inputs.split(',').map(str::to_string).collect(),
                output: output.to_string(),
                operand_indices: ct.indices.clone(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_operands_one_step() {
        let steps = plan("ij,jk->ik", &[vec![3, 4], vec![4, 5]], true, None).unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].operand_indices, vec![0, 1]);
        assert_eq!(steps[0].output, "ik");
        // the terms are the two inputs (in the path's own order)
        assert_eq!(steps[0].inputs.len(), 2);
    }

    #[test]
    fn three_operands_pairwise() {
        let steps = plan("ij,jk,kl->il", &[vec![2, 3], vec![3, 4], vec![4, 5]], true, None).unwrap();
        assert_eq!(steps.len(), 2);
        // first step contracts two operands, keeps what the output needs
        assert_eq!(steps[0].operand_indices.len(), 2);
        assert_eq!(steps[1].operand_indices.len(), 2);
        assert_eq!(steps[1].output, "il", "the last step carries the user's output");
    }

    #[test]
    fn single_operand_one_step() {
        let steps = plan("ij->j", &[vec![3, 4]], true, None).unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].inputs, vec!["ij"]);
        assert_eq!(steps[0].output, "j");
        assert_eq!(steps[0].operand_indices, vec![0]);
    }

    #[test]
    fn extent_mismatch_is_invalid_value() {
        let err = plan("ij,jk->ik", &[vec![3, 4], vec![5, 6]], true, None).expect_err("mismatch");
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");
    }
}
