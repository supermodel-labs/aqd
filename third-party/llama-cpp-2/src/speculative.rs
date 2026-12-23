//! Experimental wrappers for llama.cpp speculative decoding helpers.

use std::ptr::NonNull;

use crate::context::LlamaContext;
use crate::llama_batch::LlamaBatch;
use crate::status_is_ok;
use crate::token::LlamaToken;

/// Parameters for same-model MTP speculative decoding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MtpSpeculativeParams {
    /// Maximum number of draft tokens to propose.
    pub n_max: i32,
    /// Minimum number of draft tokens required before returning a draft.
    pub n_min: i32,
    /// Minimum draft probability accepted by llama.cpp's MTP drafter.
    pub p_min: f32,
}

impl Default for MtpSpeculativeParams {
    fn default() -> Self {
        Self {
            n_max: 3,
            n_min: 0,
            p_min: 0.0,
        }
    }
}

/// Errors returned by the MTP speculative wrapper.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum MtpSpeculativeError {
    /// Invalid parameters were provided.
    #[error("invalid MTP speculative parameters")]
    InvalidParams,
    /// llama.cpp returned a null speculative handle.
    #[error("llama.cpp failed to initialize MTP speculative decoding")]
    InitFailed,
    /// llama.cpp rejected a wrapper call.
    #[error("llama.cpp MTP speculative call failed with status {0}")]
    Status(i32),
    /// The draft output exceeded the caller-provided bound.
    #[error("llama.cpp MTP draft exceeded configured maximum")]
    DraftOverflow,
}

/// RAII owner for a same-model MTP speculative context.
///
/// This wrapper currently binds llama.cpp's speculative state to sequence 0.
/// Batches passed to [`Self::process`] must therefore contain only sequence 0.
#[derive(Debug)]
pub struct MtpSpeculative<'model> {
    raw: NonNull<llama_cpp_sys_2::llama_rs_mtp_speculative>,
    target_context: LlamaContext<'model>,
    draft_context: LlamaContext<'model>,
    n_max: usize,
}

impl<'model> MtpSpeculative<'model> {
    /// Create a new MTP speculative helper from a target context and an MTP
    /// draft context.
    ///
    /// # Errors
    ///
    /// Returns an error if parameters are invalid or llama.cpp cannot
    /// initialize the speculative implementation for the loaded model.
    pub fn new(
        target_context: LlamaContext<'model>,
        draft_context: LlamaContext<'model>,
        params: MtpSpeculativeParams,
    ) -> Result<Self, MtpSpeculativeError> {
        if params.n_max <= 0 || params.n_min < 0 || params.n_min > params.n_max {
            return Err(MtpSpeculativeError::InvalidParams);
        }
        let n_max =
            usize::try_from(params.n_max).map_err(|_| MtpSpeculativeError::InvalidParams)?;

        let raw = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_init(
                target_context.context.as_ptr(),
                draft_context.context.as_ptr(),
                params.n_max,
                params.n_min,
                params.p_min,
            )
        };
        let raw = NonNull::new(raw).ok_or(MtpSpeculativeError::InitFailed)?;

        Ok(Self {
            raw,
            target_context,
            draft_context,
            n_max,
        })
    }

    /// Access the target context.
    #[must_use]
    pub fn target_context(&self) -> &LlamaContext<'model> {
        &self.target_context
    }

    /// Access the target context for decode and cache rollback operations.
    pub fn target_context_mut(&mut self) -> &mut LlamaContext<'model> {
        &mut self.target_context
    }

    /// Access the draft context for cache rollback operations.
    pub fn draft_context_mut(&mut self) -> &mut LlamaContext<'model> {
        &mut self.draft_context
    }

    /// Begin a new generation from the given prompt tokens.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp rejects the call.
    pub fn begin(&mut self, prompt_tokens: &[LlamaToken]) -> Result<(), MtpSpeculativeError> {
        let prompt = tokens_to_raw(prompt_tokens);
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_begin(
                self.raw.as_ptr(),
                prompt.as_ptr(),
                prompt.len(),
            )
        };
        status_to_result(status)
    }

    /// Process a batch that was just decoded by the target context.
    ///
    /// The batch must contain token input for sequence 0 only.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp cannot update the MTP draft context.
    pub fn process(&mut self, batch: &LlamaBatch<'_>) -> Result<(), MtpSpeculativeError> {
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_process(
                self.raw.as_ptr(),
                std::ptr::from_ref(&batch.llama_batch),
            )
        };
        status_to_result(status)
    }

    /// Generate draft tokens after `id_last`.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp rejects the draft operation or emits more
    /// draft tokens than requested.
    pub fn draft(
        &mut self,
        n_past: i32,
        id_last: LlamaToken,
        prompt_tokens: &[LlamaToken],
    ) -> Result<Vec<LlamaToken>, MtpSpeculativeError> {
        if n_past < 0 {
            return Err(MtpSpeculativeError::InvalidParams);
        }

        let prompt = tokens_to_raw(prompt_tokens);
        let mut raw_out = vec![0; self.n_max];
        let mut out_len = 0_usize;
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_draft(
                self.raw.as_ptr(),
                n_past,
                id_last.0,
                prompt.as_ptr(),
                prompt.len(),
                raw_out.as_mut_ptr(),
                raw_out.len(),
                &raw mut out_len,
            )
        };
        if status == llama_cpp_sys_2::LLAMA_RS_STATUS_ALLOCATION_FAILED {
            return Err(MtpSpeculativeError::DraftOverflow);
        }
        status_to_result(status)?;
        raw_out.truncate(out_len);
        Ok(raw_out.into_iter().map(LlamaToken).collect())
    }

    /// Notify llama.cpp how many draft tokens the target context accepted.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp rejects the call.
    pub fn accept(&mut self, n_accepted: u16) -> Result<(), MtpSpeculativeError> {
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_accept(self.raw.as_ptr(), n_accepted)
        };
        status_to_result(status)
    }
}

impl Drop for MtpSpeculative<'_> {
    fn drop(&mut self) {
        unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_free(self.raw.as_ptr());
        }
    }
}

/// One llama.cpp MTP speculative state shared by `n_seq` sequences of the same target and draft contexts
/// (the contexts must be created with `n_seq_max >= n_seq`). Drafts for all sequences run as one batched
/// draft pass; the target verifies all sequences in one decode.
#[derive(Debug)]
pub struct MtpMulti<'model> {
    raw: NonNull<llama_cpp_sys_2::llama_rs_mtp_multi>,
    target_context: LlamaContext<'model>,
    draft_context: LlamaContext<'model>,
    n_max: usize,
}

/// One sequence's draft request for [`MtpMulti::draft`].
#[derive(Clone, Copy, Debug)]
pub struct MtpDraftRequest {
    /// Sequence id.
    pub seq_id: i32,
    /// Position `id_last` will take (it is not decoded yet).
    pub pos0: i32,
    /// Last sampled, not yet decoded token.
    pub id_last: LlamaToken,
    /// Draft at most this many tokens (0 skips the sequence).
    pub n_max: i32,
}

impl<'model> MtpMulti<'model> {
    /// # Errors
    /// Fails if llama.cpp cannot initialise MTP for these contexts.
    pub fn new(
        target_context: LlamaContext<'model>,
        draft_context: LlamaContext<'model>,
        n_max: i32,
        n_seq: u32,
    ) -> Result<Self, MtpSpeculativeError> {
        if n_max <= 0 || n_seq == 0 {
            return Err(MtpSpeculativeError::InvalidParams);
        }
        let raw = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_multi_init(
                target_context.context.as_ptr(),
                draft_context.context.as_ptr(),
                n_max,
                n_seq,
            )
        };
        let raw = NonNull::new(raw).ok_or(MtpSpeculativeError::InitFailed)?;
        Ok(Self { raw, target_context, draft_context, n_max: n_max as usize })
    }

    /// Target context.
    #[must_use]
    pub fn target_context(&self) -> &LlamaContext<'model> {
        &self.target_context
    }

    /// Target context (decode, rollback).
    pub fn target_context_mut(&mut self) -> &mut LlamaContext<'model> {
        &mut self.target_context
    }

    /// Draft context (rollback).
    pub fn draft_context_mut(&mut self) -> &mut LlamaContext<'model> {
        &mut self.draft_context
    }

    /// Zero a sequence's carried hidden row; call before its prefill.
    /// # Errors
    /// llama.cpp rejected the call.
    pub fn reset(&mut self, seq_id: i32) -> Result<(), MtpSpeculativeError> {
        status_to_result(unsafe { llama_cpp_sys_2::llama_rs_mtp_multi_reset(self.raw.as_ptr(), seq_id) })
    }

    /// Start drafting for a sequence; call after its prefill.
    /// # Errors
    /// llama.cpp rejected the call.
    pub fn begin(&mut self, seq_id: i32, prompt_tokens: &[LlamaToken]) -> Result<(), MtpSpeculativeError> {
        let prompt = tokens_to_raw(prompt_tokens);
        status_to_result(unsafe {
            llama_cpp_sys_2::llama_rs_mtp_multi_begin(self.raw.as_ptr(), seq_id, prompt.as_ptr(), prompt.len())
        })
    }

    /// Observe a decoded target batch (rows of one sequence contiguous).
    /// # Errors
    /// llama.cpp rejected the batch or the catch-up decode failed.
    pub fn process(&mut self, batch: &LlamaBatch<'_>) -> Result<(), MtpSpeculativeError> {
        status_to_result(unsafe {
            llama_cpp_sys_2::llama_rs_mtp_multi_process(self.raw.as_ptr(), std::ptr::from_ref(&batch.llama_batch))
        })
    }

    /// Draft for several sequences at once. Returns one draft per request, in order.
    /// # Errors
    /// llama.cpp rejected the call.
    pub fn draft(&mut self, reqs: &[MtpDraftRequest]) -> Result<Vec<Vec<LlamaToken>>, MtpSpeculativeError> {
        let seq: Vec<i32> = reqs.iter().map(|r| r.seq_id).collect();
        let pos: Vec<i32> = reqs.iter().map(|r| r.pos0).collect();
        let last: Vec<llama_cpp_sys_2::llama_token> = reqs.iter().map(|r| r.id_last.0).collect();
        let nmax: Vec<i32> = reqs.iter().map(|r| r.n_max).collect();
        let mut out = vec![0; reqs.len() * self.n_max];
        let mut counts = vec![0_i32; reqs.len()];
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_multi_draft(
                self.raw.as_ptr(),
                reqs.len(),
                seq.as_ptr(),
                pos.as_ptr(),
                last.as_ptr(),
                nmax.as_ptr(),
                out.as_mut_ptr(),
                counts.as_mut_ptr(),
            )
        };
        status_to_result(status)?;
        Ok((0..reqs.len())
            .map(|r| {
                let n = (counts[r].max(0) as usize).min(self.n_max);
                out[r * self.n_max..r * self.n_max + n].iter().map(|&t| LlamaToken(t)).collect()
            })
            .collect())
    }

    /// Tell llama.cpp how many of a sequence's drafts the target accepted.
    /// # Errors
    /// llama.cpp rejected the call.
    pub fn accept(&mut self, seq_id: i32, n_accepted: u16) -> Result<(), MtpSpeculativeError> {
        status_to_result(unsafe { llama_cpp_sys_2::llama_rs_mtp_multi_accept(self.raw.as_ptr(), seq_id, n_accepted) })
    }
}

impl Drop for MtpMulti<'_> {
    fn drop(&mut self) {
        unsafe {
            llama_cpp_sys_2::llama_rs_mtp_multi_free(self.raw.as_ptr());
        }
    }
}

fn tokens_to_raw(tokens: &[LlamaToken]) -> Vec<llama_cpp_sys_2::llama_token> {
    tokens.iter().map(|token| token.0).collect()
}

fn status_to_result(status: llama_cpp_sys_2::llama_rs_status) -> Result<(), MtpSpeculativeError> {
    if status_is_ok(status) {
        Ok(())
    } else {
        Err(MtpSpeculativeError::Status(status as i32))
    }
}
