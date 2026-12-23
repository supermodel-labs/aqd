//! Native MTP speculative decode (llama.cpp `draft-mtp`) for single-node workers.
//!
//! Layer-split pipelines stay target-only: MTP needs nextn embeddings from the
//! full trunk, which split handoff does not yet provide.

use anyhow::{Context, Result};
use encoding_rs::UTF_8;
use llama_cpp_2::context::params::{LlamaContextParams, LlamaContextType};
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::speculative::{MtpSpeculative, MtpSpeculativeParams};
use llama_cpp_2::token::LlamaToken;
use tracing::info;

use crate::backend::shared_backend;
use crate::engine::{emit_prompt_kv, prefill_last_sample_idx, trim_ctx_before, OnPromptKv};
use crate::speculative::{push_piece, token_to_piece};

const PREFILL_BATCH_SIZE: usize = 512;

/// Run native MTP decode. Prefills the target context itself so `process()` can
/// observe every ubatch (required for nextn hidden-state catch-up).
pub fn sample_with_mtp<'model>(
    target_model: &'model LlamaModel,
    ctx_params: LlamaContextParams,
    prompt_tokens: &[LlamaToken],
    max_tokens: u32,
    n_ctx: u32,
    n_max: i32,
    sampler: &mut LlamaSampler,
    mut on_piece: Option<&mut dyn FnMut(&str) -> Result<()>>,
    on_prefill_progress: &mut Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
    on_prompt_kv: &mut Option<&mut OnPromptKv<'_>>,
) -> Result<MtpSpeculative<'model>> {
    anyhow::ensure!(
        !prompt_tokens.is_empty(),
        "MTP decode requires a non-empty prompt"
    );
    anyhow::ensure!(n_max > 0, "MTP n_max must be positive");

    let backend = shared_backend().context("init llama backend for MTP")?;
    // Hybrid Qwen (Gated DeltaNet) can only seq_rm a short suffix when the
    // target context has recurrent snapshots. llama.cpp sets n_rs_seq = n_max
    // on the *target* for MTP; without it, batched-verify reject cannot unwind.
    let target_params = ctx_params.clone().with_n_rs_seq(n_max as u32);
    let target_ctx = target_model
        .new_context(backend, target_params.clone())
        .context("create MTP target context")?;
    let draft_params = target_params.with_context_type(LlamaContextType::Mtp);
    let draft_ctx = target_model
        .new_context(backend, draft_params)
        .context("create MTP draft context (model has no nextn layers?)")?;

    let mut spec = MtpSpeculative::new(
        target_ctx,
        draft_ctx,
        MtpSpeculativeParams {
            n_max,
            n_min: 0,
            p_min: 0.0,
        },
    )
    .context("init llama.cpp MTP speculative")?;

    let prompt_total = prompt_tokens.len() as u32;
    prefill_with_mtp_process(&mut spec, prompt_tokens, prompt_total, on_prefill_progress)?;
    emit_prompt_kv(spec.target_context(), prompt_tokens, on_prompt_kv)?;
    spec.begin(prompt_tokens).context("MTP speculative begin")?;

    info!(
        n_max,
        n_rs_seq = n_max,
        prompt_tokens = prompt_tokens.len(),
        "native MTP decode enabled"
    );

    if aqd_profile::dev_var("AQD_MTP_LOOP").map(|v| v != "legacy").unwrap_or(true) {
        run_verify_loop(
            target_model,
            &mut spec,
            sampler,
            prompt_tokens,
            max_tokens,
            n_ctx,
            n_max,
            &mut on_piece,
        )?;
        return Ok(spec);
    }

    let mut decoder = UTF_8.new_decoder();
    let mut pieces = Vec::new();
    let limit = max_tokens.max(1) as usize;
    let mut batch = LlamaBatch::new(PREFILL_BATCH_SIZE.max(n_max as usize + 1), 1);
    let mut n_cur = prompt_tokens.len() as i32;
    let n_ctx = n_ctx.max(512) as i32;
    let mut sample_idx = prefill_last_sample_idx(prompt_tokens.len());
    let mut accepted_tokens: Vec<LlamaToken> = Vec::new();
    let mut id_last = *prompt_tokens.last().expect("non-empty prompt");

    while pieces.len() < limit {
        if n_cur >= n_ctx {
            break;
        }

        let context: Vec<LlamaToken> = prompt_tokens
            .iter()
            .chain(accepted_tokens.iter())
            .copied()
            .collect();
        let n_past = n_cur;
        let drafts = spec.draft(n_past, id_last, &context).context("MTP draft")?;
        // `draft()` writes speculative KV at n_past+. Catch-up `process()` on the
        // verified target token reuses those slots and llama_decode(ctx_dft)
        // fails with rc=-1 unless the draft region is dropped first.
        drop_mtp_draft_kv(&mut spec, n_past)?;

        if drafts.is_empty() {
            let Some((token, piece)) = sample_one_and_process(
                target_model,
                &mut spec,
                sampler,
                &mut batch,
                &mut n_cur,
                sample_idx,
                &mut decoder,
            )?
            else {
                break;
            };
            accepted_tokens.push(token);
            id_last = token;
            push_piece(&mut pieces, &mut on_piece, piece)?;
            sample_idx = 0;
            continue;
        }

        let remaining = limit - pieces.len();
        let emit = verify_and_process(
            target_model,
            &mut spec,
            sampler,
            &mut batch,
            &mut n_cur,
            sample_idx,
            &drafts,
            &mut decoder,
            remaining,
        )?;
        spec.accept(u16::try_from(emit.n_draft_accepted).unwrap_or(u16::MAX))
            .context("MTP accept")?;

        for (token, piece) in emit.tokens.iter().zip(emit.pieces.iter()) {
            if target_model.is_eog_token(*token) {
                continue;
            }
            accepted_tokens.push(*token);
            id_last = *token;
            push_piece(&mut pieces, &mut on_piece, piece.clone())?;
        }
        sample_idx = 0;
        if emit.stopped {
            break;
        }
    }

    Ok(spec)
}

/// llama.cpp's MTP contract (as llama-server drives it): `id_last` is the newest sampled token and is NOT yet in the
/// target KV. Each round drafts after it (the MTP head pairs emb(id_last) with the hidden state of the row before),
/// decodes `[id_last, d1..dk]` in ONE target forward, samples every row in order and keeps drafts while the sample
/// equals them (sample-and-match: each emitted token is a target sample given the emitted prefix, one sampler draw
/// per emitted token as in plain decode), trims the rejected rows from both contexts, and tells the drafter how many
/// drafts were accepted (its pending hidden state = the last accepted row). The sampled token at the first mismatch
/// (or after the last draft) becomes the next `id_last`. AQD_MTP_LOOP=legacy restores the previous loop.
#[allow(clippy::too_many_arguments)]
fn run_verify_loop(
    target_model: &LlamaModel,
    spec: &mut MtpSpeculative<'_>,
    sampler: &mut LlamaSampler,
    prompt_tokens: &[LlamaToken],
    max_tokens: u32,
    n_ctx: u32,
    n_max: i32,
    on_piece: &mut Option<&mut dyn FnMut(&str) -> Result<()>>,
) -> Result<()> {
    let mut decoder = UTF_8.new_decoder();
    let mut pieces: Vec<String> = Vec::new();
    let limit = max_tokens.max(1) as usize;
    let n_ctx = n_ctx.max(512) as i32;
    let mut batch = LlamaBatch::new(PREFILL_BATCH_SIZE.max(n_max as usize + 1), 1);
    let mut context: Vec<LlamaToken> = prompt_tokens.to_vec();

    // First token from the prefill logits.
    let mut id_last = sampler.sample(spec.target_context(), prefill_last_sample_idx(prompt_tokens.len()));
    if target_model.is_eog_token(id_last) {
        return Ok(());
    }
    sampler.accept(id_last);
    push_piece(&mut pieces, on_piece, token_to_piece(target_model, id_last, &mut decoder)?)?;
    let mut n_past = prompt_tokens.len() as i32; // position id_last will take
    let (mut rounds, mut proposed, mut accepted) = (0u64, 0u64, 0u64);
    // AQD_MTP_TRACE=1: per-phase wall time (ms totals) in the done line
    let trace = aqd_profile::dev_var("AQD_MTP_TRACE").map(|v| v == "1").unwrap_or(false);
    let mut tm = [0f64; 5]; // draft, decode, process, sample, rollback+accept
    let mut clock = std::time::Instant::now();
    let mut lap = |slot: usize, tm: &mut [f64; 5]| {
        if trace {
            let now = std::time::Instant::now();
            tm[slot] += now.duration_since(clock).as_secs_f64() * 1e3;
            clock = now;
        }
    };

    while pieces.len() < limit && n_past + 1 < n_ctx {
        lap(4, &mut tm);
        let drafts = spec.draft(n_past, id_last, &context).context("MTP draft")?;
        drop_mtp_draft_kv(spec, n_past)?;
        lap(0, &mut tm);
        let room = (limit - pieces.len())
            .saturating_sub(1)
            .min((n_ctx - n_past - 1).max(0) as usize);
        let k = drafts.len().min(room);

        batch.clear();
        batch
            .add(id_last, n_past, &[0], true)
            .map_err(|e| anyhow::anyhow!("MTP verify add: {e}"))?;
        for (i, d) in drafts[..k].iter().enumerate() {
            batch
                .add(*d, n_past + 1 + i as i32, &[0], true)
                .map_err(|e| anyhow::anyhow!("MTP verify add: {e}"))?;
        }
        spec.target_context_mut()
            .decode(&mut batch)
            .map_err(|e| anyhow::anyhow!("MTP verify decode: {e}"))?;
        if trace {
            let _ = spec.target_context().get_logits_ith(0); // synchronise so decode time is measured
        }
        lap(1, &mut tm);
        spec.process(&batch).context("MTP process verify batch")?;
        lap(2, &mut tm);
        context.push(id_last);

        let mut n_acc = 0usize;
        let mut next = None;
        let mut stop = false;
        for i in 0..=k {
            let t = sampler.sample(spec.target_context(), i as i32);
            sampler.accept(t);
            if target_model.is_eog_token(t) {
                stop = true;
                break;
            }
            if i < k && t == drafts[i] {
                n_acc += 1;
                context.push(t);
                push_piece(&mut pieces, on_piece, token_to_piece(target_model, t, &mut decoder)?)?;
                if pieces.len() >= limit {
                    stop = true;
                    break;
                }
                continue;
            }
            next = Some(t);
            break;
        }

        lap(3, &mut tm);
        // keep input rows 0..=n_acc (id_last + accepted drafts); drop the rejected draft rows
        let keep_end = n_past + 1 + n_acc as i32;
        if n_acc < k {
            rollback_suffix(spec.target_context_mut(), keep_end)
                .context("roll back target after MTP reject")?;
            drop_mtp_draft_kv(spec, keep_end).context("trim MTP KV after reject")?;
        }
        if !drafts.is_empty() {
            spec.accept(u16::try_from(n_acc).unwrap_or(u16::MAX))
                .context("MTP accept")?;
        }
        rounds += 1;
        proposed += k as u64;
        accepted += n_acc as u64;
        n_past = keep_end;
        if stop {
            break;
        }
        let Some(t) = next else { break };
        push_piece(&mut pieces, on_piece, token_to_piece(target_model, t, &mut decoder)?)?;
        id_last = t;
    }
    info!(rounds, proposed, accepted, emitted = pieces.len(),
          ms_draft = tm[0] as u64, ms_decode = tm[1] as u64, ms_process = tm[2] as u64,
          ms_sample = tm[3] as u64, ms_rollback = tm[4] as u64, "MTP verify loop done");
    Ok(())
}

/// Remove positions `from..` of sequence 0 in ONE seq_rm: hybrid (recurrent) memory restores the state snapshot
/// taken at `from` (the context keeps n_rs_seq per-token snapshots of the last batch). Popping the tail one position
/// at a time can only undo a single step there.
fn rollback_suffix(ctx: &mut llama_cpp_2::context::LlamaContext<'_>, from: i32) -> Result<()> {
    let p0 = u32::try_from(from).context("rollback pos")?;
    let ok = ctx
        .clear_kv_cache_seq(Some(0), Some(p0), None)
        .map_err(|e| anyhow::anyhow!("seq_rm from {from}: {e}"))?;
    let max = ctx.kv_cache_seq_pos_max(0);
    anyhow::ensure!(ok && max < from, "seq_rm from {from} failed (ok={ok}, pos_max={max})");
    Ok(())
}

fn prefill_with_mtp_process(
    spec: &mut MtpSpeculative<'_>,
    prompt_tokens: &[LlamaToken],
    prompt_total: u32,
    progress: &mut Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
) -> Result<()> {
    let mut batch = LlamaBatch::new(PREFILL_BATCH_SIZE, 1);
    let all_logits = aqd_profile::dev_var("AQD_MTP_PREFILL_LOGITS").map(|v| v == "all").unwrap_or(false);
    for chunk_start in (0..prompt_tokens.len()).step_by(PREFILL_BATCH_SIZE) {
        batch.clear();
        let chunk_end = (chunk_start + PREFILL_BATCH_SIZE).min(prompt_tokens.len());
        for (i, token) in prompt_tokens[chunk_start..chunk_end].iter().enumerate() {
            let pos = chunk_start + i;
            // MTP process() reads the nextn hidden state of every ubatch row: the MTP target context extracts it
            // unmasked (all rows, whatever the output flags), so only the last prompt row needs logits.
            // AQD_MTP_PREFILL_LOGITS=all restores logits on every row.
            let want_logits = all_logits || pos + 1 == prompt_tokens.len();
            batch
                .add(*token, pos as i32, &[0], want_logits)
                .map_err(|e| anyhow::anyhow!("MTP prefill batch add: {e}"))?;
        }
        spec.target_context_mut()
            .decode(&mut batch)
            .map_err(|e| anyhow::anyhow!("MTP prefill decode: {e}"))?;
        spec.process(&batch).context("MTP process prefill batch")?;
        if let Some(cb) = progress.as_deref_mut() {
            cb(chunk_end as u32, prompt_total)?;
        }
    }
    Ok(())
}

/// Drop MTP-context KV from `n_past` onward (the region `draft()` occupies).
fn drop_mtp_draft_kv(spec: &mut MtpSpeculative<'_>, n_past: i32) -> Result<()> {
    trim_ctx_before(spec.draft_context_mut(), n_past).context("drop MTP draft KV before process")
}

fn sample_one_and_process(
    target_model: &LlamaModel,
    spec: &mut MtpSpeculative<'_>,
    sampler: &mut LlamaSampler,
    batch: &mut LlamaBatch<'_>,
    n_cur: &mut i32,
    sample_idx: i32,
    decoder: &mut encoding_rs::Decoder,
) -> Result<Option<(LlamaToken, String)>> {
    let token = sampler.sample(spec.target_context(), sample_idx);
    if target_model.is_eog_token(token) {
        return Ok(None);
    }
    sampler.accept(token);
    let piece = token_to_piece(target_model, token, decoder)?;
    batch.clear();
    batch
        .add(token, *n_cur, &[0], true)
        .map_err(|e| anyhow::anyhow!("MTP batch add: {e}"))?;
    *n_cur += 1;
    spec.target_context_mut()
        .decode(batch)
        .map_err(|e| anyhow::anyhow!("MTP decode: {e}"))?;
    spec.process(batch).context("MTP process sampled token")?;
    Ok(Some((token, piece)))
}

struct MtpEmit {
    tokens: Vec<LlamaToken>,
    pieces: Vec<String>,
    stopped: bool,
    n_draft_accepted: usize,
}

fn push_decoded(
    out: &mut MtpEmit,
    target_model: &LlamaModel,
    token: LlamaToken,
    decoder: &mut encoding_rs::Decoder,
) -> Result<bool> {
    if target_model.is_eog_token(token) {
        out.stopped = true;
        return Ok(false);
    }
    out.tokens.push(token);
    out.pieces
        .push(token_to_piece(target_model, token, decoder)?);
    Ok(true)
}

fn verify_and_process(
    target_model: &LlamaModel,
    spec: &mut MtpSpeculative<'_>,
    sampler: &mut LlamaSampler,
    batch: &mut LlamaBatch<'_>,
    n_cur: &mut i32,
    sample_idx: i32,
    proposals: &[LlamaToken],
    decoder: &mut encoding_rs::Decoder,
    remaining: usize,
) -> Result<MtpEmit> {
    let mut out = MtpEmit {
        tokens: Vec::new(),
        pieces: Vec::new(),
        stopped: false,
        n_draft_accepted: 0,
    };
    if proposals.is_empty() || remaining == 0 {
        return Ok(out);
    }

    let verified_0 = sampler.sample(spec.target_context(), sample_idx);
    if target_model.is_eog_token(verified_0) {
        sampler.accept(verified_0);
        out.stopped = true;
        return Ok(out);
    }

    if verified_0 != proposals[0] {
        sampler.accept(verified_0);
        let _ = push_decoded(&mut out, target_model, verified_0, decoder)?;
        decode_and_process(spec, batch, verified_0, n_cur)?;
        info!(accepted = 0, proposed = proposals.len(), "MTP reject");
        return Ok(out);
    }

    // First draft token matches current logits. Verify the rest in one target
    // forward (plus a later bonus sample) instead of one decode per token.
    let n_prop = proposals.len().min(remaining);
    batch.clear();
    for (i, token) in proposals[..n_prop].iter().enumerate() {
        batch
            .add(*token, *n_cur + i as i32, &[0], true)
            .map_err(|e| anyhow::anyhow!("MTP batched verify add: {e}"))?;
    }
    spec.target_context_mut()
        .decode(batch)
        .map_err(|e| anyhow::anyhow!("MTP batched verify decode: {e}"))?;
    spec.process(batch).context("MTP process verify batch")?;

    sampler.accept(verified_0);
    if !push_decoded(&mut out, target_model, proposals[0], decoder)? {
        trim_after(*n_cur + 1, spec)?;
        return Ok(out);
    }
    out.n_draft_accepted = 1;

    let mut n_accepted = 1usize;
    for i in 1..n_prop {
        let verified = sampler.sample(spec.target_context(), (i - 1) as i32);
        if target_model.is_eog_token(verified) {
            sampler.accept(verified);
            out.n_draft_accepted = i;
            out.stopped = true;
            trim_after(*n_cur + i as i32, spec)?;
            *n_cur += i as i32;
            return Ok(out);
        }
        if verified != proposals[i] {
            sampler.accept(verified);
            trim_after(*n_cur + i as i32, spec)?;
            *n_cur += i as i32;
            decode_and_process(spec, batch, verified, n_cur)?;
            let _ = push_decoded(&mut out, target_model, verified, decoder)?;
            out.n_draft_accepted = i;
            info!(
                accepted = n_accepted,
                proposed = proposals.len(),
                "MTP reject"
            );
            return Ok(out);
        }
        sampler.accept(verified);
        if !push_decoded(&mut out, target_model, proposals[i], decoder)? {
            trim_after(*n_cur + i as i32 + 1, spec)?;
            *n_cur += i as i32 + 1;
            out.n_draft_accepted = i;
            return Ok(out);
        }
        n_accepted += 1;
        out.n_draft_accepted = n_accepted;
    }

    *n_cur += n_prop as i32;
    info!(n_accepted, n_proposed = proposals.len(), "MTP accept");

    if out.tokens.len() < remaining {
        let bonus = sampler.sample(spec.target_context(), (n_prop - 1) as i32);
        if target_model.is_eog_token(bonus) {
            sampler.accept(bonus);
            out.stopped = true;
            return Ok(out);
        }
        sampler.accept(bonus);
        decode_and_process(spec, batch, bonus, n_cur)?;
        let _ = push_decoded(&mut out, target_model, bonus, decoder)?;
    }

    Ok(out)
}

fn trim_after(from: i32, spec: &mut MtpSpeculative<'_>) -> Result<()> {
    trim_ctx_before(spec.target_context_mut(), from).context("trim target KV after MTP reject")?;
    drop_mtp_draft_kv(spec, from).context("trim MTP KV after reject")?;
    Ok(())
}

fn decode_and_process(
    spec: &mut MtpSpeculative<'_>,
    batch: &mut LlamaBatch<'_>,
    token: LlamaToken,
    n_cur: &mut i32,
) -> Result<()> {
    batch.clear();
    batch
        .add(token, *n_cur, &[0], true)
        .map_err(|e| anyhow::anyhow!("MTP verify batch add: {e}"))?;
    spec.target_context_mut()
        .decode(batch)
        .map_err(|e| anyhow::anyhow!("MTP verify decode: {e}"))?;
    spec.process(batch).context("MTP process verify token")?;
    *n_cur += 1;
    Ok(())
}
