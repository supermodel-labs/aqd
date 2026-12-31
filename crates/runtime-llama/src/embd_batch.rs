//! Direct `llama_batch` embedding injection (not exposed by llama-cpp-2's token-only API).
//!
//! M-RoPE models (`mrope` / `imrope`: Qwen3.5, qwen4exp, ...) read `n_pos_per_embd` (4) positions for every
//! embedding row, section-major (`pos[j * n_tokens + i]`), and take them as given: llama.cpp expands a text
//! position to `[p, p, p, 0]` only for token rows. `llama_batch_init` allocates one position per row, so a batch
//! that sets only `pos[i]` makes llama.cpp read sections 1..3 from past the allocation: heap garbage that shifts
//! RoPE on every full-attention layer of a downstream split stage, differently from run to run.

use std::marker::PhantomData;
use std::ptr;

use anyhow::{Context, Result};
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_sys_2::{llama_batch, llama_batch_free, llama_batch_init, llama_pos};

pub struct EmbdBatch {
    pub batch: llama_batch,
    n_embd: usize,
    /// Positions per row llama.cpp reads (`LlamaModel::n_pos_per_embd`); `batch.pos` holds `allocated * n_pos`.
    n_pos: usize,
    allocated: i32,
}

impl EmbdBatch {
    /// A batch of up to `max_tokens` rows of `n_embd` floats for `model`'s embedding input.
    pub fn new(model: &LlamaModel, max_tokens: usize, n_embd: usize) -> Self {
        Self::with_positions(max_tokens, n_embd, model.n_pos_per_embd())
    }

    fn with_positions(max_tokens: usize, n_embd: usize, n_pos: usize) -> Self {
        let allocated = i32::try_from(max_tokens).expect("max_tokens fits in i32");
        let n_embd_i32 = i32::try_from(n_embd).expect("n_embd fits in i32");
        let n_pos = n_pos.max(1);
        let mut batch = unsafe { llama_batch_init(allocated, n_embd_i32, 1) };
        if n_pos > 1 {
            // llama_batch_free frees `pos` with free(), so grow it with the same allocator.
            let bytes = std::mem::size_of::<llama_pos>() * max_tokens.max(1) * n_pos;
            let grown = unsafe { libc::realloc(batch.pos.cast(), bytes) }.cast::<llama_pos>();
            assert!(!grown.is_null(), "allocating {bytes} bytes of embedding positions");
            batch.pos = grown;
        }
        Self {
            batch,
            n_embd,
            n_pos,
            allocated,
        }
    }

    pub fn add(&mut self, embedding: &[f32], pos: llama_pos, logits: bool) -> Result<()> {
        self.add_seq(embedding, pos, 0, logits)
    }

    /// Like [`Self::add`] for sequence `seq` (multi-sequence contexts).
    pub fn add_seq(&mut self, embedding: &[f32], pos: llama_pos, seq: i32, logits: bool) -> Result<()> {
        anyhow::ensure!(
            embedding.len() == self.n_embd,
            "embedding len {} != n_embd {}",
            embedding.len(),
            self.n_embd
        );
        let i = self.batch.n_tokens as usize;
        if self.batch.n_tokens >= self.allocated {
            anyhow::bail!("embedding batch full");
        }

        unsafe {
            let dst = self.batch.embd.add(i * self.n_embd);
            ptr::copy_nonoverlapping(embedding.as_ptr(), dst, self.n_embd);

            // Section 0 (the KV position); the other M-RoPE sections are laid out in `finish_positions`,
            // once the row count that sets their stride is known.
            self.batch.pos.add(i).write(pos);
            self.batch.n_seq_id.add(i).write(1);
            let seq_ptr = *self.batch.seq_id.add(i);
            seq_ptr.write(seq);
            self.batch.logits.add(i).write(i8::from(logits));
        }
        self.batch.n_tokens += 1;
        Ok(())
    }

    pub fn n_tokens(&self) -> i32 {
        self.batch.n_tokens
    }

    /// Fill M-RoPE sections 1.. section-major from each row's text position, as llama.cpp does for token rows:
    /// `[p, p, p, 0]`. Section 0 already sits at `pos[0..n)`, so writing `pos[n..)` leaves it intact.
    fn finish_positions(&mut self) {
        let n = self.batch.n_tokens as usize;
        for j in 1..self.n_pos {
            for i in 0..n {
                unsafe {
                    let p = if j < 3 { *self.batch.pos.add(i) } else { 0 };
                    self.batch.pos.add(j * n + i).write(p);
                }
            }
        }
    }

    /// The positions llama.cpp will read, section-major (tests).
    #[cfg(test)]
    fn positions(&self) -> Vec<llama_pos> {
        let n = self.batch.n_tokens as usize * self.n_pos;
        (0..n).map(|k| unsafe { *self.batch.pos.add(k) }).collect()
    }
}

impl Drop for EmbdBatch {
    fn drop(&mut self) {
        unsafe {
            llama_batch_free(self.batch);
        }
    }
}

/// Convert an embedding batch into [`LlamaBatch`] for `LlamaContext::decode`.
pub fn into_llama_batch(mut embd: EmbdBatch) -> Result<LlamaBatch<'static>> {
    let n_tokens = embd.n_tokens();
    if n_tokens <= 0 {
        anyhow::bail!("empty embedding batch");
    }
    embd.finish_positions();
    let allocated = usize::try_from(embd.allocated).context("allocated")?;
    let mut initialized_logits = Vec::new();
    for i in 0..n_tokens {
        let logits_on = unsafe { *embd.batch.logits.add(i as usize) != 0 };
        if logits_on {
            initialized_logits.push(i);
        }
    }
    let llama_batch = embd.batch;
    std::mem::forget(embd);

    let wrapper = LlamaBatchWrapper {
        allocated,
        initialized_logits,
        llama_batch,
        phantom: PhantomData,
    };
    Ok(unsafe { std::mem::transmute(wrapper) })
}

/// Owns an `llama_batch` allocation; field layout must match the C struct for transmute.
struct LlamaBatchWrapper<'a> {
    #[allow(dead_code)]
    allocated: usize,
    #[allow(dead_code)]
    initialized_logits: Vec<i32>,
    #[allow(dead_code)]
    llama_batch: llama_batch,
    phantom: PhantomData<&'a [LlamaToken]>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batch(n_pos: usize, positions: &[llama_pos]) -> EmbdBatch {
        let mut b = EmbdBatch::with_positions(positions.len() + 2, 3, n_pos);
        for (s, &p) in positions.iter().enumerate() {
            b.add_seq(&[0.0; 3], p, s as i32 % 2, false).unwrap();
        }
        b
    }

    #[test]
    fn plain_rope_keeps_one_position_per_row() {
        let mut b = batch(1, &[5, 6, 7]);
        b.finish_positions();
        assert_eq!(b.positions(), vec![5, 6, 7]);
    }

    #[test]
    fn mrope_rows_get_every_section_section_major() {
        // fewer rows than allocated: the section stride is the row count, not the capacity
        let mut b = batch(4, &[5, 6, 7]);
        b.finish_positions();
        assert_eq!(b.positions(), vec![5, 6, 7, 5, 6, 7, 5, 6, 7, 0, 0, 0]);
    }

    #[test]
    fn mrope_single_row() {
        let mut b = batch(4, &[41]);
        b.finish_positions();
        assert_eq!(b.positions(), vec![41, 41, 41, 0]);
    }
}
