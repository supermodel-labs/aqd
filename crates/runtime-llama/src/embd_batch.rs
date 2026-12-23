//! Direct `llama_batch` embedding injection (not exposed by llama-cpp-2's token-only API).

use std::marker::PhantomData;
use std::ptr;

use anyhow::{Context, Result};
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_sys_2::{llama_batch, llama_batch_free, llama_batch_init, llama_pos};

pub struct EmbdBatch {
    pub batch: llama_batch,
    n_embd: usize,
    allocated: i32,
}

impl EmbdBatch {
    pub fn new(max_tokens: usize, n_embd: usize) -> Self {
        let allocated = i32::try_from(max_tokens).expect("max_tokens fits in i32");
        let n_embd_i32 = i32::try_from(n_embd).expect("n_embd fits in i32");
        let batch = unsafe { llama_batch_init(allocated, n_embd_i32, 1) };
        Self {
            batch,
            n_embd,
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
}

impl Drop for EmbdBatch {
    fn drop(&mut self) {
        unsafe {
            llama_batch_free(self.batch);
        }
    }
}

/// Convert an embedding batch into [`LlamaBatch`] for `LlamaContext::decode`.
pub fn into_llama_batch(embd: EmbdBatch) -> Result<LlamaBatch<'static>> {
    let n_tokens = embd.n_tokens();
    if n_tokens <= 0 {
        anyhow::bail!("empty embedding batch");
    }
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
