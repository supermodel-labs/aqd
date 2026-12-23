#pragma once

#include "llama.cpp/include/llama.h"

#include <stdbool.h>
#include <stddef.h>

struct llama_model;
struct llama_sampler;
struct llama_rs_mtp_speculative;
struct llama_rs_peg_parser;
struct llama_vocab;

struct llama_rs_grammar_trigger {
    int type;
    char * value;
    llama_token token;
};

struct llama_rs_chat_template_result {
    char * prompt;
    char * grammar;
    struct llama_rs_peg_parser * parser;
    char * generation_prompt;
    int chat_format;
    bool grammar_lazy;
    struct llama_rs_grammar_trigger * grammar_triggers;
    size_t grammar_triggers_count;
    char ** preserved_tokens;
    size_t preserved_tokens_count;
    char ** additional_stops;
    size_t additional_stops_count;
};

#include "wrapper_utils.h"

#ifdef __cplusplus
extern "C" {
#endif

struct llama_rs_peg_parser * llama_rs_peg_parser_clone(const struct llama_rs_peg_parser * parser);
void llama_rs_peg_parser_free(struct llama_rs_peg_parser * parser);

llama_rs_status llama_rs_json_schema_to_grammar(
    const char * schema_json,
    bool force_gbnf,
    char ** out_grammar);

struct llama_sampler * llama_rs_sampler_init_grammar(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root);

struct llama_sampler * llama_rs_sampler_init_grammar_lazy(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_words,
    size_t num_trigger_words,
    const llama_token * trigger_tokens,
    size_t num_trigger_tokens);

struct llama_sampler * llama_rs_sampler_init_grammar_lazy_patterns(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_patterns,
    size_t num_trigger_patterns,
    const llama_token * trigger_tokens,
    size_t num_trigger_tokens);

llama_rs_status llama_rs_sampler_accept(struct llama_sampler * sampler, llama_token token);

// Fit model/context params to device memory (wraps llama.cpp's common_fit_params).
// Returns common_params_fit_status as an int: 0 = success, 1 = failure, 2 = error.
int llama_rs_fit_params(
    const char * path_model,
    struct llama_model_params * mparams,
    struct llama_context_params * cparams,
    float * tensor_split,
    struct llama_model_tensor_buft_override * tensor_buft_overrides,
    size_t * margins,
    uint32_t n_ctx_min,
    enum ggml_log_level log_level);

void llama_rs_memory_breakdown_print(const struct llama_context * ctx);

struct llama_rs_mtp_speculative * llama_rs_mtp_speculative_init(
    struct llama_context * ctx_tgt,
    struct llama_context * ctx_dft,
    int32_t n_max,
    int32_t n_min,
    float p_min);

void llama_rs_mtp_speculative_free(struct llama_rs_mtp_speculative * spec);

llama_rs_status llama_rs_mtp_speculative_begin(
    struct llama_rs_mtp_speculative * spec,
    const llama_token * prompt_tokens,
    size_t prompt_tokens_count);

llama_rs_status llama_rs_mtp_speculative_process(
    struct llama_rs_mtp_speculative * spec,
    const struct llama_batch * batch);

llama_rs_status llama_rs_mtp_speculative_draft(
    struct llama_rs_mtp_speculative * spec,
    llama_pos n_past,
    llama_token id_last,
    const llama_token * prompt_tokens,
    size_t prompt_tokens_count,
    llama_token * out_tokens,
    size_t out_tokens_capacity,
    size_t * out_tokens_count);

llama_rs_status llama_rs_mtp_speculative_accept(
    struct llama_rs_mtp_speculative * spec,
    uint16_t n_accepted);

/* Multi-sequence native MTP (one llama.cpp speculative state for n_seq sequences sharing ctx_tgt/ctx_dft). */
struct llama_rs_mtp_multi;

struct llama_rs_mtp_multi * llama_rs_mtp_multi_init(
    struct llama_context * ctx_tgt,
    struct llama_context * ctx_dft,
    int32_t n_max,
    uint32_t n_seq);

void llama_rs_mtp_multi_free(struct llama_rs_mtp_multi * spec);

/* Before a sequence's prefill: zero its carried hidden row (slot reuse). */
llama_rs_status llama_rs_mtp_multi_reset(struct llama_rs_mtp_multi * spec, llama_seq_id seq_id);

/* After a sequence's prefill: resets its draft sampler. */
llama_rs_status llama_rs_mtp_multi_begin(
    struct llama_rs_mtp_multi * spec,
    llama_seq_id seq_id,
    const llama_token * prompt_tokens,
    size_t prompt_tokens_count);

/* Observe a target batch (tokens only, one seq id per row, rows of a sequence contiguous). */
llama_rs_status llama_rs_mtp_multi_process(
    struct llama_rs_mtp_multi * spec,
    const struct llama_batch * batch);

/* Draft for n_req sequences in one batched draft pass. out_tokens holds n_req * n_max slots
   (row r at r * n_max); out_counts[r] receives the number of drafted tokens for request r. */
llama_rs_status llama_rs_mtp_multi_draft(
    struct llama_rs_mtp_multi * spec,
    size_t n_req,
    const llama_seq_id * seq_ids,
    const llama_pos * pos0,
    const llama_token * id_last,
    const int32_t * n_max_each,
    llama_token * out_tokens,
    int32_t * out_counts);

llama_rs_status llama_rs_mtp_multi_accept(
    struct llama_rs_mtp_multi * spec,
    llama_seq_id seq_id,
    uint16_t n_accepted);

void llama_rs_chat_template_result_free(struct llama_rs_chat_template_result * result);
void llama_rs_string_free(char * ptr);

#ifdef __cplusplus
}
#endif
