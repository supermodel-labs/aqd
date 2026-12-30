#include "models.h"

// Residual-block starts in [begin, end). Block 0 is a start.
static uint32_t block_starts(uint32_t begin, uint32_t end, uint32_t block) {
    if (block == 0 || end <= begin) {
        return 0;
    }
    const uint32_t first = ((begin + block - 1) / block) * block;
    if (first >= end) {
        return 0;
    }
    return (end - 1) / block - first / block + 1;
}

// Blocks sitting in the residual bank after global layers [0, boundary) have run.
// The loop contributes one pass: later passes reset the bank to the prelude.
static uint32_t bank_blocks_at(uint32_t boundary, uint32_t core_start, uint32_t core_end, uint32_t block) {
    const uint32_t prefix_end = boundary < core_start ? boundary : core_start;
    uint32_t n = block_starts(0, prefix_end, block);
    if (boundary >= core_end) {
        n += block_starts(core_start, core_end, block);
        n += block_starts(core_end, boundary, block);
    }
    return n;
}

static uint32_t packed_bank_width(uint32_t n_embd, uint32_t n_blocks) {
    if (n_blocks > 0 && n_embd > UINT32_MAX / (1u + n_blocks)) {
        throw std::runtime_error("inkling2_loop: residual block bank is too wide");
    }
    return n_embd * (1u + n_blocks);
}

int llama_model_inkling2_loop::layer_phys(int il) const {
    if (il < n_phys || core_end <= core_start) {
        return il;
    }
    return core_start + (il - n_phys) % (core_end - core_start);
}

void llama_model_inkling2_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);
    ml.get_key(LLM_KV_LOOP_VARYING,   varying, false);
    ml.get_key(LLM_KV_AQD_LAYER_GLOBAL_START, layer_global_start, false);

    n_phys = hparams.n_layer();
    global_core_start = core_start;
    global_core_end   = core_end;
    const uint32_t block = hparams.attn_res_block_size;
    const uint32_t g0 = layer_global_start;
    const uint32_t g1 = g0 + (uint32_t) n_phys;
    // a fixed loop needs at least 2 passes, a variable loop at least 1
    if (!block || n_passes < (varying ? 1u : 2u) || !gate_rank || !global_core_start || global_core_start >= global_core_end ||
        global_core_start % block || global_core_end % block || hparams.n_layer_nextn) {
        throw std::runtime_error(format("inkling2_loop: invalid loop core [%u, %u) with block size %u, %u passes or gate rank %u for %d layers",
                global_core_start, global_core_end, block, n_passes, gate_rank, n_phys));
    }
    if (g0 % block) {
        throw std::runtime_error(format("inkling2_loop: shard starts at layer %u, which is not a multiple of the residual block size %u",
                g0, block));
    }

    const bool contains = g0 <= global_core_start && g1 >= global_core_end;
    const bool before   = g1 <= global_core_start;
    const bool after    = g0 >= global_core_end;
    if (!(contains || before || after)) {
        throw std::runtime_error(format(
                "inkling2_loop: shard layers [%u, %u) cut the loop core [%u, %u). Split only at a loop boundary",
                g0, g1, global_core_start, global_core_end));
    }

    loop_in_shard = contains;
    if (!contains) {
        // the loop weights live on another shard; this file runs only its own layers
        core_start = 0;
        core_end   = 0;
        return;
    }

    core_start = global_core_start - g0;
    core_end   = global_core_end - g0;
    if (core_end > (uint32_t) n_phys) {
        throw std::runtime_error(format("inkling2_loop: local loop core [%u, %u) does not fit %d layers",
                core_start, core_end, n_phys));
    }

    const size_t n_slot = n_phys + (size_t) (n_passes - 1)*(core_end - core_start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("inkling2_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    // expand to the cache slots before load_tensors() allocates the layers and the memory
    hparams.n_layer_all = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

void llama_model_inkling2_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_tensors(ml);

    if ((output == nullptr) != (output_res_query == nullptr)) {
        throw std::runtime_error("inkling2_loop: output and output_res_query must live on the same shard");
    }

    const uint32_t block = hparams.attn_res_block_size;
    if (layer_global_start > 0) {
        const uint32_t n_blocks = bank_blocks_at(layer_global_start, global_core_start, global_core_end, block);
        hparams.n_embd_inp_impl = packed_bank_width(hparams.n_embd, n_blocks);
    }
    if (output == nullptr) {
        const uint32_t end = layer_global_start + (uint32_t) n_phys;
        const uint32_t n_blocks = bank_blocks_at(end, global_core_start, global_core_end, block);
        hparams.n_embd_out_impl = packed_bank_width(hparams.n_embd, n_blocks);
    }

    if (!loop_in_shard) {
        return;
    }

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_DOWN,   LLM_TENSOR_LOOP_K_CTRL_DOWN,   LLM_TENSOR_LOOP_V_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN   };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_GAIN,   LLM_TENSOR_LOOP_K_CTRL_GAIN,   LLM_TENSOR_LOOP_V_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN   };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET, LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        // the q, k, v and ffn message queries
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, 0);
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, 0);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, 0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, 0);
        }
    }
}

void llama_model_inkling2_loop::post_arch_tensors(llama_model_loader &) {
    // share the physical weights, each cache slot keeps its own KV and conv state
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_inkling2_loop::graph::graph(const llm_graph_params & params) : llama_model_inkling2::graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_inkling2_loop &>(model);
    const int start = m.core_start;
    const int end   = m.core_end;

    std::vector<ggml_tensor *> blocks;
    ggml_tensor * cur;
    if (m.layer_global_start > 0) {
        // [cur | block0 | block1 | ...] along dim 0, one row per token
        prepare_aux_inputs();
        const int64_t width = hparams.n_embd_inp();
        GGML_ASSERT(n_embd > 0 && width % n_embd == 0);
        auto wide = std::make_unique<llm_graph_input_embd>(width);
        wide->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width, n_tokens);
        ggml_set_input(wide->embd);
        cb(wide->embd, "inp_block_bank", -1);
        ggml_tensor * packed = wide->embd;
        res->add_input(std::move(wide));

        cur = ggml_cont(ctx0, ggml_view_2d(ctx0, packed, n_embd, n_tokens, packed->nb[1], 0));
        const int64_t n_blocks = width / n_embd - 1;
        for (int64_t i = 0; i < n_blocks; ++i) {
            const size_t off = (size_t) (i + 1) * (size_t) n_embd * ggml_element_size(packed);
            blocks.push_back(ggml_cont(ctx0, ggml_view_2d(ctx0, packed, n_embd, n_tokens, packed->nb[1], off)));
        }
    } else {
        cur = build_inputs();
    }

    // DSpark target features are indexed by layer visit, not by cache slot
    int visit = 0;

    if (m.loop_in_shard) {
        for (int il = 0; il < start; ++il) {
            res->t_layer_inp[visit++] = cur;
            cur = build_layer(il, il, cur, blocks);
        }

        // every pass starts from the prelude output
        auto * prelude = cur;
        const auto prelude_blocks = blocks;
        for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
            // the bank of the previous pass: its blocks after the first core block, and its output
            std::vector<ggml_tensor *> bank;
            ggml_tensor * bank_out = nullptr;
            if (pass > 0) {
                bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
                bank_out = cur;
                cur = prelude;
                blocks = prelude_blocks;
            }
            for (int ip = start; ip < end; ++ip) {
                const int il = pass == 0 ? ip : m.n_phys + (pass - 1)*(end - start) + (ip - start);
                res->t_layer_inp[visit++] = cur;
                if (pass == 0) {
                    cur = build_layer(il, ip, cur, blocks);
                    continue;
                }
                const auto & loop = m.loop_layers[ip - start];
                cur = build_layer(il, ip, cur, blocks, mix(bank, bank_out, loop.msg_query), &loop);
            }
        }

        for (int il = end; il < m.n_phys; ++il) {
            res->t_layer_inp[visit++] = cur;
            cur = build_layer(il, il, cur, blocks);
        }
    } else {
        for (int il = 0; il < m.n_phys; ++il) {
            res->t_layer_inp[visit++] = cur;
            cur = build_layer(il, il, cur, blocks);
        }
    }
    GGML_ASSERT(visit == n_layer);

    if (m.output == nullptr) {
        ggml_tensor * packed = cur;
        for (ggml_tensor * block : blocks) {
            packed = ggml_concat(ctx0, packed, block, 0);
        }
        packed = ggml_cont(ctx0, packed);
        // a split stage reads each token's boundary row as h_nextn
        res->t_h_nextn = packed;
        // keep the output-id input in the graph; an unused one is never allocated
        if (inp_out_ids) {
            packed = ggml_get_rows(ctx0, packed, inp_out_ids);
            if (!crop_after_nextn(inp_out_ids)) {
                res->t_h_nextn = packed;
            }
        }
        cb(packed, "result_embd", -1);
        res->t_embd = packed;
        GGML_ASSERT(packed->ne[0] == (int64_t) hparams.n_embd_out());
    } else {
        build_output(cur, blocks);
    }
}
