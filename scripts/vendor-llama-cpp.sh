#!/usr/bin/env bash
# Populate third-party llama.cpp crates from crates.io and apply aqd patches.
#
# llama-cpp-sys-2 0.1.154 dropped the OpenAI chat wrappers. aqd still needs them
# for thinking/tools, so this script copies wrapper_oai + helper FFI from 0.1.146
# and restores llama-cpp-2's openai module on top of 0.1.154.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SYS_DEST="$ROOT/third-party/llama-cpp-sys-2"
BIND_DEST="$ROOT/third-party/llama-cpp-2"
SYS_VERSION="0.1.154"
BIND_VERSION="0.1.154"
OAI_VERSION="0.1.146"

find_crate_src() {
  local name="$1"
  local version="$2"
  local path
  for path in "$HOME/.cargo/registry/src"/*/"${name}-${version}"; do
    if [[ -d "$path" ]]; then
      echo "$path"
      return 0
    fi
  done
  return 1
}

SYS_SRC="$(find_crate_src llama-cpp-sys-2 "$SYS_VERSION" || true)"
BIND_SRC="$(find_crate_src llama-cpp-2 "$BIND_VERSION" || true)"
OAI_SYS_SRC="$(find_crate_src llama-cpp-sys-2 "$OAI_VERSION" || true)"
OAI_BIND_SRC="$(find_crate_src llama-cpp-2 "$OAI_VERSION" || true)"

if [[ -z "${SYS_SRC:-}" || ! -d "$SYS_SRC/llama.cpp" ]]; then
  echo "llama-cpp-sys-2-$SYS_VERSION not in cargo registry; run: cargo fetch" >&2
  exit 1
fi
if [[ -z "${BIND_SRC:-}" ]]; then
  echo "llama-cpp-2-$BIND_VERSION not in cargo registry; run: cargo fetch" >&2
  exit 1
fi
if [[ -z "${OAI_BIND_SRC:-}" || ! -f "$OAI_BIND_SRC/src/openai.rs" ]]; then
  echo "llama-cpp-2-$OAI_VERSION (openai.rs) not in cargo registry" >&2
  exit 1
fi

OAI_STASH="$(mktemp -d)"
if [[ -n "${OAI_SYS_SRC:-}" && -f "$OAI_SYS_SRC/wrapper_oai.cpp" ]]; then
  cp "$OAI_SYS_SRC/wrapper_oai.h" "$OAI_STASH/wrapper_oai.h"
  cp "$OAI_SYS_SRC/wrapper_oai.cpp" "$OAI_STASH/wrapper_oai.cpp"
elif [[ -f "$SYS_DEST/wrapper_oai.cpp" ]]; then
  cp "$SYS_DEST/wrapper_oai.h" "$OAI_STASH/wrapper_oai.h"
  cp "$SYS_DEST/wrapper_oai.cpp" "$OAI_STASH/wrapper_oai.cpp"
else
  echo "OpenAI wrappers not found in llama-cpp-sys-2-$OAI_VERSION or $SYS_DEST" >&2
  exit 1
fi
trap 'rm -rf "$OAI_STASH"' EXIT

echo "Vendoring llama-cpp-sys-2 $SYS_VERSION from $SYS_SRC"
mkdir -p "$ROOT/third-party"
rsync -a --delete --exclude Cargo.lock "$SYS_SRC/" "$SYS_DEST/"

echo "Restoring OpenAI wrappers from llama-cpp-sys-2 $OAI_VERSION"
cp "$OAI_STASH/wrapper_oai.h" "$SYS_DEST/wrapper_oai.h"
cp "$OAI_STASH/wrapper_oai.cpp" "$SYS_DEST/wrapper_oai.cpp"

python3 - "$SYS_DEST" "$ROOT" <<'PY'
import pathlib
import sys

dest = pathlib.Path(sys.argv[1])
root = pathlib.Path(sys.argv[2])

# --- wrapper.h: include OAI FFI when common is built ---
wrapper_h = dest / "wrapper.h"
text = wrapper_h.read_text()
old = """#ifdef LLAMA_RS_BUILD_COMMON
#include "wrapper_common.h"
#endif
"""
new = """#ifdef LLAMA_RS_BUILD_COMMON
#include "wrapper_common.h"
#include "wrapper_oai.h"
#endif
"""
if old not in text:
    if '#include "wrapper_oai.h"' in text:
        print("wrapper.h already includes wrapper_oai.h")
    else:
        raise SystemExit("wrapper.h common include block not found")
else:
    wrapper_h.write_text(text.replace(old, new, 1))
    print("patched wrapper.h")

# --- Cargo.toml include list ---
cargo = dest / "Cargo.toml"
text = cargo.read_text()
needle = '''    "wrapper_common.h",
    "wrapper_common.cpp",
'''
insert = '''    "wrapper_common.h",
    "wrapper_common.cpp",
    "wrapper_oai.h",
    "wrapper_oai.cpp",
'''
if "wrapper_oai.cpp" not in text:
    if needle not in text:
        raise SystemExit("Cargo.toml wrapper_common include block not found")
    cargo.write_text(text.replace(needle, insert, 1))
    print("patched Cargo.toml include")
else:
    print("Cargo.toml already includes wrapper_oai")

# --- wrapper_utils.h: keep aqd OAI helpers ---
utils = dest / "wrapper_utils.h"
utils.write_text(r'''#pragma once

#include <stdbool.h>
#include <stddef.h>

typedef enum llama_rs_status {
    LLAMA_RS_STATUS_OK = 0,
    LLAMA_RS_STATUS_INVALID_ARGUMENT = -1,
    LLAMA_RS_STATUS_ALLOCATION_FAILED = -2,
    LLAMA_RS_STATUS_EXCEPTION = -3
} llama_rs_status;

#ifdef __cplusplus

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "llama.cpp/common/common.h"

static inline char * llama_rs_dup_string(const std::string & value) {
    char * buffer = static_cast<char *>(std::malloc(value.size() + 1));
    if (!buffer) {
        return nullptr;
    }
    std::memcpy(buffer, value.data(), value.size());
    buffer[value.size()] = '\0';
    return buffer;
}

static inline llama_rs_status dup_string_array(
    const std::vector<std::string> & values,
    char *** out_items,
    size_t * out_count) {
    if (!out_items || !out_count) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }
    *out_items = nullptr;
    *out_count = 0;
    if (values.empty()) {
        return LLAMA_RS_STATUS_OK;
    }

    char ** items =
        static_cast<char **>(std::malloc(sizeof(char *) * values.size()));
    if (!items) {
        return LLAMA_RS_STATUS_ALLOCATION_FAILED;
    }
    for (size_t i = 0; i < values.size(); ++i) {
        items[i] = llama_rs_dup_string(values[i]);
        if (!items[i]) {
            for (size_t j = 0; j < i; ++j) {
                std::free(items[j]);
            }
            std::free(items);
            return LLAMA_RS_STATUS_ALLOCATION_FAILED;
        }
    }
    *out_items = items;
    *out_count = values.size();
    return LLAMA_RS_STATUS_OK;
}

static inline llama_rs_status dup_trigger_array(
    const std::vector<common_grammar_trigger> & triggers,
    struct llama_rs_grammar_trigger ** out_items,
    size_t * out_count) {
    if (!out_items || !out_count) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }
    *out_items = nullptr;
    *out_count = 0;
    if (triggers.empty()) {
        return LLAMA_RS_STATUS_OK;
    }

    auto * items = static_cast<struct llama_rs_grammar_trigger *>(
        std::malloc(sizeof(struct llama_rs_grammar_trigger) * triggers.size()));
    if (!items) {
        return LLAMA_RS_STATUS_ALLOCATION_FAILED;
    }
    for (size_t i = 0; i < triggers.size(); ++i) {
        items[i].type = static_cast<int>(triggers[i].type);
        items[i].token = triggers[i].token;
        items[i].value = llama_rs_dup_string(triggers[i].value);
        if (!items[i].value && !triggers[i].value.empty()) {
            for (size_t j = 0; j < i; ++j) {
                std::free(items[j].value);
            }
            std::free(items);
            return LLAMA_RS_STATUS_ALLOCATION_FAILED;
        }
    }
    *out_items = items;
    *out_count = triggers.size();
    return LLAMA_RS_STATUS_OK;
}

#endif
''')
print("wrote wrapper_utils.h helpers")

# --- wrapper_common.h: restore OAI result structs deleted in 0.1.147 ---
common_h = dest / "wrapper_common.h"
text = common_h.read_text()
if "struct llama_rs_chat_template_result" not in text:
    old = """struct llama_model;
struct llama_sampler;
struct llama_rs_mtp_speculative;
struct llama_vocab;

#include "wrapper_utils.h"
"""
    new = """struct llama_model;
struct llama_sampler;
struct llama_rs_mtp_speculative;
struct llama_vocab;

struct llama_rs_grammar_trigger {
    int type;
    char * value;
    llama_token token;
};

struct llama_rs_chat_template_result {
    char * prompt;
    char * grammar;
    char * parser;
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
"""
    if old not in text:
        raise SystemExit("wrapper_common.h struct insert point not found")
    text = text.replace(old, new, 1)
    print("restored llama_rs_chat_template_result in wrapper_common.h")
if "llama_rs_chat_template_result_free" not in text:
    old = "void llama_rs_string_free(char * ptr);\n"
    new = "void llama_rs_chat_template_result_free(struct llama_rs_chat_template_result * result);\nvoid llama_rs_string_free(char * ptr);\n"
    if old not in text:
        raise SystemExit("wrapper_common.h llama_rs_string_free not found")
    text = text.replace(old, new, 1)
    print("declared llama_rs_chat_template_result_free")
common_h.write_text(text)

common_cpp = dest / "wrapper_common.cpp"
text = common_cpp.read_text()
if "llama_rs_chat_template_result_free" not in text:
    old = """extern "C" void llama_rs_string_free(char * ptr) {
"""
    insert = r'''extern "C" void llama_rs_chat_template_result_free(struct llama_rs_chat_template_result * result) {
    if (!result) {
        return;
    }
    if (result->prompt) {
        std::free(result->prompt);
    }
    if (result->grammar) {
        std::free(result->grammar);
    }
    if (result->parser) {
        std::free(result->parser);
    }
    if (result->generation_prompt) {
        std::free(result->generation_prompt);
    }
    if (result->grammar_triggers) {
        for (size_t i = 0; i < result->grammar_triggers_count; ++i) {
            std::free(result->grammar_triggers[i].value);
        }
        std::free(result->grammar_triggers);
    }
    if (result->preserved_tokens) {
        for (size_t i = 0; i < result->preserved_tokens_count; ++i) {
            std::free(result->preserved_tokens[i]);
        }
        std::free(result->preserved_tokens);
    }
    if (result->additional_stops) {
        for (size_t i = 0; i < result->additional_stops_count; ++i) {
            std::free(result->additional_stops[i]);
        }
        std::free(result->additional_stops);
    }
    result->prompt = nullptr;
    result->grammar = nullptr;
    result->parser = nullptr;
    result->generation_prompt = nullptr;
    result->chat_format = 0;
    result->grammar_lazy = false;
    result->grammar_triggers = nullptr;
    result->grammar_triggers_count = 0;
    result->preserved_tokens = nullptr;
    result->preserved_tokens_count = 0;
    result->additional_stops = nullptr;
    result->additional_stops_count = 0;
}

extern "C" void llama_rs_string_free(char * ptr) {
'''
    if old not in text:
        raise SystemExit("wrapper_common.cpp llama_rs_string_free not found")
    common_cpp.write_text(text.replace(old, insert, 1))
    print("restored llama_rs_chat_template_result_free in wrapper_common.cpp")
else:
    print("wrapper_common.cpp already has result_free")

# --- wrapper_oai.cpp: 0.1.154 chat API deltas ---
oai = dest / "wrapper_oai.cpp"
text = oai.read_text()
old_think = """static bool detect_thinking_forced_open(const common_chat_params & params) {
    return params.supports_thinking
        && !params.thinking_start_tag.empty()
        && !params.thinking_end_tag.empty()
        && ends_with(params.generation_prompt, params.thinking_start_tag);
}
"""
new_think = """static bool detect_thinking_forced_open(const common_chat_params & params) {
    return params.supports_thinking
        && !params.thinking_start_tag.empty()
        && !params.thinking_end_tags.empty()
        && ends_with(params.generation_prompt, params.thinking_start_tag);
}
"""
if old_think in text:
    text = text.replace(old_think, new_think, 1)
    print("patched detect_thinking_forced_open for thinking_end_tags")
elif "thinking_end_tags" in text:
    print("detect_thinking_forced_open already uses thinking_end_tags")
else:
    raise SystemExit("detect_thinking_forced_open patch anchor not found")

helper = """
// llama.cpp moved this helper into llama-server; keep a local copy for aqd's OAI FFI.
static json common_chat_msg_diff_to_json_oaicompat(const common_chat_msg_diff & diff) {
    json delta = json::object();
    if (!diff.reasoning_content_delta.empty()) {
        delta["reasoning_content"] = diff.reasoning_content_delta;
    }
    if (!diff.content_delta.empty()) {
        delta["content"] = diff.content_delta;
    }
    if (diff.tool_call_index != std::string::npos) {
        json tool_call;
        tool_call["index"] = diff.tool_call_index;
        if (!diff.tool_call_delta.id.empty()) {
            tool_call["id"]   = diff.tool_call_delta.id;
            tool_call["type"] = "function";
        }
        if (!diff.tool_call_delta.name.empty() || !diff.tool_call_delta.arguments.empty()) {
            json function = json::object();
            if (!diff.tool_call_delta.name.empty()) {
                function["name"] = diff.tool_call_delta.name;
            }
            if (!diff.tool_call_delta.arguments.empty()) {
                function["arguments"] = diff.tool_call_delta.arguments;
            }
            tool_call["function"] = function;
        }
        delta["tool_calls"] = json::array({ tool_call });
    }
    return delta;
}

"""
if "static json common_chat_msg_diff_to_json_oaicompat" not in text:
    marker = "using json = nlohmann::ordered_json;\n"
    if marker not in text:
        raise SystemExit("wrapper_oai.cpp json using alias not found")
    text = text.replace(marker, marker + helper, 1)
    print("inlined common_chat_msg_diff_to_json_oaicompat")
else:
    print("diff-to-json helper already present")
oai.write_text(text)

# --- build.rs: compile wrapper_oai.cpp with common ---
build = dest / "build.rs"
text = build.read_text()
old_rerun = '''    println!("cargo:rerun-if-changed=wrapper_common.h");
    println!("cargo:rerun-if-changed=wrapper_common.cpp");
'''
new_rerun = '''    println!("cargo:rerun-if-changed=wrapper_common.h");
    println!("cargo:rerun-if-changed=wrapper_common.cpp");
    println!("cargo:rerun-if-changed=wrapper_oai.h");
    println!("cargo:rerun-if-changed=wrapper_oai.cpp");
'''
if 'rerun-if-changed=wrapper_oai.cpp' not in text:
    if old_rerun not in text:
        raise SystemExit("build.rs rerun-if-changed block not found")
    text = text.replace(old_rerun, new_rerun, 1)
    print("patched build.rs rerun-if-changed")
else:
    print("build.rs already reruns on wrapper_oai")

old_cc = '''        common_wrapper_build
            .cpp(true)
            .file("wrapper_common.cpp")
            .include(&llama_src)
            .include(llama_src.join("common"))
            .include(llama_src.join("include"))
            .include(llama_src.join("ggml/include"))
            .include(llama_src.join("vendor"))
            .flag_if_supported("-std=c++17")
            .pic(true);
'''
new_cc = '''        common_wrapper_build
            .cpp(true)
            .file("wrapper_common.cpp")
            .file("wrapper_oai.cpp")
            .include(&llama_src)
            .include(llama_src.join("common"))
            .include(llama_src.join("include"))
            .include(llama_src.join("ggml/include"))
            .include(llama_src.join("vendor"))
            .flag_if_supported("-std=c++17")
            .flag_if_supported("-Wno-unused-function")
            .pic(true);
'''
if '.file("wrapper_oai.cpp")' not in text:
    if old_cc not in text:
        raise SystemExit("build.rs common_wrapper_build block not found")
    text = text.replace(old_cc, new_cc, 1)
    print("patched build.rs to compile wrapper_oai.cpp")
else:
    print("build.rs already compiles wrapper_oai.cpp")

old_msvc = '''        if matches!(target_os, TargetOs::Windows(WindowsVariant::Msvc)) {
            common_wrapper_build.flag("/std:c++17");
        }
'''
new_msvc = '''        if matches!(target_os, TargetOs::Windows(WindowsVariant::Msvc)) {
            common_wrapper_build.flag("/std:c++17");
            // C4505: unreferenced local function (jinja helpers in wrapper_oai.cpp).
            common_wrapper_build.flag("/wd4505");
        }
'''
if "/wd4505" not in text:
    if old_msvc not in text:
        raise SystemExit("build.rs MSVC common_wrapper_build flags not found")
    text = text.replace(old_msvc, new_msvc, 1)
    print("patched build.rs MSVC unused-function suppress")
else:
    print("build.rs MSVC suppress already applied")
build.write_text(text)

# --- llama-graph.cpp: skip final norm when both weights are absent ---
graph = dest / "llama.cpp/src/llama-graph.cpp"
text = graph.read_text()
needle = "                 int   il) const {\n    switch (type) {"
insert = """                 int   il) const {
    // Layer-split upstream shards omit final norm weights; export pre-norm hiddens.
    if (mw == nullptr && mb == nullptr) {
        return cur;
    }
    switch (type) {"""
if needle not in text:
    if "Layer-split upstream shards omit final norm weights" in text:
        print("build_norm patch already applied")
    else:
        raise SystemExit(f"build_norm patch anchor not found in {graph}")
else:
    graph.write_text(text.replace(needle, insert, 1))
    print("applied build_norm patch")

# --- output_norm is TENSOR_NOT_REQUIRED in per-arch model files ---
import re
models_dir = dest / "llama.cpp/src/models"
count = 0
pat = re.compile(
    r'(output_norm\s*=\s*create_tensor\(tn\(LLM_TENSOR_OUTPUT_NORM[^,]*,\s*"weight"\),\s*\{[^}]+\},\s*)0(\);)'
)
for path in sorted(models_dir.glob("*.cpp")):
    src = path.read_text()
    updated, n = pat.subn(r"\1TENSOR_NOT_REQUIRED\2", src)
    if n:
        path.write_text(updated)
        count += n
print(f"applied output_norm TENSOR_NOT_REQUIRED in {count} places")

# --- aqd.layer_global_start ---
arch_h = dest / "llama.cpp/src/llama-arch.h"
text = arch_h.read_text()
old = "    LLM_KV_FULL_ATTENTION_INTERVAL,\n"
new = "    LLM_KV_FULL_ATTENTION_INTERVAL,\n    LLM_KV_AQD_LAYER_GLOBAL_START,\n"
if "LLM_KV_AQD_LAYER_GLOBAL_START" in text:
    print("llama-arch.h already has LLM_KV_AQD_LAYER_GLOBAL_START")
elif old not in text:
    raise SystemExit("llama-arch.h FULL_ATTENTION_INTERVAL not found")
else:
    arch_h.write_text(text.replace(old, new, 1))
    print("patched llama-arch.h")

arch_cpp = dest / "llama.cpp/src/llama-arch.cpp"
text = arch_cpp.read_text()
old = '    { LLM_KV_FULL_ATTENTION_INTERVAL,           "%s.full_attention_interval"           },\n'
new = (
    '    { LLM_KV_FULL_ATTENTION_INTERVAL,           "%s.full_attention_interval"           },\n'
    '    { LLM_KV_AQD_LAYER_GLOBAL_START,            "aqd.layer_global_start"               },\n'
)
if "aqd.layer_global_start" in text:
    print("llama-arch.cpp already has aqd.layer_global_start")
elif old not in text:
    raise SystemExit("llama-arch.cpp FULL_ATTENTION_INTERVAL mapping not found")
else:
    arch_cpp.write_text(text.replace(old, new, 1))
    print("patched llama-arch.cpp")

hybrid_old = """        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
"""
hybrid_new = """        uint32_t layer_global_start = 0;
        const bool has_layer_offset = ml.get_key(LLM_KV_AQD_LAYER_GLOBAL_START, layer_global_start, false);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            const uint32_t layer = has_layer_offset ? layer_global_start + i : i;
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((layer + 1) % full_attn_interval != 0);
        }
"""
for rel in ("llama.cpp/src/models/qwen35.cpp", "llama.cpp/src/models/qwen35moe.cpp", "llama.cpp/src/models/qwen3next.cpp", "llama.cpp/src/models/qwen4exp.cpp"):
    path = dest / rel
    if not path.exists():
        print(f"skip {rel} (not in this llama.cpp pin)")
        continue
    src = path.read_text()
    if "LLM_KV_AQD_LAYER_GLOBAL_START" in src:
        print(f"{rel} already reads aqd.layer_global_start")
        continue
    if hybrid_old not in src:
        raise SystemExit(f"hybrid recurrent-layer loop not found in {rel}")
    path.write_text(src.replace(hybrid_old, hybrid_new, 1))
    print(f"patched {rel} for aqd.layer_global_start")

qwen4 = dest / "llama.cpp/src/models/qwen4exp.cpp"
if qwen4.exists():
    src = qwen4.read_text()
    if "hc_init_from_residual" in src:
        print("qwen4exp.cpp already has HC residual handoff")
    else:
        old_embd = "    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;\n"
        if old_embd in src:
            print("qwen4exp.cpp still assigns n_embd_out = hc*n_embd at hparams load; re-apply the aqd HC handoff")
        else:
            print("skip qwen4exp n_embd_out patch (assignment not found)")
PY

echo "Vendoring llama-cpp-2 $BIND_VERSION from $BIND_SRC"
rsync -a --delete --exclude Cargo.lock "$BIND_SRC/" "$BIND_DEST/"
cp "$OAI_BIND_SRC/src/openai.rs" "$BIND_DEST/src/openai.rs"

python3 - "$BIND_DEST" "$OAI_BIND_SRC" <<'PY'
from pathlib import Path
import sys

dest = Path(sys.argv[1])
oai_src = Path(sys.argv[2])

lib_rs = dest / "src/lib.rs"
text = lib_rs.read_text()
old = """pub mod sampling;
#[cfg(feature = "common")]
pub mod speculative;
"""
new = """#[cfg(feature = "common")]
pub mod openai;
pub mod sampling;
#[cfg(feature = "common")]
pub mod speculative;
"""
if "pub mod openai;" in text:
    print("lib.rs already exports openai")
elif old not in text:
    raise SystemExit("lib.rs openai insert point not found")
else:
    text = text.replace(old, new, 1)
    print("patched lib.rs openai module")

old_err = """    /// llama.cpp returned an error code.
    #[error("ffi error {0}")]
    FfiError(i32),
}

/// Failed to accept a token in a sampler.
"""
new_err = """    /// llama.cpp returned an error code.
    #[error("ffi error {0}")]
    FfiError(i32),
    /// invalid grammar trigger data returned by llama.cpp.
    #[error("invalid grammar trigger data")]
    InvalidGrammarTriggerType,
}

/// Failed to parse a chat response.
#[derive(Debug, thiserror::Error)]
pub enum ChatParseError {
    /// the string contained a null byte and thus could not be converted to a c string.
    #[error("{0}")]
    NulError(#[from] NulError),
    /// the string could not be converted to utf8.
    #[error("{0}")]
    Utf8Error(#[from] FromUtf8Error),
    /// llama.cpp returned a null pointer for the parse result.
    #[error("null result from llama.cpp")]
    NullResult,
    /// llama.cpp returned an error code.
    #[error("ffi error {0}")]
    FfiError(i32),
}

/// Failed to accept a token in a sampler.
"""
if "pub enum ChatParseError" in text:
    print("lib.rs already has ChatParseError")
elif old_err not in text:
    raise SystemExit("ApplyChatTemplateError block not found in lib.rs")
else:
    text = text.replace(old_err, new_err, 1)
    print("restored ChatParseError + InvalidGrammarTriggerType")
lib_rs.write_text(text)

openai = dest / "src/openai.rs"
otext = openai.read_text()
otext = otext.replace(
    "//! OpenAI-compatible utility methods.\n",
    "//! OpenAI-compatible utility methods restored from llama-cpp-2 0.1.146.\n",
    1,
)
openai.write_text(otext)

model_rs = dest / "src/model.rs"
mtext = model_rs.read_text()
old_import = """use crate::{
    ApplyChatTemplateError, ChatTemplateError, LlamaContextLoadError, LlamaLoraAdapterInitError,
    LlamaModelLoadError, MetaValError, NewLlamaChatMessageError, StringToTokenError,
    TokenToStringError,
};
"""
new_import = """use crate::{
    ApplyChatTemplateError, ChatParseError, ChatTemplateError, LlamaContextLoadError,
    LlamaLoraAdapterInitError, LlamaModelLoadError, MetaValError, NewLlamaChatMessageError,
    StringToTokenError, TokenToStringError,
};
"""
if "ChatParseError" not in mtext:
    if old_import not in mtext:
        raise SystemExit("model.rs import block not found")
    mtext = mtext.replace(old_import, new_import, 1)

if "pub mod oaicompat;" not in mtext:
    mtext = mtext.replace(
        "pub mod params;\n",
        "pub mod params;\n#[cfg(feature = \"common\")]\nmod oaicompat;\n#[cfg(feature = \"common\")]\npub use oaicompat::{ChatTemplateResult, GrammarTrigger, GrammarTriggerType};\n",
        1,
    )
    print("wired model::oaicompat re-exports")
model_rs.write_text(mtext)

# Extract ChatTemplateResult types + OAI methods from 0.1.146 model.rs
src = (oai_src / "src/model.rs").read_text()
start = src.index("/// Grammar trigger kinds used for lazy grammar sampling.")
end = src.index("/// The Rope type that's used within the model.")
types = src[start:end].rstrip() + "\n"
meth_start = src.index("    /// Apply the models chat template to some messages and return an optional tool grammar.")
meth_end = src.index("impl ChatTemplateResult {")
# methods live on LlamaModel until the impl closes, then ChatTemplateResult impl
rest = src[meth_start:]
# LlamaModel methods end at the closing of impl LlamaModel, which is followed by impl ChatTemplateResult
idx = rest.index("impl ChatTemplateResult {")
llama_methods = rest[:idx].rstrip()
# Strip the closing brace of the original `impl LlamaModel`.
if llama_methods.endswith("}"):
    llama_methods = llama_methods[: llama_methods.rfind("}")].rstrip()
# ChatTemplateResult impl through extract_meta_string
cta_end = rest.index("/// Generic helper function for extracting string values from the C API")
cta = rest[idx:cta_end].rstrip() + "\n"

oaicompat = dest / "src/model/oaicompat.rs"
oaicompat.write_text(f'''//! OpenAI-compatible chat template + response parsing restored from llama-cpp-2 0.1.146.
#![cfg(feature = "common")]

use std::ffi::{{c_char, CStr, CString}};
use std::ptr::{{self, NonNull}};
use std::slice;

use crate::model::{{LlamaChatMessage, LlamaChatTemplate, LlamaModel}};
use crate::openai::{{ChatParseStateOaicompat, OpenAIChatTemplateParams}};
use crate::token::LlamaToken;
use crate::{{
    status_is_ok, ApplyChatTemplateError, ChatParseError,
}};

{types}

impl LlamaModel {{
{llama_methods}
}}

{cta}
''')
print(f"wrote {oaicompat}")
PY

echo "Patched llama-cpp-sys-2 at $SYS_DEST"
echo "Patched llama-cpp-2 at $BIND_DEST"
