#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct qsacap_state {
    llama_model *   model   = nullptr;
    llama_context * ctx     = nullptr;
    int             n_batch = 512;

    // Current capture pointers & slice state
    int             cur_offset = 0;
    int             cur_ntok   = 0;
    int             total_ntok = 0;
    ggml_fp16_t *   out_hidden = nullptr; // [16, total_ntok, 5120]
    ggml_fp16_t *   out_q      = nullptr; // [16, total_ntok, 24, 256]
    ggml_fp16_t *   out_k      = nullptr; // [16, total_ntok, 4, 256]
    std::vector<float> tmp_f32;
};

static int parse_qsa_layer_slot(const char * name, const char * prefix) {
    const size_t plen = strlen(prefix);
    if (strncmp(name, prefix, plen) != 0) {
        return -1;
    }
    char * endp = nullptr;
    long il = strtol(name + plen, &endp, 10);
    if (endp == name + plen || *endp != '\0') {
        return -1;
    }
    if (il < 0 || il >= 64 || ((il + 1) % 4) != 0) {
        return -1;
    }
    return (int) ((il + 1) / 4 - 1); // 0..15 for il = 3, 7, ..., 63
}

static bool qsacap_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (qsacap_state *) user_data;
    if (!st || !st->out_hidden) {
        return false;
    }

    int slot = -1;
    int kind = -1; // 0 = attn_norm, 1 = Qcur (post-RoPE), 2 = Kcur (post-RoPE)

    if ((slot = parse_qsa_layer_slot(t->name, "attn_norm-")) >= 0) {
        if (t->type == GGML_TYPE_F32 && t->ne[0] == 5120) {
            kind = 0;
        }
    } else if ((slot = parse_qsa_layer_slot(t->name, "Qcur-")) >= 0) {
        if (t->op == GGML_OP_ROPE && t->type == GGML_TYPE_F32 && t->ne[0] == 256 && t->ne[1] == 24) {
            kind = 1;
        }
    } else if ((slot = parse_qsa_layer_slot(t->name, "k_cache_in-")) >= 0 ||
               (slot = parse_qsa_layer_slot(t->name, "Kcur-")) >= 0) {
        if (t->op == GGML_OP_ROPE && t->type == GGML_TYPE_F32 && t->ne[0] == 256 && t->ne[1] == 4) {
            kind = 2;
        }
    }

    if (kind < 0) {
        return false;
    }
    if (ask) {
        return true;
    }

    const int64_t n_elems = ggml_nelements(t);
    const size_t  n_bytes = ggml_nbytes(t);
    GGML_ASSERT(ggml_is_contiguous(t));
    GGML_ASSERT((int64_t) n_bytes == n_elems * (int64_t) sizeof(float));

    const float * src_ptr = nullptr;
    if (ggml_backend_buffer_is_host(t->buffer)) {
        src_ptr = (const float *) t->data;
    } else {
        if ((int64_t) st->tmp_f32.size() < n_elems) {
            st->tmp_f32.resize(n_elems);
        }
        ggml_backend_tensor_get(t, st->tmp_f32.data(), 0, n_bytes);
        src_ptr = st->tmp_f32.data();
    }

    const int64_t T = st->total_ntok;
    const int64_t off = st->cur_offset;

    if (kind == 0) {
        GGML_ASSERT(t->ne[1] == st->cur_ntok);
        ggml_fp16_t * dst = st->out_hidden + ((int64_t) slot * T + off) * 5120;
        ggml_fp32_to_fp16_row(src_ptr, dst, n_elems);
    } else if (kind == 1) {
        GGML_ASSERT(t->ne[2] == st->cur_ntok);
        ggml_fp16_t * dst = st->out_q + ((int64_t) slot * T + off) * (24 * 256);
        ggml_fp32_to_fp16_row(src_ptr, dst, n_elems);
    } else if (kind == 2) {
        GGML_ASSERT(t->ne[2] == st->cur_ntok);
        ggml_fp16_t * dst = st->out_k + ((int64_t) slot * T + off) * (4 * 256);
        ggml_fp32_to_fp16_row(src_ptr, dst, n_elems);
    }
    return true;
}

extern "C" {

void * qsacap_init(const char * model_path, int n_ctx, int n_batch, int n_gpu_layers, int n_threads) {
#ifdef _WIN32
    _putenv_s("LLAMA_QSA_DENSE", "1");
#else
    setenv("LLAMA_QSA_DENSE", "1", 1);
#endif
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "[qsacap] failed to load model: %s\n", model_path);
        return nullptr;
    }

    auto * st = new qsacap_state();
    st->model   = model;
    st->n_batch = n_batch;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx             = n_ctx;
    cparams.n_batch           = n_batch;
    cparams.n_ubatch          = n_batch;
    cparams.n_threads         = n_threads;
    cparams.n_threads_batch   = n_threads;
    cparams.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.cb_eval           = qsacap_cb_eval;
    cparams.cb_eval_user_data = st;

    st->ctx = llama_init_from_model(model, cparams);
    if (!st->ctx) {
        fprintf(stderr, "[qsacap] failed to create context\n");
        llama_model_free(model);
        delete st;
        return nullptr;
    }
    return st;
}

int qsacap_tokenize(void * handle, const char * text, int text_len, int32_t * out_tokens, int max_tokens, int add_special) {
    auto * st = (qsacap_state *) handle;
    const llama_vocab * vocab = llama_model_get_vocab(st->model);
    return llama_tokenize(vocab, text, text_len, out_tokens, max_tokens, add_special != 0, true);
}

int qsacap_capture(void * handle, const int32_t * tokens, int n_tokens,
                   uint16_t * out_hidden_f16, uint16_t * out_q_f16, uint16_t * out_k_f16) {
    auto * st = (qsacap_state *) handle;
    llama_memory_clear(llama_get_memory(st->ctx), true);

    st->total_ntok = n_tokens;
    st->out_hidden = (ggml_fp16_t *) out_hidden_f16;
    st->out_q      = (ggml_fp16_t *) out_q_f16;
    st->out_k      = (ggml_fp16_t *) out_k_f16;

    std::vector<int32_t> tok_buf(st->n_batch);
    for (int off = 0; off < n_tokens; off += st->n_batch) {
        const int cur = std::min(st->n_batch, n_tokens - off);
        memcpy(tok_buf.data(), tokens + off, cur * sizeof(int32_t));
        st->cur_offset = off;
        st->cur_ntok   = cur;

        llama_batch batch = llama_batch_get_one(tok_buf.data(), cur);
        int rc = llama_decode(st->ctx, batch);
        if (rc != 0) {
            fprintf(stderr, "[qsacap] llama_decode failed at off=%d cur=%d rc=%d\n", off, cur, rc);
            st->out_hidden = nullptr;
            return rc;
        }
    }

    st->out_hidden = nullptr;
    st->out_q      = nullptr;
    st->out_k      = nullptr;
    return 0;
}

void qsacap_free(void * handle) {
    auto * st = (qsacap_state *) handle;
    if (!st) return;
    if (st->ctx)   llama_free(st->ctx);
    if (st->model) llama_model_free(st->model);
    delete st;
}

} // extern "C"
