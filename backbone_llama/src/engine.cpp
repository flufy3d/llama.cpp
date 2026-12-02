#include "engine.hpp"
#include "kernels.cuh"

#include "llama-ext.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>

namespace backbone_llama {

namespace {

constexpr int64_t V_CHUNK      = 4096;
constexpr int64_t SCORE_CHUNK  = 64;

void cuda_check(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void cublas_check(cublasStatus_t st, const char * what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": cublas status " + std::to_string((int) st));
    }
}

cudaStream_t as_stream(uint64_t p) {
    return (cudaStream_t) (uintptr_t) p;
}

template <typename T>
T * as_ptr(uint64_t p) {
    return (T *) (uintptr_t) p;
}

struct ScopeExit {
    std::function<void()> fn;
    ~ScopeExit() {
        if (fn) {
            fn();
        }
    }
};

// SHA-256, used to fingerprint the vocab
struct Sha256 {
    uint32_t h[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    uint8_t  buf[64];
    size_t   n_buf = 0;
    uint64_t n_bits = 0;

    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void block(const uint8_t * p) {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t) p[4*i] << 24 | (uint32_t) p[4*i + 1] << 16 | (uint32_t) p[4*i + 2] << 8 | (uint32_t) p[4*i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            const uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const void * data, size_t n) {
        const uint8_t * p = (const uint8_t *) data;
        n_bits += (uint64_t) n * 8;
        while (n > 0) {
            const size_t take = std::min(n, 64 - n_buf);
            memcpy(buf + n_buf, p, take);
            n_buf += take;
            p += take;
            n -= take;
            if (n_buf == 64) {
                block(buf);
                n_buf = 0;
            }
        }
    }

    std::string hex() {
        const uint64_t bits = n_bits;
        const uint8_t pad = 0x80;
        update(&pad, 1);
        const uint8_t zero = 0;
        while (n_buf != 56) {
            update(&zero, 1);
        }
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) {
            len[i] = (uint8_t) (bits >> (56 - 8*i));
        }
        update(len, 8);
        static const char * digits = "0123456789abcdef";
        std::string out;
        for (uint32_t v : h) {
            for (int i = 28; i >= 0; i -= 4) {
                out.push_back(digits[(v >> i) & 0xF]);
            }
        }
        return out;
    }
};

bool gguf_scalar_int(const gguf_context * g, int64_t id, int64_t & out) {
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_UINT8:  out = gguf_get_val_u8 (g, id); return true;
        case GGUF_TYPE_INT8:   out = gguf_get_val_i8 (g, id); return true;
        case GGUF_TYPE_UINT16: out = gguf_get_val_u16(g, id); return true;
        case GGUF_TYPE_INT16:  out = gguf_get_val_i16(g, id); return true;
        case GGUF_TYPE_UINT32: out = gguf_get_val_u32(g, id); return true;
        case GGUF_TYPE_INT32:  out = gguf_get_val_i32(g, id); return true;
        case GGUF_TYPE_UINT64: out = (int64_t) gguf_get_val_u64(g, id); return true;
        case GGUF_TYPE_INT64:  out = gguf_get_val_i64(g, id); return true;
        case GGUF_TYPE_BOOL:   out = gguf_get_val_bool(g, id) ? 1 : 0; return true;
        default: return false;
    }
}

bool gguf_arr_numeric(const gguf_context * g, int64_t id, std::vector<int64_t> * ints, std::vector<double> * reals) {
    const gguf_type t = gguf_get_arr_type(g, id);
    const size_t n = gguf_get_arr_n(g, id);
    const void * data = n > 0 ? gguf_get_arr_data(g, id) : nullptr;
    auto put = [&](auto * p, bool is_real) {
        for (size_t i = 0; i < n; ++i) {
            if (is_real) {
                if (reals) reals->push_back((double) p[i]);
            } else {
                if (ints) ints->push_back((int64_t) p[i]);
            }
        }
    };
    switch (t) {
        case GGUF_TYPE_UINT8:   put((const uint8_t  *) data, false); return true;
        case GGUF_TYPE_INT8:    put((const int8_t   *) data, false); return true;
        case GGUF_TYPE_UINT16:  put((const uint16_t *) data, false); return true;
        case GGUF_TYPE_INT16:   put((const int16_t  *) data, false); return true;
        case GGUF_TYPE_UINT32:  put((const uint32_t *) data, false); return true;
        case GGUF_TYPE_INT32:   put((const int32_t  *) data, false); return true;
        case GGUF_TYPE_UINT64:  put((const uint64_t *) data, false); return true;
        case GGUF_TYPE_INT64:   put((const int64_t  *) data, false); return true;
        case GGUF_TYPE_BOOL:    put((const int8_t   *) data, false); return true;
        case GGUF_TYPE_FLOAT32: put((const float    *) data, true);  return true;
        case GGUF_TYPE_FLOAT64: put((const double   *) data, true);  return true;
        default: return false;
    }
}

std::vector<std::string> gguf_arr_str(const gguf_context * g, int64_t id) {
    std::vector<std::string> out;
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, id) != GGUF_TYPE_STRING) {
        return out;
    }
    const size_t n = gguf_get_arr_n(g, id);
    for (size_t i = 0; i < n; ++i) {
        out.emplace_back(gguf_get_arr_str(g, id, i));
    }
    return out;
}

bool name_is_layer(const char * name, const char * prefix, int & il) {
    const size_t n = strlen(prefix);
    if (strncmp(name, prefix, n) != 0) {
        return false;
    }
    char * end = nullptr;
    const long v = strtol(name + n, &end, 10);
    if (end == name + n || *end != '\0') {
        return false;
    }
    il = (int) v;
    return true;
}

bool starts_with(const char * s, const char * p) {
    return strncmp(s, p, strlen(p)) == 0;
}

// the KV cache reports per-stream views: map them to their named base tensors, without duplicates
std::vector<const ggml_tensor *> base_tensors(const std::vector<ggml_tensor *> & tensors) {
    std::set<const ggml_tensor *> seen;
    std::vector<const ggml_tensor *> out;
    for (const ggml_tensor * t : tensors) {
        const ggml_tensor * b = t->view_src ? t->view_src : t;
        if (seen.insert(b).second) {
            out.push_back(b);
        }
    }
    return out;
}

// splits memory tensors into attention KV bytes and recurrent state bytes
void sum_cache_bytes(const std::vector<ggml_tensor *> & tensors, size_t & kv, size_t & recurrent) {
    kv        = 0;
    recurrent = 0;
    for (const ggml_tensor * t : base_tensors(tensors)) {
        const char * n = t->name;
        if (starts_with(n, "cache_r_") || starts_with(n, "cache_s_") || starts_with(n, "cache_sp") || starts_with(n, "cache_ple_r_")) {
            recurrent += ggml_nbytes(t);
        } else if (starts_with(n, "cache_")) {
            kv += ggml_nbytes(t);
        }
    }
}

ggml_backend_buffer_t tensor_buffer(const ggml_tensor * t) {
    return t->view_src ? t->view_src->buffer : t->buffer;
}

bool tensor_on_host(const ggml_tensor * t) {
    ggml_backend_buffer_t b = tensor_buffer(t);
    return b == nullptr || ggml_backend_buffer_is_host(b);
}

std::once_flag g_backend_once;

// reads typed values from a state blob
struct BlobReader {
    const uint8_t * p;
    size_t n;
    size_t off = 0;

    template <typename T>
    T get() {
        T v;
        need(sizeof(T));
        memcpy(&v, p + off, sizeof(T));
        off += sizeof(T);
        return v;
    }

    const uint8_t * take(size_t k) {
        need(k);
        const uint8_t * r = p + off;
        off += k;
        return r;
    }

    void need(size_t k) const {
        if (off + k > n) {
            throw std::runtime_error("unexpected recurrent state layout: blob is too short");
        }
    }
};

void check_blob_seq(int32_t blob_seq, int seq_id) {
    if (blob_seq != seq_id) {
        throw std::runtime_error("unexpected seq_id " + std::to_string(blob_seq) + " in state blob, expected " + std::to_string(seq_id));
    }
}

template <typename T>
void blob_put(std::vector<uint8_t> & b, const T & v) {
    const size_t o = b.size();
    b.resize(o + sizeof(T));
    memcpy(b.data() + o, &v, sizeof(T));
}

} // namespace

void * DevBuf::get(size_t n) {
    if (n <= bytes && ptr) {
        return ptr;
    }
    release();
    // cudaFree waits for the pending work that may still use the old buffer
    cuda_check(cudaMalloc(&ptr, n), "cudaMalloc scratch");
    bytes = n;
    return ptr;
}

void DevBuf::release() {
    if (ptr) {
        cudaFree(ptr);
    }
    ptr   = nullptr;
    bytes = 0;
}

BonsaiEngine::BonsaiEngine(const std::string & gguf_path, uint32_t n_ctx, uint32_t n_batch, uint32_t n_seq_max,
                           int n_gpu_layers, bool flash_attn, uint32_t n_ubatch, int device_) {
    if (n_seq_max == 0 || n_batch == 0 || n_ubatch == 0 || n_ctx == 0) {
        throw std::invalid_argument("n_ctx, n_batch, n_ubatch and n_seq_max must be > 0");
    }
    if (n_ubatch > n_batch) {
        throw std::invalid_argument("n_ubatch must be <= n_batch");
    }
    user_n_ctx     = n_ctx;
    user_n_batch   = n_batch;
    user_n_seq_max = n_seq_max;
    user_n_ubatch  = n_ubatch;
    scratch_seq_id = (int) n_seq_max;
    device         = device_;

    std::call_once(g_backend_once, [] { llama_backend_init(); });

    cuda_check(cudaSetDevice(device), "cudaSetDevice");

    try {
        read_gguf_metadata(gguf_path);

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = n_gpu_layers;
        mp.main_gpu     = device;
        mp.split_mode   = LLAMA_SPLIT_MODE_LAYER;
        model = llama_model_load_from_file(gguf_path.c_str(), mp);
        if (!model) {
            throw std::runtime_error("failed to load model: " + gguf_path);
        }
        vocab   = llama_model_get_vocab(model);
        n_embd  = llama_model_n_embd(model);
        n_layer = llama_model_n_layer(model);
        n_vocab = llama_vocab_n_tokens(vocab);
        eos_token_id = llama_vocab_eos(vocab);
        bos_token_id = llama_vocab_bos(vocab);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx             = std::max<uint32_t>(n_ctx * n_seq_max, std::max<uint32_t>(n_batch, n_ubatch));
        cp.n_batch           = n_batch;
        cp.n_ubatch          = n_ubatch;
        cp.n_seq_max         = n_seq_max + 1;
        cp.kv_unified        = true;
        cp.flash_attn_type   = flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.cb_eval           = &BonsaiEngine::eval_cb;
        cp.cb_eval_user_data = this;
        cp.no_perf           = false;
        cp.n_rs_seq          = 0;
        cp.embeddings        = false;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            throw std::runtime_error("failed to create llama_context");
        }

        for (size_t i = 0; ; ++i) {
            ggml_backend_t be = llama_context_get_backend(ctx, i);
            if (!be) {
                break;
            }
            if (ggml_backend_is_cuda(be)) {
                llama_stream = (cudaStream_t) ggml_backend_cuda_get_stream(be);
                break;
            }
        }
        if (!llama_stream) {
            throw std::runtime_error("no CUDA backend in llama_context");
        }

        batch = llama_batch_ext_init(ctx);
        cublas_check(cublasCreate(&cublas), "cublasCreate");
        cublas_check(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
        cuda_check(cudaEventCreateWithFlags(&scratch_ev, cudaEventDisableTiming), "cudaEventCreate");

        bind_weights();
        init_memory_layout();
    } catch (...) {
        close();
        throw;
    }
}

BonsaiEngine::~BonsaiEngine() {
    close();
}

void BonsaiEngine::close() {
    if (llama_stream) {
        cudaStreamSynchronize(llama_stream);
    }
    for (DevBuf * b : { &buf_w_chunk, &buf_x_rot, &buf_grad, &buf_logits, &buf_norm_keep, &buf_row_dst, &buf_keep_dst, &buf_ids, &buf_targets, &buf_stage }) {
        b->release();
    }
    if (emb_w.owned && emb_w.owned != lm_w.owned) {
        cudaFree(emb_w.owned);
    }
    if (lm_w.owned) {
        cudaFree(lm_w.owned);
    }
    emb_w = WeightRef();
    lm_w  = WeightRef();
    if (d_signs_embd) {
        cudaFree(d_signs_embd);
        d_signs_embd = nullptr;
    }
    if (scratch_ev) {
        cudaEventDestroy(scratch_ev);
        scratch_ev = nullptr;
    }
    if (cublas) {
        cublasDestroy(cublas);
        cublas = nullptr;
    }
    if (batch) {
        llama_batch_ext_free(batch);
        batch = nullptr;
    }
    if (ctx) {
        llama_free(ctx);
        ctx = nullptr;
    }
    if (model) {
        llama_model_free(model);
        model = nullptr;
    }
    llama_stream  = nullptr;
    vocab         = nullptr;
    tok_embd_t    = nullptr;
    output_norm_t = nullptr;
}

void BonsaiEngine::check_open() const {
    if (!ctx) {
        throw std::runtime_error("BonsaiEngine is closed");
    }
}

void BonsaiEngine::check_user_seq(int seq_id) const {
    if (seq_id < 0 || seq_id >= (int) user_n_seq_max) {
        throw std::invalid_argument("seq_id " + std::to_string(seq_id) + " outside [0, " + std::to_string(user_n_seq_max) + ")");
    }
}

void BonsaiEngine::read_gguf_metadata(const std::string & path) {
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) {
        throw std::runtime_error("failed to read GGUF header: " + path);
    }
    ScopeExit free_g { [g] { gguf_free(g); } };

    const int64_t n_kv = gguf_get_n_kv(g);
    for (int64_t i = 0; i < n_kv; ++i) {
        const std::string key = gguf_get_key(g, i);
        const gguf_type t = gguf_get_kv_type(g, i);
        int64_t iv = 0;
        if (t == GGUF_TYPE_STRING) {
            metadata.emplace_back(key, std::string(gguf_get_val_str(g, i)));
        } else if (t == GGUF_TYPE_BOOL) {
            metadata.emplace_back(key, gguf_get_val_bool(g, i));
        } else if (t == GGUF_TYPE_FLOAT32) {
            metadata.emplace_back(key, (double) gguf_get_val_f32(g, i));
        } else if (t == GGUF_TYPE_FLOAT64) {
            metadata.emplace_back(key, gguf_get_val_f64(g, i));
        } else if (gguf_scalar_int(g, i, iv)) {
            metadata.emplace_back(key, iv);
        } else if (t == GGUF_TYPE_ARRAY) {
            const size_t n = gguf_get_arr_n(g, i);
            // large arrays (vocab, merges, sign values) are summarized by their length
            if (n > 64) {
                metadata.emplace_back(key + ".count", (int64_t) n);
                continue;
            }
            if (gguf_get_arr_type(g, i) == GGUF_TYPE_STRING) {
                metadata.emplace_back(key, gguf_arr_str(g, i));
            } else {
                std::vector<int64_t> ints;
                std::vector<double>  reals;
                if (gguf_arr_numeric(g, i, &ints, &reals)) {
                    if (!reals.empty()) {
                        metadata.emplace_back(key, reals);
                    } else {
                        metadata.emplace_back(key, ints);
                    }
                }
            }
        }
    }

    // vocab fingerprint: sha256 over each token string followed by a 0 byte
    {
        const int64_t id = gguf_find_key(g, "tokenizer.ggml.tokens");
        if (id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, id) == GGUF_TYPE_STRING) {
            Sha256 sha;
            const size_t n = gguf_get_arr_n(g, id);
            const uint8_t zero = 0;
            for (size_t k = 0; k < n; ++k) {
                const char * s = gguf_get_arr_str(g, id, k);
                sha.update(s, strlen(s));
                sha.update(&zero, 1);
            }
            metadata.emplace_back("tokenizer.ggml.tokens.sha256", sha.hex());
        }
    }

    for (const char * name : { "output.weight", "token_embd.weight" }) {
        const int64_t tid = gguf_find_tensor(g, name);
        const std::string key = std::string("tensor_type.") + name;
        metadata.emplace_back(key, std::string(tid >= 0 ? ggml_type_name(gguf_get_tensor_type(g, tid)) : "absent"));
    }

    {
        const int64_t id = gguf_find_key(g, "tokenizer.ggml.padding_token_id");
        int64_t v = -1;
        if (id >= 0 && gguf_scalar_int(g, id, v)) {
            pad_token_id = (int32_t) v;
        }
    }

    std::string arch;
    {
        const int64_t id = gguf_find_key(g, "general.architecture");
        if (id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_STRING) {
            arch = gguf_get_val_str(g, id);
        }
    }
    auto get_int = [&](const std::string & key, int64_t def) {
        const int64_t id = gguf_find_key(g, key.c_str());
        int64_t v = def;
        if (id >= 0 && !gguf_scalar_int(g, id, v)) {
            v = def;
        }
        return v;
    };
    {
        const int64_t id = gguf_find_key(g, (arch + ".attention.layer_norm_rms_epsilon").c_str());
        if (id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_FLOAT32) {
            norm_eps = gguf_get_val_f32(g, id);
        }
    }
    const int64_t gguf_n_embd = get_int(arch + ".embedding_length", 0);

    // prism.hadamard
    const int64_t vid = gguf_find_key(g, "prism.hadamard.version");
    if (vid >= 0) {
        HadamardInfo & h = hadamard;
        h.present     = true;
        h.version     = (uint32_t) get_int("prism.hadamard.version", 0);
        h.tied_output = get_int("prism.hadamard.tied_output", 0) != 0;
        h.block_size  = (uint32_t) get_int("prism.hadamard.block_size", 0);
        {
            const int64_t id = gguf_find_key(g, "prism.hadamard.sign_mode");
            if (id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_STRING) {
                h.sign_mode = gguf_get_val_str(g, id);
            }
        }
        h.weight_names         = gguf_arr_str(g, gguf_find_key(g, "prism.hadamard.weight_names"));
        h.inverse_weight_names = gguf_arr_str(g, gguf_find_key(g, "prism.hadamard.inverse_weight_names"));

        auto has = [](const std::vector<std::string> & v, const char * s) {
            return std::find(v.begin(), v.end(), s) != v.end();
        };
        h.lm_head_has_hadamard      = h.tied_output || has(h.weight_names, "output.weight");
        h.tok_embd_has_inv_hadamard = has(h.inverse_weight_names, "token_embd.weight");

        if (h.sign_mode == "explicit") {
            std::vector<int64_t> widths;
            std::vector<int64_t> values;
            const int64_t wid  = gguf_find_key(g, "prism.hadamard.sign_widths");
            const int64_t svid = gguf_find_key(g, "prism.hadamard.sign_values");
            if (wid >= 0) {
                gguf_arr_numeric(g, wid, &widths, nullptr);
            }
            if (svid >= 0) {
                gguf_arr_numeric(g, svid, &values, nullptr);
            }
            h.sign_widths = widths;
            size_t off = 0;
            for (int64_t w : widths) {
                if (w == gguf_n_embd && off + (size_t) w <= values.size()) {
                    std::vector<float> s(values.begin() + off, values.begin() + off + w);
                    cuda_check(cudaMalloc(&d_signs_embd, s.size() * sizeof(float)), "cudaMalloc signs");
                    cuda_check(cudaMemcpy(d_signs_embd, s.data(), s.size() * sizeof(float), cudaMemcpyHostToDevice), "upload signs");
                    h.has_signs_embd = true;
                }
                off += (size_t) w;
            }
            if ((h.lm_head_has_hadamard || h.tok_embd_has_inv_hadamard) && !h.has_signs_embd) {
                throw std::runtime_error("prism.hadamard: explicit sign_mode without a sign vector of width n_embd");
            }
        }
        if (h.block_size == 0 || (h.block_size & (h.block_size - 1)) != 0 || h.block_size > 4096) {
            throw std::runtime_error("prism.hadamard: unsupported block_size " + std::to_string(h.block_size));
        }
        if (gguf_n_embd % h.block_size != 0) {
            throw std::runtime_error("prism.hadamard: block_size does not divide n_embd");
        }
    }

    const int64_t d_conv    = get_int(arch + ".ssm.conv_kernel", 0);
    const int64_t d_state   = get_int(arch + ".ssm.state_size", 0);
    const int64_t d_inner   = get_int(arch + ".ssm.inner_size", 0);
    const int64_t n_v_heads = get_int(arch + ".ssm.time_step_rank", 0);
    metadata.emplace_back("backbone.ssm.d_conv",    d_conv);
    metadata.emplace_back("backbone.ssm.d_state",   d_state);
    metadata.emplace_back("backbone.ssm.d_inner",   d_inner);
    metadata.emplace_back("backbone.ssm.n_v_heads", n_v_heads);
}

void BonsaiEngine::bind_weights() {
    tok_embd_t    = llama_model_get_tensor(model, "token_embd.weight");
    output_norm_t = llama_model_get_tensor(model, "output_norm.weight");
    const ggml_tensor * out_t = llama_model_get_tensor(model, "output.weight");

    if (!tok_embd_t) {
        throw std::runtime_error("model has no token_embd.weight");
    }
    if (!output_norm_t || output_norm_t->type != GGML_TYPE_F32 || output_norm_t->ne[0] != n_embd) {
        throw std::runtime_error("model has no f32 output_norm.weight of size n_embd");
    }

    auto make_ref = [&](const ggml_tensor * t) {
        if (!bb_type_supported(t->type)) {
            throw std::runtime_error(std::string("unsupported weight type for ") + t->name + ": " + ggml_type_name(t->type));
        }
        if (t->ne[0] != n_embd || !ggml_is_contiguous(t)) {
            throw std::runtime_error(std::string("unexpected layout for ") + t->name);
        }
        WeightRef r;
        r.data       = t->data;
        r.type       = t->type;
        r.row_stride = t->nb[1];
        r.K          = t->ne[0];
        r.rows       = t->ne[1];
        return r;
    };

    lm_shares_emb       = out_t == nullptr;
    const ggml_tensor * lm_t = out_t ? out_t : tok_embd_t;
    lm_head_weight_name = lm_t->name;
    lm_head_weight_type = ggml_type_name(lm_t->type);
    tok_embd_weight_type = ggml_type_name(tok_embd_t->type);

    lm_w = make_ref(lm_t);
    if (tensor_on_host(lm_t)) {
        const size_t nbytes = ggml_nbytes(lm_t);
        cuda_check(cudaMalloc(&lm_w.owned, nbytes), "cudaMalloc lm_head copy");
        cuda_check(cudaMemcpy(lm_w.owned, lm_t->data, nbytes, cudaMemcpyHostToDevice), "upload lm_head");
        lm_w.data = lm_w.owned;
    }
    emb_w = make_ref(tok_embd_t);
    if (lm_shares_emb) {
        emb_w = lm_w;
    }
    if (lm_w.rows < n_vocab) {
        throw std::runtime_error("lm_head has fewer rows than n_vocab");
    }
}

void BonsaiEngine::ensure_tok_embd_device() {
    if (emb_w.owned || !tensor_on_host(tok_embd_t) || lm_shares_emb) {
        return;
    }
    const size_t nbytes = ggml_nbytes(tok_embd_t);
    cuda_check(cudaMalloc(&emb_w.owned, nbytes), "cudaMalloc token_embd copy");
    cuda_check(cudaMemcpy(emb_w.owned, tok_embd_t->data, nbytes, cudaMemcpyHostToDevice), "upload token_embd");
    emb_w.data = emb_w.owned;
}

void BonsaiEngine::init_memory_layout() {
    llama_memory_t mem = llama_get_memory(ctx);

    // empty caches report no tensors: put one token in the scratch sequence, then clear everything
    {
        llama_token tok = llama_vocab_bos(vocab);
        if (tok < 0 || tok >= n_vocab) {
            tok = 0;
        }
        llama_batch_ext_clear(batch);
        const int32_t idx = llama_batch_ext_add_token(batch, scratch_seq_id, tok);
        const llama_pos pos = 0;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, false);
        const int32_t ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (ret != 0) {
            throw std::runtime_error("warmup decode failed: " + std::to_string(ret));
        }
    }

    const std::vector<ggml_tensor *> tensors = llama_memory_get_tensors(mem);
    sum_cache_bytes(tensors, kv_bytes_cached, recurrent_bytes_cached);

    std::map<int, RecrLayer> recr;
    std::set<int> attn;
    for (const ggml_tensor * t : base_tensors(tensors)) {
        int il = -1;
        if (name_is_layer(t->name, "cache_r_l", il)) {
            auto & r = recr[il];
            r.layer  = il;
            r.r_row  = t->nb[1];
            r.r_type = t->type;
        } else if (name_is_layer(t->name, "cache_s_l", il)) {
            auto & r = recr[il];
            r.layer  = il;
            r.s_row  = ggml_row_size(t->type, t->ne[0]);
            r.s_type = t->type;
        } else if (name_is_layer(t->name, "cache_k_l", il) || name_is_layer(t->name, "cache_v_l", il)) {
            attn.insert(il);
        } else if (starts_with(t->name, "cache_ple_r_l") || starts_with(t->name, "cache_sp")) {
            // these travel with the recurrent state and are not handled by gdn_states_get / gdn_states_set
            recr_layers.clear();
        }
    }

    layer_types.assign((size_t) n_layer, "unknown");
    for (const auto & kv : recr) {
        recr_layers.push_back(kv.second);
        gdn_layers.push_back(kv.first);
        if (kv.first >= 0 && kv.first < n_layer) {
            layer_types[(size_t) kv.first] = "gdn";
        }
    }
    for (int il : attn) {
        full_attn_layers.push_back(il);
        if (il >= 0 && il < n_layer) {
            layer_types[(size_t) il] = "full";
        }
    }

    int64_t d_conv = 0, d_state = 0, d_inner = 0, n_v_heads = 0;
    for (const auto & kv : metadata) {
        if (kv.first == "backbone.ssm.d_conv")    d_conv    = std::get<int64_t>(kv.second);
        if (kv.first == "backbone.ssm.d_state")   d_state   = std::get<int64_t>(kv.second);
        if (kv.first == "backbone.ssm.d_inner")   d_inner   = std::get<int64_t>(kv.second);
        if (kv.first == "backbone.ssm.n_v_heads") n_v_heads = std::get<int64_t>(kv.second);
    }
    for (const auto & r : recr_layers) {
        GdnStateShape s;
        s.layer = r.layer;
        const int64_t n_r = (int64_t) (r.r_row / ggml_type_size(r.r_type));
        const int64_t n_s = (int64_t) (r.s_row / ggml_type_size(r.s_type));
        if (d_conv > 1 && n_r % (d_conv - 1) == 0) {
            s.conv_shape = { n_r / (d_conv - 1), d_conv - 1 };
        } else {
            s.conv_shape = { n_r };
        }
        if (n_v_heads > 0 && d_inner % n_v_heads == 0 && d_state * d_inner == n_s) {
            s.recurrent_shape = { n_v_heads, d_state, d_inner / n_v_heads };
        } else {
            s.recurrent_shape = { n_s };
        }
        gdn_state_shapes.push_back(s);
    }

    llama_memory_clear(mem, true);
    cuda_check(cudaStreamSynchronize(llama_stream), "warmup sync");
}

size_t BonsaiEngine::scratch_bytes() const {
    size_t n = 0;
    for (const DevBuf * b : { &buf_w_chunk, &buf_x_rot, &buf_grad, &buf_logits, &buf_norm_keep, &buf_row_dst, &buf_keep_dst, &buf_ids, &buf_targets, &buf_stage }) {
        n += b->bytes;
    }
    if (lm_w.owned) {
        n += (size_t) lm_w.rows * lm_w.row_stride;
    }
    if (emb_w.owned && emb_w.owned != lm_w.owned) {
        n += (size_t) emb_w.rows * emb_w.row_stride;
    }
    if (d_signs_embd) {
        n += (size_t) n_embd * sizeof(float);
    }
    return n;
}

int BonsaiEngine::seq_n_past(int seq_id) const {
    check_open();
    const llama_pos p = llama_memory_seq_pos_max(llama_get_memory(ctx), seq_id);
    return p < 0 ? 0 : p + 1;
}

MemoryUsage BonsaiEngine::memory_usage() const {
    check_open();
    MemoryUsage mu;
    for (const auto & kv : llama_get_memory_breakdown(ctx)) {
        mu.weights += kv.second.model;
        mu.compute += kv.second.compute;
    }
    // an empty cache reports no tensors: fall back to the sizes measured in init_memory_layout
    const std::vector<ggml_tensor *> tensors = llama_memory_get_tensors(llama_get_memory(ctx));
    if (tensors.empty()) {
        mu.kv        = kv_bytes_cached;
        mu.recurrent = recurrent_bytes_cached;
    } else {
        sum_cache_bytes(tensors, mu.kv, mu.recurrent);
    }
    mu.scratch = scratch_bytes();
    mu.total   = mu.weights + mu.kv + mu.recurrent + mu.compute + mu.scratch;
    size_t free_b = 0, total_b = 0;
    cudaSetDevice(device);
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        mu.free       = free_b;
        mu.total_vram = total_b;
    }
    return mu;
}

std::vector<int32_t> BonsaiEngine::encode(const std::string & text, bool add_special, bool parse_special) const {
    check_open();
    std::vector<int32_t> out(text.size() + 16);
    int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), out.data(), (int32_t) out.size(), add_special, parse_special);
    if (n < 0) {
        if (n == INT32_MIN) {
            throw std::runtime_error("tokenization overflow");
        }
        out.resize((size_t) -n);
        n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), out.data(), (int32_t) out.size(), add_special, parse_special);
        if (n < 0) {
            throw std::runtime_error("tokenization failed");
        }
    }
    out.resize((size_t) n);
    return out;
}

std::vector<std::vector<int32_t>> BonsaiEngine::encode_batch(const std::vector<std::string> & texts, bool add_special, bool parse_special) const {
    std::vector<std::vector<int32_t>> out;
    out.reserve(texts.size());
    for (const auto & t : texts) {
        out.push_back(encode(t, add_special, parse_special));
    }
    return out;
}

std::string BonsaiEngine::decode(const std::vector<int32_t> & ids, bool skip_special) const {
    check_open();
    std::string out;
    std::vector<char> buf(256);
    for (int32_t id : ids) {
        if (id < 0 || id >= n_vocab) {
            throw std::invalid_argument("token id out of range: " + std::to_string(id));
        }
        int32_t n = llama_token_to_piece(vocab, id, buf.data(), (int32_t) buf.size(), 0, !skip_special);
        if (n < 0) {
            buf.resize((size_t) -n);
            n = llama_token_to_piece(vocab, id, buf.data(), (int32_t) buf.size(), 0, !skip_special);
        }
        if (n > 0) {
            out.append(buf.data(), (size_t) n);
        }
    }
    return out;
}

void BonsaiEngine::output_norm_weight_copy(uint64_t out_ptr, uint64_t stream_ptr) {
    check_open();
    cuda_check(cudaMemcpyAsync(as_ptr<void>(out_ptr), output_norm_t->data, (size_t) n_embd * sizeof(float), cudaMemcpyDefault, as_stream(stream_ptr)), "output_norm copy");
}

void BonsaiEngine::begin_scratch(cudaStream_t s) {
    cuda_check(cudaSetDevice(device), "cudaSetDevice");
    cuda_check(cudaStreamWaitEvent(s, scratch_ev, 0), "cudaStreamWaitEvent");
}

void BonsaiEngine::end_scratch(cudaStream_t s) {
    cuda_check(cudaEventRecord(scratch_ev, s), "cudaEventRecord");
}

const float * BonsaiEngine::device_rows(const ggml_tensor * t, int64_t n_floats) {
    if (!tensor_on_host(t)) {
        return (const float *) t->data;
    }
    float * stage = (float *) buf_stage.get((size_t) n_floats * sizeof(float));
    cuda_check(cudaMemcpyAsync(stage, t->data, (size_t) n_floats * sizeof(float), cudaMemcpyHostToDevice, llama_stream), "stage copy");
    return stage;
}

bool BonsaiEngine::eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * e = (BonsaiEngine *) user_data;
    Capture & c = e->cap;
    const char * name = t->name;

    if (ask) {
        if (strcmp(name, "result_output") == 0) {
            e->last_lm_head_eval_count++;
            return c.active && c.want_logits;
        }
        if (!c.active) {
            return false;
        }
        if (c.want_norm && strcmp(name, "result_norm") == 0) {
            return true;
        }
        if (c.want_embed && strcmp(name, "model.input_embed") == 0) {
            return true;
        }
        if (!c.tap_slot.empty() && starts_with(name, "l_out-")) {
            return c.tap_slot.count(name) > 0;
        }
        return false;
    }

    if (!c.active) {
        return true;
    }

    try {
        const bool is_logits = strcmp(name, "result_output") == 0;
        const int64_t width = is_logits ? e->n_vocab : e->n_embd;
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != width) {
            throw std::runtime_error(std::string("unexpected layout of graph node ") + name);
        }
        const int64_t rows = ggml_nrows(t);
        if (rows != c.n_rows) {
            throw std::runtime_error(std::string("graph node ") + name + " has " + std::to_string(rows) + " rows, expected " +
                                     std::to_string(c.n_rows) + " (batch split into several ubatches?)");
        }
        const float * src = e->device_rows(t, rows * width);
        cudaStream_t s = e->llama_stream;

        if (is_logits) {
            cuda_check(cudaMemcpyAsync(c.out_logits, src, (size_t) rows * width * sizeof(float), cudaMemcpyDefault, s), "logits copy");
            c.logits_done = true;
        } else if (strcmp(name, "result_norm") == 0) {
            bb_scatter_rows_f32(src, rows, width, c.d_keep_dst, c.d_norm_keep, s);
            c.norm_done = true;
        } else if (strcmp(name, "model.input_embed") == 0) {
            cuda_check(cudaMemcpyAsync(c.out_embed, src, (size_t) rows * width * sizeof(float), cudaMemcpyDefault, s), "input_embed copy");
            c.embed_done = true;
        } else {
            const auto it = c.tap_slot.find(name);
            if (it != c.tap_slot.end()) {
                const size_t off = (size_t) it->second * (size_t) c.taps_rows * (size_t) width;
                if (c.out_bf16) {
                    bb_scatter_rows_f32_to_bf16(src, rows, width, c.d_row_dst, (__nv_bfloat16 *) c.out_taps + off, s);
                } else {
                    bb_scatter_rows_f32(src, rows, width, c.d_row_dst, (float *) c.out_taps + off, s);
                }
                c.taps_done++;
            }
        }
    } catch (const std::exception & ex) {
        if (c.error.empty()) {
            c.error = ex.what();
        }
    }
    return true;
}

void BonsaiEngine::process_entries(const std::vector<Entry> & entries, bool want_logits) {
    const int64_t n = (int64_t) entries.size();
    if (n == 0) {
        return;
    }
    if (n > (int64_t) user_n_ubatch) {
        throw std::logic_error("process_entries: more entries than n_ubatch");
    }

    llama_batch_ext_clear(batch);
    std::vector<int32_t> row_dst((size_t) n);
    std::vector<int32_t> keep_dst((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const Entry & en = entries[(size_t) i];
        const int32_t idx = llama_batch_ext_add_token(batch, en.seq, en.token);
        if (idx < 0) {
            throw std::runtime_error("llama_batch_ext_add_token failed: " + std::to_string(idx));
        }
        llama_batch_ext_set_pos(batch, idx, &en.pos);
        llama_batch_ext_set_output_logits(batch, idx, want_logits);
        row_dst[(size_t) i]  = en.row_dst;
        keep_dst[(size_t) i] = en.keep_dst;
    }

    cap.n_rows = n;
    if (!cap.tap_slot.empty()) {
        cap.d_row_dst = (int32_t *) buf_row_dst.get((size_t) user_n_ubatch * sizeof(int32_t));
        cuda_check(cudaMemcpyAsync(cap.d_row_dst, row_dst.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, llama_stream), "row_dst upload");
    }
    if (cap.want_norm) {
        cap.d_keep_dst = (int32_t *) buf_keep_dst.get((size_t) user_n_ubatch * sizeof(int32_t));
        cuda_check(cudaMemcpyAsync(cap.d_keep_dst, keep_dst.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, llama_stream), "keep_dst upload");
    }
    cap.taps_done   = 0;
    cap.norm_done   = false;
    cap.embed_done  = false;
    cap.logits_done = false;
    cap.want_logits = want_logits;
    cap.error.clear();
    cap.active = true;
    const int32_t ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    cap.active = false;

    if (ret != 0) {
        throw std::runtime_error("llama_process failed: " + std::to_string(ret));
    }
    if (!cap.error.empty()) {
        throw std::runtime_error(cap.error);
    }
    if (cap.taps_done != (int) cap.tap_slot.size()) {
        throw std::runtime_error("not all tap layers were captured (" + std::to_string(cap.taps_done) + " of " + std::to_string(cap.tap_slot.size()) + ")");
    }
    if (cap.want_norm && !cap.norm_done) {
        throw std::runtime_error("result_norm was not captured");
    }
    if (cap.want_embed && !cap.embed_done) {
        throw std::runtime_error("model.input_embed was not captured");
    }
    if (want_logits && !cap.logits_done) {
        throw std::runtime_error("result_output was not captured");
    }
}

void BonsaiEngine::run_forward(const std::vector<std::vector<Entry>> & steps, const std::vector<int> & tap_layers, int64_t taps_rows,
                               bool out_is_bf16, void * out_taps, int64_t n_keep) {
    cap = Capture();
    for (size_t i = 0; i < tap_layers.size(); ++i) {
        cap.tap_slot["l_out-" + std::to_string(tap_layers[i])] = (int) i;
    }
    cap.out_taps  = out_taps;
    cap.out_bf16  = out_is_bf16;
    cap.taps_rows = taps_rows;
    cap.want_norm = n_keep > 0;
    if (cap.want_norm) {
        cap.d_norm_keep = (float *) buf_norm_keep.get((size_t) n_keep * (size_t) n_embd * sizeof(float));
    }

    ScopeExit reset { [this] { cap = Capture(); } };
    for (const auto & st : steps) {
        process_entries(st, false);
    }
}

static void validate_taps(const std::vector<int> & tap_layers, int64_t n_layer) {
    std::set<int> seen;
    for (int il : tap_layers) {
        if (il < 0 || il >= n_layer) {
            throw std::invalid_argument("tap layer " + std::to_string(il) + " outside [0, " + std::to_string(n_layer) + ")");
        }
        if (!seen.insert(il).second) {
            throw std::invalid_argument("duplicate tap layer " + std::to_string(il));
        }
    }
}

void BonsaiEngine::forward_single(const std::vector<int32_t> & token_ids, const std::vector<int> & tap_layers, int pos_offset, int seq_id,
                                  bool use_cache, const std::vector<int32_t> & keep_rows, bool out_is_bf16, void * out_taps) {
    check_open();
    validate_taps(tap_layers, n_layer);
    const int64_t T = (int64_t) token_ids.size();
    if (T == 0) {
        throw std::invalid_argument("token_ids is empty");
    }
    for (int32_t id : token_ids) {
        if (id < 0 || id >= n_vocab) {
            throw std::invalid_argument("token id out of range: " + std::to_string(id));
        }
    }
    if (!tap_layers.empty() && out_taps == nullptr) {
        throw std::invalid_argument("out_taps_ptr is null");
    }
    if (pos_offset < 0) {
        throw std::invalid_argument("pos_offset must be >= 0");
    }

    int actual_seq = scratch_seq_id;
    if (use_cache) {
        check_user_seq(seq_id);
        const int n_past = seq_n_past(seq_id);
        if (pos_offset != n_past) {
            throw std::invalid_argument("pos_offset " + std::to_string(pos_offset) + " != seq_n_past " + std::to_string(n_past) + " for seq " + std::to_string(seq_id));
        }
        actual_seq = seq_id;
    }

    std::vector<int32_t> keep_slot((size_t) T, -1);
    const int64_t n_keep = (int64_t) keep_rows.size();
    for (int64_t k = 0; k < n_keep; ++k) {
        const int32_t p = keep_rows[(size_t) k];
        if (p < 0 || p >= T) {
            throw std::invalid_argument("kept row index out of range: " + std::to_string(p));
        }
        if (keep_slot[(size_t) p] >= 0) {
            throw std::invalid_argument("duplicate kept row index: " + std::to_string(p));
        }
        keep_slot[(size_t) p] = (int32_t) k;
    }

    std::vector<std::vector<Entry>> steps;
    for (int64_t c0 = 0; c0 < T; c0 += user_n_ubatch) {
        const int64_t L = std::min<int64_t>(user_n_ubatch, T - c0);
        std::vector<Entry> st;
        st.reserve((size_t) L);
        for (int64_t i = c0; i < c0 + L; ++i) {
            st.push_back({ token_ids[(size_t) i], actual_seq, (int32_t) (pos_offset + i), (int32_t) i, keep_slot[(size_t) i] });
        }
        steps.push_back(std::move(st));
    }

    llama_memory_t mem = llama_get_memory(ctx);
    if (!use_cache) {
        llama_memory_seq_rm(mem, scratch_seq_id, -1, -1);
    }
    ScopeExit cleanup { [&] {
        if (!use_cache) {
            llama_memory_seq_rm(mem, scratch_seq_id, -1, -1);
        }
    } };

    last_lm_head_eval_count = 0;
    run_forward(steps, tap_layers, T, out_is_bf16, out_taps, n_keep);
}

void BonsaiEngine::forward_taps_raw(const std::vector<int32_t> & token_ids, const std::vector<int> & tap_layers, int pos_offset, int seq_id,
                                    bool use_cache, bool compute_logits, const std::vector<int32_t> & logits_to_keep, bool out_is_bf16,
                                    uint64_t out_taps_ptr, uint64_t out_logits_ptr) {
    check_open();
    if (compute_logits && out_logits_ptr == 0) {
        throw std::invalid_argument("out_logits_ptr is null");
    }
    std::vector<int32_t> keep_rows;
    if (compute_logits) {
        if (logits_to_keep.empty()) {
            for (int32_t i = 0; i < (int32_t) token_ids.size(); ++i) {
                keep_rows.push_back(i);
            }
        } else {
            keep_rows = logits_to_keep;
        }
    }

    begin_scratch(llama_stream);
    forward_single(token_ids, tap_layers, pos_offset, seq_id, use_cache, keep_rows, out_is_bf16, as_ptr<void>(out_taps_ptr));
    if (compute_logits) {
        lm_head_fwd(buf_norm_keep.ptr, (int64_t) keep_rows.size(), false, as_ptr<float>(out_logits_ptr), llama_stream);
    }
    end_scratch(llama_stream);
}

void BonsaiEngine::forward_taps_batch_raw(const std::vector<std::vector<int32_t>> & token_ids_list, const std::vector<int> & seq_ids,
                                          const std::vector<int> & pos_offsets, const std::vector<int> & tap_layers, bool use_cache,
                                          bool compute_logits, const std::vector<int32_t> & logits_to_keep, bool out_is_bf16,
                                          uint64_t out_taps_ptr, uint64_t out_logits_ptr) {
    check_open();
    validate_taps(tap_layers, n_layer);
    const size_t B = token_ids_list.size();
    if (B == 0) {
        throw std::invalid_argument("token_ids_list is empty");
    }
    if (seq_ids.size() != B || pos_offsets.size() != B) {
        throw std::invalid_argument("token_ids_list, seq_ids and pos_offsets must have the same length");
    }
    std::set<int> seen;
    for (int s : seq_ids) {
        check_user_seq(s);
        if (!seen.insert(s).second) {
            throw std::invalid_argument("duplicate seq_id " + std::to_string(s));
        }
    }
    if (!tap_layers.empty() && out_taps_ptr == 0) {
        throw std::invalid_argument("out_taps_ptr is null");
    }
    if (compute_logits && out_logits_ptr == 0) {
        throw std::invalid_argument("out_logits_ptr is null");
    }

    std::vector<int64_t> cu(B + 1, 0);
    for (size_t b = 0; b < B; ++b) {
        for (int32_t id : token_ids_list[b]) {
            if (id < 0 || id >= n_vocab) {
                throw std::invalid_argument("token id out of range: " + std::to_string(id));
            }
        }
        if (pos_offsets[b] < 0) {
            throw std::invalid_argument("pos_offsets must be >= 0");
        }
        cu[b + 1] = cu[b] + (int64_t) token_ids_list[b].size();
    }
    const int64_t sum_T = cu[B];
    if (sum_T == 0) {
        throw std::invalid_argument("all sequences are empty");
    }
    if (use_cache) {
        for (size_t b = 0; b < B; ++b) {
            const int n_past = seq_n_past(seq_ids[b]);
            if (pos_offsets[b] != n_past) {
                throw std::invalid_argument("pos_offsets[" + std::to_string(b) + "] = " + std::to_string(pos_offsets[b]) + " != seq_n_past " + std::to_string(n_past));
            }
        }
    }

    std::vector<int32_t> keep_slot((size_t) sum_T, -1);
    int64_t n_keep = 0;
    if (compute_logits) {
        if (logits_to_keep.empty()) {
            for (int64_t i = 0; i < sum_T; ++i) {
                keep_slot[(size_t) i] = (int32_t) i;
            }
            n_keep = sum_T;
        } else {
            for (int32_t p : logits_to_keep) {
                if (p < 0 || p >= sum_T) {
                    throw std::invalid_argument("logits_to_keep index out of range: " + std::to_string(p));
                }
                if (keep_slot[(size_t) p] >= 0) {
                    throw std::invalid_argument("duplicate logits_to_keep index: " + std::to_string(p));
                }
                keep_slot[(size_t) p] = (int32_t) n_keep++;
            }
        }
    }

    // sequences in seq_id order give a fixed token order inside each ubatch
    std::vector<size_t> order(B);
    for (size_t b = 0; b < B; ++b) {
        order[b] = b;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return seq_ids[a] < seq_ids[b]; });

    std::vector<int64_t> cur_off(B, 0);
    std::vector<std::vector<Entry>> steps;
    while (true) {
        std::vector<size_t> active;
        int64_t min_rem = INT64_MAX;
        for (size_t b : order) {
            const int64_t rem = (int64_t) token_ids_list[b].size() - cur_off[b];
            if (rem > 0 && active.size() < user_n_ubatch) {
                active.push_back(b);
                min_rem = std::min(min_rem, rem);
            }
        }
        if (active.empty()) {
            break;
        }
        const int64_t n_active = (int64_t) active.size();
        const int64_t L = std::min<int64_t>(min_rem, std::max<int64_t>(1, (int64_t) user_n_ubatch / n_active));
        std::vector<Entry> st;
        st.reserve((size_t) (n_active * L));
        for (size_t b : active) {
            for (int64_t t = 0; t < L; ++t) {
                const int64_t local = cur_off[b] + t;
                const int64_t row   = cu[b] + local;
                st.push_back({ token_ids_list[b][(size_t) local], seq_ids[b], (int32_t) (pos_offsets[b] + local), (int32_t) row, keep_slot[(size_t) row] });
            }
            cur_off[b] += L;
        }
        steps.push_back(std::move(st));
    }

    llama_memory_t mem = llama_get_memory(ctx);
    if (!use_cache) {
        for (int s : seq_ids) {
            llama_memory_seq_rm(mem, s, -1, -1);
        }
    }
    ScopeExit cleanup { [&] {
        if (!use_cache) {
            for (int s : seq_ids) {
                llama_memory_seq_rm(mem, s, -1, -1);
            }
        }
    } };

    last_lm_head_eval_count = 0;
    begin_scratch(llama_stream);
    run_forward(steps, tap_layers, sum_T, out_is_bf16, as_ptr<void>(out_taps_ptr), n_keep);
    if (compute_logits) {
        lm_head_fwd(buf_norm_keep.ptr, n_keep, false, as_ptr<float>(out_logits_ptr), llama_stream);
    }
    end_scratch(llama_stream);
}

void BonsaiEngine::native_logits_raw(const std::vector<int32_t> & token_ids, int pos_offset, int seq_id, bool use_cache, uint64_t out_logits_ptr) {
    check_open();
    const int64_t T = (int64_t) token_ids.size();
    if (T == 0) {
        throw std::invalid_argument("token_ids is empty");
    }
    if (out_logits_ptr == 0) {
        throw std::invalid_argument("out_logits_ptr is null");
    }
    for (int32_t id : token_ids) {
        if (id < 0 || id >= n_vocab) {
            throw std::invalid_argument("token id out of range: " + std::to_string(id));
        }
    }
    int actual_seq = scratch_seq_id;
    if (use_cache) {
        check_user_seq(seq_id);
        const int n_past = seq_n_past(seq_id);
        if (pos_offset != n_past) {
            throw std::invalid_argument("pos_offset " + std::to_string(pos_offset) + " != seq_n_past " + std::to_string(n_past));
        }
        actual_seq = seq_id;
    }

    llama_memory_t mem = llama_get_memory(ctx);
    if (!use_cache) {
        llama_memory_seq_rm(mem, scratch_seq_id, -1, -1);
    }
    ScopeExit cleanup { [&] {
        cap = Capture();
        if (!use_cache) {
            llama_memory_seq_rm(mem, scratch_seq_id, -1, -1);
        }
    } };

    last_lm_head_eval_count = 0;
    cap = Capture();
    float * out = as_ptr<float>(out_logits_ptr);
    for (int64_t c0 = 0; c0 < T; c0 += user_n_ubatch) {
        const int64_t L = std::min<int64_t>(user_n_ubatch, T - c0);
        std::vector<Entry> st;
        for (int64_t i = c0; i < c0 + L; ++i) {
            st.push_back({ token_ids[(size_t) i], actual_seq, (int32_t) (pos_offset + i), (int32_t) i, -1 });
        }
        cap.out_logits = out + (size_t) c0 * (size_t) n_vocab;
        process_entries(st, true);
    }
}

void BonsaiEngine::capture_input_embed_raw(const std::vector<int32_t> & token_ids, uint64_t out_ptr) {
    check_open();
    const int64_t T = (int64_t) token_ids.size();
    if (T == 0 || out_ptr == 0) {
        throw std::invalid_argument("token_ids is empty or out_ptr is null");
    }
    for (int32_t id : token_ids) {
        if (id < 0 || id >= n_vocab) {
            throw std::invalid_argument("token id out of range: " + std::to_string(id));
        }
    }
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_seq_rm(mem, scratch_seq_id, -1, -1);
    ScopeExit cleanup { [&] {
        cap = Capture();
        llama_memory_seq_rm(mem, scratch_seq_id, -1, -1);
    } };

    last_lm_head_eval_count = 0;
    cap = Capture();
    cap.want_embed = true;
    float * out = as_ptr<float>(out_ptr);
    for (int64_t c0 = 0; c0 < T; c0 += user_n_ubatch) {
        const int64_t L = std::min<int64_t>(user_n_ubatch, T - c0);
        std::vector<Entry> st;
        for (int64_t i = c0; i < c0 + L; ++i) {
            st.push_back({ token_ids[(size_t) i], scratch_seq_id, (int32_t) i, (int32_t) i, -1 });
        }
        cap.out_embed = out + (size_t) c0 * (size_t) n_embd;
        process_entries(st, false);
    }
    cuda_check(cudaStreamSynchronize(llama_stream), "capture_input_embed sync");
}

void BonsaiEngine::lm_head_fwd(const void * x, int64_t M, bool in_is_bf16, float * out, cudaStream_t s) {
    if (M <= 0) {
        return;
    }
    const int64_t K = n_embd;
    const int64_t V = n_vocab;
    const float * xr = (const float *) x;
    if (hadamard.lm_head_has_hadamard) {
        float * x_rot = (float *) buf_x_rot.get((size_t) M * K * sizeof(float));
        bb_hadamard_transform(x, in_is_bf16, x_rot, d_signs_embd, M, K, (int) hadamard.block_size, true, s);
        xr = x_rot;
    } else if (in_is_bf16) {
        float * x_rot = (float *) buf_x_rot.get((size_t) M * K * sizeof(float));
        bb_cast_bf16_to_f32((const __nv_bfloat16 *) x, x_rot, M * K, s);
        xr = x_rot;
    }

    if (M == 1 && lm_w.type == GGML_TYPE_Q2_0) {
        bb_q2_0_gemv_f32(lm_w.data, lm_w.row_stride, xr, V, K, out, s);
        return;
    }

    float * w_chunk = (float *) buf_w_chunk.get((size_t) V_CHUNK * K * sizeof(float));
    cublas_check(cublasSetStream(cublas, s), "cublasSetStream");
    cublas_check(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    const float one = 1.0f, zero = 0.0f;
    for (int64_t v0 = 0; v0 < V; v0 += V_CHUNK) {
        const int64_t cur_V = std::min<int64_t>(V_CHUNK, V - v0);
        bb_dequant_rows_f32(lm_w.data, lm_w.type, lm_w.row_stride, v0, cur_V, K, w_chunk, s);
        cublas_check(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int) cur_V, (int) M, (int) K, &one, w_chunk, (int) K, xr, (int) K, &zero, out + v0, (int) V), "cublasSgemm fwd");
    }
}

void BonsaiEngine::lm_head_bwd_input(const void * g, int64_t M, bool in_is_bf16, float * out, cudaStream_t s) {
    if (M <= 0) {
        return;
    }
    const int64_t K = n_embd;
    const int64_t V = n_vocab;
    float * g_rot = hadamard.lm_head_has_hadamard ? (float *) buf_x_rot.get((size_t) M * K * sizeof(float)) : out;

    float * w_chunk = (float *) buf_w_chunk.get((size_t) V_CHUNK * K * sizeof(float));
    float * grad_f32 = in_is_bf16 ? (float *) buf_grad.get((size_t) M * V_CHUNK * sizeof(float)) : nullptr;
    cublas_check(cublasSetStream(cublas, s), "cublasSetStream");
    cublas_check(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    const float one = 1.0f;
    for (int64_t v0 = 0; v0 < V; v0 += V_CHUNK) {
        const int64_t cur_V = std::min<int64_t>(V_CHUNK, V - v0);
        bb_dequant_rows_f32(lm_w.data, lm_w.type, lm_w.row_stride, v0, cur_V, K, w_chunk, s);
        const float * gb;
        int64_t ld_grad;
        if (in_is_bf16) {
            bb_cast_bf16_to_f32_2d((const __nv_bfloat16 *) g + v0, V, grad_f32, cur_V, M, cur_V, s);
            gb = grad_f32;
            ld_grad = cur_V;
        } else {
            gb = (const float *) g + v0;
            ld_grad = V;
        }
        const float beta = v0 == 0 ? 0.0f : 1.0f;
        cublas_check(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int) K, (int) M, (int) cur_V, &one, w_chunk, (int) K, gb, (int) ld_grad, &beta, g_rot, (int) K), "cublasSgemm bwd");
    }
    if (hadamard.lm_head_has_hadamard) {
        bb_hadamard_transform(g_rot, false, out, d_signs_embd, M, K, (int) hadamard.block_size, false, s);
    }
}

void BonsaiEngine::lm_head_fwd_raw(uint64_t x_ptr, int64_t M, bool in_is_bf16, uint64_t out_ptr, uint64_t stream_ptr) {
    check_open();
    if (x_ptr == 0 || out_ptr == 0) {
        throw std::invalid_argument("null pointer");
    }
    cudaStream_t s = as_stream(stream_ptr);
    begin_scratch(s);
    lm_head_fwd(as_ptr<void>(x_ptr), M, in_is_bf16, as_ptr<float>(out_ptr), s);
    end_scratch(s);
}

void BonsaiEngine::lm_head_bwd_input_raw(uint64_t grad_logits_ptr, int64_t M, bool in_is_bf16, uint64_t out_ptr, uint64_t stream_ptr) {
    check_open();
    if (grad_logits_ptr == 0 || out_ptr == 0) {
        throw std::invalid_argument("null pointer");
    }
    cudaStream_t s = as_stream(stream_ptr);
    begin_scratch(s);
    lm_head_bwd_input(as_ptr<void>(grad_logits_ptr), M, in_is_bf16, as_ptr<float>(out_ptr), s);
    end_scratch(s);
}

void BonsaiEngine::embed_ids_raw(uint64_t ids_ptr, int64_t T, bool is_gpu_ptr, uint64_t out_ptr, uint64_t stream_ptr) {
    check_open();
    if (T <= 0) {
        return;
    }
    if (ids_ptr == 0 || out_ptr == 0) {
        throw std::invalid_argument("null pointer");
    }
    ensure_tok_embd_device();
    cudaStream_t s = as_stream(stream_ptr);
    begin_scratch(s);
    const int32_t * ids = as_ptr<const int32_t>(ids_ptr);
    if (!is_gpu_ptr) {
        int32_t * d_ids = (int32_t *) buf_ids.get((size_t) T * sizeof(int32_t));
        cuda_check(cudaMemcpyAsync(d_ids, ids, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, s), "ids upload");
        ids = d_ids;
    }
    float * out = as_ptr<float>(out_ptr);
    bb_gather_dequant_rows_f32(emb_w.data, emb_w.type, emb_w.row_stride, ids, T, n_embd, n_vocab, out, s);
    if (hadamard.tok_embd_has_inv_hadamard) {
        bb_hadamard_transform(out, false, out, d_signs_embd, T, n_embd, (int) hadamard.block_size, false, s);
    }
    end_scratch(s);
}

void BonsaiEngine::score_tokens_raw(const std::vector<int32_t> & token_ids, const std::vector<int32_t> & positions, int seq_id, bool use_cache,
                                    uint64_t out_nll_ptr, uint64_t stream_ptr) {
    check_open();
    const int64_t T = (int64_t) token_ids.size();
    const int64_t P = (int64_t) positions.size();
    if (T == 0 || P == 0) {
        throw std::invalid_argument("token_ids and positions must be non-empty");
    }
    if (out_nll_ptr == 0) {
        throw std::invalid_argument("out_nll_ptr is null");
    }
    std::vector<int32_t> keep_rows;
    std::vector<int32_t> targets;
    keep_rows.reserve((size_t) P);
    targets.reserve((size_t) P);
    for (int32_t p : positions) {
        if (p < 1 || p >= T) {
            throw std::invalid_argument("position " + std::to_string(p) + " outside [1, T)");
        }
        keep_rows.push_back(p - 1);
        targets.push_back(token_ids[(size_t) p]);
    }

    if (use_cache) {
        check_user_seq(seq_id);
    }
    const int pos_offset = use_cache ? seq_n_past(seq_id) : 0;

    cudaStream_t s = as_stream(stream_ptr);
    begin_scratch(llama_stream);
    forward_single(token_ids, {}, pos_offset, seq_id, use_cache, keep_rows, false, nullptr);
    cuda_check(cudaEventRecord(scratch_ev, llama_stream), "cudaEventRecord");
    cuda_check(cudaStreamWaitEvent(s, scratch_ev, 0), "cudaStreamWaitEvent");

    const int64_t V = n_vocab;
    int32_t * d_targets = (int32_t *) buf_targets.get((size_t) P * sizeof(int32_t));
    cuda_check(cudaMemcpyAsync(d_targets, targets.data(), (size_t) P * sizeof(int32_t), cudaMemcpyHostToDevice, s), "targets upload");
    float * logits = (float *) buf_logits.get((size_t) SCORE_CHUNK * V * sizeof(float));
    const float * norm = (const float *) buf_norm_keep.ptr;
    float * out_nll = as_ptr<float>(out_nll_ptr);
    for (int64_t k0 = 0; k0 < P; k0 += SCORE_CHUNK) {
        const int64_t m = std::min<int64_t>(SCORE_CHUNK, P - k0);
        lm_head_fwd(norm + k0 * n_embd, m, false, logits, s);
        bb_cross_entropy_nll_f32(logits, m, V, d_targets + k0, out_nll + k0, s);
    }
    end_scratch(s);
}

void BonsaiEngine::cache_clear(int seq_id) {
    check_open();
    // the recurrent memory rejects seq_rm with seq_id -1
    if (seq_id < 0) {
        llama_memory_clear(llama_get_memory(ctx), true);
        return;
    }
    llama_memory_seq_rm(llama_get_memory(ctx), seq_id, -1, -1);
}

void BonsaiEngine::cache_copy(int src_seq_id, int dst_seq_id) {
    check_open();
    llama_memory_seq_cp(llama_get_memory(ctx), src_seq_id, dst_seq_id, -1, -1);
}

void BonsaiEngine::cache_trim(int seq_id, int pos_min) {
    check_open();
    if (!llama_memory_seq_rm(llama_get_memory(ctx), seq_id, pos_min, -1)) {
        throw std::runtime_error("cache_trim(seq " + std::to_string(seq_id) + ", pos " + std::to_string(pos_min) +
                                 "): GDN recurrent layers cannot be truncated to an arbitrary position; replay the prefix or use state_save/state_restore");
    }
}

std::string BonsaiEngine::state_save_bytes(int seq_id) {
    check_open();
    const size_t n = llama_state_seq_get_size(ctx, seq_id);
    std::string out(n, '\0');
    const size_t w = llama_state_seq_get_data(ctx, (uint8_t *) out.data(), n, seq_id);
    if (w == 0 || w > n) {
        throw std::runtime_error("llama_state_seq_get_data failed");
    }
    out.resize(w);
    return out;
}

void BonsaiEngine::state_restore_bytes(int seq_id, const std::string & data) {
    check_open();
    if (llama_state_seq_set_data(ctx, (const uint8_t *) data.data(), data.size(), seq_id) == 0) {
        throw std::runtime_error("llama_state_seq_set_data failed");
    }
}

std::vector<uint8_t> BonsaiEngine::state_partial_get(int seq_id) {
    const size_t n = llama_state_seq_get_size_ext(ctx, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (n == 0) {
        throw std::runtime_error("llama_state_seq_get_size_ext failed");
    }
    std::vector<uint8_t> blob(n);
    const size_t w = llama_state_seq_get_data_ext(ctx, blob.data(), n, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (w == 0 || w > n) {
        throw std::runtime_error("llama_state_seq_get_data_ext failed");
    }
    blob.resize(w);
    return blob;
}

// PARTIAL_ONLY layout of a hybrid memory without SWA (the attention part writes nothing):
//   u32 magic, i32 seq_id (both from llama_context::state_seq_get_data, required by state_seq_set_data),
//   u32 cell_count, cell_count x (i32 pos, u32 n_seq_id = 0), u32 s_trans = 0, u32 n_layer,
//   per recurrent layer: (i32 type, u64 row, row * cell_count bytes) for r, then the same for s
// the per-layer headers are written even when cell_count == 0
std::vector<GdnLayerState> BonsaiEngine::gdn_states_get(int seq_id) {
    check_open();
    if (recr_layers.empty()) {
        throw std::runtime_error("model has no recurrent GDN layers (or uses an unsupported recurrent state layout)");
    }
    const std::vector<uint8_t> blob = state_partial_get(seq_id);
    BlobReader rd { blob.data(), blob.size() };
    rd.get<uint32_t>();
    check_blob_seq(rd.get<int32_t>(), seq_id);
    const uint32_t cell_count = rd.get<uint32_t>();
    if (cell_count == 0) {
        return {};
    }
    if (cell_count != 1) {
        throw std::runtime_error("unexpected recurrent cell count " + std::to_string(cell_count));
    }
    rd.get<int32_t>();
    if (rd.get<uint32_t>() != 0) {
        throw std::runtime_error("unexpected seq_id list in recurrent cell meta");
    }
    if (rd.get<uint32_t>() != 0) {
        throw std::runtime_error("transposed recurrent state is not supported");
    }
    rd.get<uint32_t>();

    std::vector<GdnLayerState> out(recr_layers.size());
    for (size_t i = 0; i < recr_layers.size(); ++i) {
        const RecrLayer & L = recr_layers[i];
        if (rd.get<int32_t>() != (int32_t) L.r_type || rd.get<uint64_t>() != L.r_row) {
            throw std::runtime_error("unexpected conv state header for layer " + std::to_string(L.layer));
        }
        out[i].layer = L.layer;
        out[i].conv.assign((const char *) rd.take(L.r_row), L.r_row);
        out[i].conv_shape = gdn_state_shapes[i].conv_shape;
        out[i].dtype = ggml_type_name(L.s_type);
    }
    for (size_t i = 0; i < recr_layers.size(); ++i) {
        const RecrLayer & L = recr_layers[i];
        if (rd.get<int32_t>() != (int32_t) L.s_type || rd.get<uint64_t>() != L.s_row) {
            throw std::runtime_error("unexpected recurrent state header for layer " + std::to_string(L.layer));
        }
        out[i].recurrent.assign((const char *) rd.take(L.s_row), L.s_row);
        out[i].recurrent_shape = gdn_state_shapes[i].recurrent_shape;
    }
    if (rd.off != blob.size()) {
        throw std::runtime_error("unexpected recurrent state layout: " + std::to_string(blob.size() - rd.off) + " trailing bytes");
    }
    return out;
}

void BonsaiEngine::gdn_states_set(int seq_id, const std::vector<GdnLayerInput> & layers, int pos) {
    check_open();
    if (recr_layers.empty()) {
        throw std::runtime_error("model has no recurrent GDN layers (or uses an unsupported recurrent state layout)");
    }
    std::map<int, const GdnLayerInput *> by_layer;
    for (const auto & l : layers) {
        if (!by_layer.emplace(l.layer, &l).second) {
            throw std::invalid_argument("duplicate layer " + std::to_string(l.layer));
        }
    }
    if (by_layer.size() != recr_layers.size()) {
        throw std::invalid_argument("expected states for " + std::to_string(recr_layers.size()) + " GDN layers, got " + std::to_string(by_layer.size()));
    }

    // validate everything before touching the blob
    auto check_data = [](const void * host, uint64_t dev, size_t size, size_t expect, const char * what, int il) {
        if (!host && !dev) {
            throw std::invalid_argument(std::string(what) + " state of layer " + std::to_string(il) + " has no data");
        }
        if (size != expect) {
            throw std::invalid_argument(std::string(what) + " state of layer " + std::to_string(il) + " has " + std::to_string(size) + " bytes, expected " + std::to_string(expect));
        }
    };
    // magic, seq_id, cell_count, pos, n_seq_id, s_trans, n_layer
    size_t total_blob_bytes = 5 * sizeof(uint32_t) + 2 * sizeof(int32_t);
    for (const RecrLayer & L : recr_layers) {
        const auto it = by_layer.find(L.layer);
        if (it == by_layer.end()) {
            throw std::invalid_argument("missing state for GDN layer " + std::to_string(L.layer));
        }
        const GdnLayerInput & in = *it->second;
        check_data(in.conv_host, in.conv_dev, in.conv_size, L.r_row, "conv", L.layer);
        check_data(in.recurrent_host, in.recurrent_dev, in.recurrent_size, L.s_row, "recurrent", L.layer);
        total_blob_bytes += 2 * (sizeof(int32_t) + sizeof(uint64_t)) + L.r_row + L.s_row;
    }

    const std::vector<uint8_t> tmpl = state_partial_get(seq_id);
    BlobReader rd { tmpl.data(), tmpl.size() };
    const uint32_t magic = rd.get<uint32_t>();
    check_blob_seq(rd.get<int32_t>(), seq_id);
    const uint32_t cell_count = rd.get<uint32_t>();
    int32_t cur_pos = -1;
    if (cell_count == 1) {
        cur_pos = rd.get<int32_t>();
        rd.get<uint32_t>();
    } else if (cell_count != 0) {
        throw std::runtime_error("unexpected recurrent cell count " + std::to_string(cell_count));
    }
    if (rd.get<uint32_t>() != 0) {
        throw std::runtime_error("transposed recurrent state is not supported");
    }
    const uint32_t n_layer_blob = rd.get<uint32_t>();
    if (n_layer_blob != (uint32_t) n_layer) {
        throw std::runtime_error("unexpected n_layer " + std::to_string(n_layer_blob) + " in recurrent state");
    }
    if (pos < 0) {
        if (cur_pos < 0) {
            throw std::invalid_argument("seq " + std::to_string(seq_id) + " has no recurrent state; pass pos explicitly");
        }
        pos = cur_pos;
    }

    // reserved up front: async D2H copies below must never see the buffer move
    std::vector<uint8_t> blob;
    blob.reserve(total_blob_bytes);
    blob_put(blob, magic);
    blob_put(blob, (int32_t) seq_id);
    blob_put(blob, (uint32_t) 1);
    blob_put(blob, (int32_t) pos);
    blob_put(blob, (uint32_t) 0);
    blob_put(blob, (uint32_t) 0);
    blob_put(blob, n_layer_blob);

    auto put_data = [&](const void * host, uint64_t dev, size_t size) {
        const size_t o = blob.size();
        blob.resize(o + size);
        if (host) {
            memcpy(blob.data() + o, host, size);
        } else {
            cuda_check(cudaMemcpyAsync(blob.data() + o, as_ptr<void>(dev), size, cudaMemcpyDeviceToHost, llama_stream), "state D2H");
        }
    };

    for (const RecrLayer & L : recr_layers) {
        const GdnLayerInput & in = *by_layer.at(L.layer);
        blob_put(blob, (int32_t) L.r_type);
        blob_put(blob, (uint64_t) L.r_row);
        put_data(in.conv_host, in.conv_dev, in.conv_size);
    }
    for (const RecrLayer & L : recr_layers) {
        const GdnLayerInput & in = *by_layer.at(L.layer);
        blob_put(blob, (int32_t) L.s_type);
        blob_put(blob, (uint64_t) L.s_row);
        put_data(in.recurrent_host, in.recurrent_dev, in.recurrent_size);
    }
    cuda_check(cudaStreamSynchronize(llama_stream), "state D2H sync");
    if (blob.size() != total_blob_bytes) {
        throw std::logic_error("gdn_states_set: blob size mismatch");
    }

    if (llama_state_seq_set_data_ext(ctx, blob.data(), blob.size(), seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        throw std::runtime_error("llama_state_seq_set_data_ext failed");
    }
}

} // namespace backbone_llama
