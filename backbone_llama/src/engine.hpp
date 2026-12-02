#pragma once

#include "llama.h"
#include "ggml.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace backbone_llama {

using MetaValue = std::variant<bool, int64_t, double, std::string, std::vector<int64_t>, std::vector<double>, std::vector<std::string>>;

struct HadamardInfo {
    bool                     present     = false;
    uint32_t                 version     = 0;
    bool                     tied_output = false;
    uint32_t                 block_size  = 0;
    std::string              sign_mode;
    std::vector<int64_t>     sign_widths;
    bool                     has_signs_embd = false;
    std::vector<std::string> weight_names;
    std::vector<std::string> inverse_weight_names;
    bool                     lm_head_has_hadamard      = false;
    bool                     tok_embd_has_inv_hadamard = false;
};

struct GdnStateShape {
    int                  layer = -1;
    std::vector<int64_t> conv_shape;      // row-major [conv_dim, d_conv - 1]
    std::vector<int64_t> recurrent_shape; // row-major [n_v_heads, head_k_dim, head_v_dim]
};

struct GdnLayerState {
    int                  layer = -1;
    std::string          conv;
    std::vector<int64_t> conv_shape;
    std::string          recurrent;
    std::vector<int64_t> recurrent_shape;
    std::string          dtype;
};

// one layer for gdn_states_set: data comes from host bytes or from a device pointer
struct GdnLayerInput {
    int          layer          = -1;
    const void * conv_host      = nullptr;
    uint64_t     conv_dev       = 0;
    size_t       conv_size      = 0;
    const void * recurrent_host = nullptr;
    uint64_t     recurrent_dev  = 0;
    size_t       recurrent_size = 0;
};

struct MemoryUsage {
    size_t weights    = 0;
    size_t kv         = 0;
    size_t recurrent  = 0;
    size_t compute    = 0;
    size_t scratch    = 0;
    size_t total      = 0;
    size_t free       = 0;
    size_t total_vram = 0;
};

// device buffer that only grows
struct DevBuf {
    void * ptr   = nullptr;
    size_t bytes = 0;

    void * get(size_t n);
    void   release();
};

// a weight matrix [rows, K] readable from the device
struct WeightRef {
    const void * data       = nullptr;
    ggml_type    type       = GGML_TYPE_COUNT;
    size_t       row_stride = 0;
    int64_t      K          = 0;
    int64_t      rows       = 0;
    void *       owned      = nullptr; // device copy made by the engine, if any
};

class BonsaiEngine {
public:
    BonsaiEngine(const std::string & gguf_path, uint32_t n_ctx = 8192, uint32_t n_batch = 1024, uint32_t n_seq_max = 4,
                 int n_gpu_layers = 99, bool flash_attn = true, uint32_t n_ubatch = 512, int device = 0);
    ~BonsaiEngine();

    BonsaiEngine(const BonsaiEngine &) = delete;
    BonsaiEngine & operator=(const BonsaiEngine &) = delete;

    void close();
    bool is_open() const { return ctx != nullptr; }

    uint64_t cuda_stream() const { return (uint64_t) (uintptr_t) llama_stream; }

    int seq_n_past(int seq_id) const;
    MemoryUsage memory_usage() const;

    std::vector<int32_t>              encode(const std::string & text, bool add_special = false, bool parse_special = true) const;
    std::vector<std::vector<int32_t>> encode_batch(const std::vector<std::string> & texts, bool add_special = false, bool parse_special = true) const;
    std::string                       decode(const std::vector<int32_t> & ids, bool skip_special = true) const;

    void output_norm_weight_copy(uint64_t out_ptr, uint64_t stream_ptr);

    // out_taps: [n_taps, T, n_embd] (f32 or bf16), out_logits: [n_keep, n_vocab] f32
    // empty logits_to_keep with compute_logits keeps all T positions
    void forward_taps_raw(const std::vector<int32_t> & token_ids, const std::vector<int> & tap_layers, int pos_offset, int seq_id,
                          bool use_cache, bool compute_logits, const std::vector<int32_t> & logits_to_keep, bool out_is_bf16,
                          uint64_t out_taps_ptr, uint64_t out_logits_ptr);

    // out_taps: [n_taps, sum_T, n_embd], sequence b at rows [cu_seqlens[b], cu_seqlens[b] + T_b)
    // logits_to_keep holds global row indices in [0, sum_T)
    void forward_taps_batch_raw(const std::vector<std::vector<int32_t>> & token_ids_list, const std::vector<int> & seq_ids,
                                const std::vector<int> & pos_offsets, const std::vector<int> & tap_layers, bool use_cache,
                                bool compute_logits, const std::vector<int32_t> & logits_to_keep, bool out_is_bf16,
                                uint64_t out_taps_ptr, uint64_t out_logits_ptr);

    // out_logits: [T, n_vocab] f32 from the native lm_head of llama.cpp
    void native_logits_raw(const std::vector<int32_t> & token_ids, int pos_offset, int seq_id, bool use_cache, uint64_t out_logits_ptr);

    // out: [T, n_embd] f32, the "model.input_embed" graph node
    void capture_input_embed_raw(const std::vector<int32_t> & token_ids, uint64_t out_ptr);

    void lm_head_fwd_raw(uint64_t x_ptr, int64_t M, bool in_is_bf16, uint64_t out_ptr, uint64_t stream_ptr);
    void lm_head_bwd_input_raw(uint64_t grad_logits_ptr, int64_t M, bool in_is_bf16, uint64_t out_ptr, uint64_t stream_ptr);
    void embed_ids_raw(uint64_t ids_ptr, int64_t T, bool is_gpu_ptr, uint64_t out_ptr, uint64_t stream_ptr);

    // out_nll[k] = -log p(token_ids[positions[k]] | token_ids[0 : positions[k]]), positions[k] in [1, T)
    void score_tokens_raw(const std::vector<int32_t> & token_ids, const std::vector<int32_t> & positions, int seq_id, bool use_cache,
                          uint64_t out_nll_ptr, uint64_t stream_ptr);

    void cache_clear(int seq_id);
    void cache_copy(int src_seq_id, int dst_seq_id);
    void cache_trim(int seq_id, int pos_min);

    std::string state_save_bytes(int seq_id);
    void        state_restore_bytes(int seq_id, const std::string & data);

    std::vector<GdnLayerState> gdn_states_get(int seq_id);
    // pos < 0 keeps the position of the current recurrent cell of seq_id
    void gdn_states_set(int seq_id, const std::vector<GdnLayerInput> & layers, int pos = -1);

    static bool eval_cb(struct ggml_tensor * t, bool ask, void * user_data);

    // info
    int64_t n_embd  = 0;
    int64_t n_layer = 0;
    int64_t n_vocab = 0;
    uint32_t user_n_ctx     = 0;
    uint32_t user_n_batch   = 0;
    uint32_t user_n_seq_max = 0;
    uint32_t user_n_ubatch  = 0;
    int      scratch_seq_id = 0;
    int      device         = 0;
    float    norm_eps       = 1e-6f;

    std::vector<std::pair<std::string, MetaValue>> metadata;
    HadamardInfo                hadamard;
    std::vector<std::string>    layer_types;
    std::vector<int>            full_attn_layers;
    std::vector<int>            gdn_layers;
    std::vector<GdnStateShape>  gdn_state_shapes;
    int32_t                     pad_token_id = -1;
    int32_t                     eos_token_id = -1;
    int32_t                     bos_token_id = -1;
    std::string                 lm_head_weight_name;
    std::string                 lm_head_weight_type;
    std::string                 tok_embd_weight_type;

    uint64_t last_lm_head_eval_count = 0;

    // exposed for tests
    const float * signs_embd_device() const { return d_signs_embd; }
    size_t scratch_bytes() const;

private:
    struct Capture {
        bool active = false;
        int64_t n_rows = 0; // tokens in the current ubatch

        std::unordered_map<std::string, int> tap_slot; // "l_out-<il>" -> tap slot
        void *    out_taps    = nullptr;
        bool      out_bf16    = false;
        int64_t   taps_rows   = 0; // rows per tap slot in out_taps
        int32_t * d_row_dst   = nullptr;
        int       taps_done   = 0;

        bool      want_norm   = false;
        float *   d_norm_keep = nullptr;
        int32_t * d_keep_dst  = nullptr;
        bool      norm_done   = false;

        bool      want_embed  = false;
        float *   out_embed   = nullptr;
        bool      embed_done  = false;

        bool      want_logits = false;
        float *   out_logits  = nullptr;
        bool      logits_done = false;

        std::string error;
    };

    struct Entry {
        int32_t token;
        int     seq;
        int32_t pos;
        int32_t row_dst;
        int32_t keep_dst;
    };

    void read_gguf_metadata(const std::string & path);
    void init_memory_layout();
    void bind_weights();
    void ensure_tok_embd_device();
    void check_open() const;
    void check_user_seq(int seq_id) const;

    void begin_scratch(cudaStream_t s);
    void end_scratch(cudaStream_t s);

    const float * device_rows(const ggml_tensor * t, int64_t n_floats);

    // runs one ubatch of entries, all with output = want_logits
    void process_entries(const std::vector<Entry> & entries, bool want_logits);

    // fills buf_norm_keep with result_norm rows keep_rows (in that order)
    void forward_single(const std::vector<int32_t> & token_ids, const std::vector<int> & tap_layers, int pos_offset, int seq_id,
                        bool use_cache, const std::vector<int32_t> & keep_rows, bool out_is_bf16, void * out_taps);

    void run_forward(const std::vector<std::vector<Entry>> & steps, const std::vector<int> & tap_layers, int64_t taps_rows,
                     bool out_is_bf16, void * out_taps, int64_t n_keep);

    void lm_head_fwd(const void * x, int64_t M, bool in_is_bf16, float * out, cudaStream_t s);
    void lm_head_bwd_input(const void * g, int64_t M, bool in_is_bf16, float * out, cudaStream_t s);

    std::vector<uint8_t> state_partial_get(int seq_id);

    llama_model *      model  = nullptr;
    llama_context *    ctx    = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_batch_ext *  batch  = nullptr;
    cudaStream_t       llama_stream = nullptr;
    cublasHandle_t     cublas = nullptr;
    cudaEvent_t        scratch_ev = nullptr;

    WeightRef     lm_w;
    WeightRef     emb_w;
    bool          lm_shares_emb = false;
    const ggml_tensor * tok_embd_t    = nullptr;
    const ggml_tensor * output_norm_t = nullptr;
    float *       d_signs_embd  = nullptr;

    // per-layer recurrent tensor info: layer, r row bytes, s row bytes
    struct RecrLayer {
        int    layer;
        size_t r_row;
        size_t s_row;
        ggml_type r_type;
        ggml_type s_type;
    };
    std::vector<RecrLayer> recr_layers;

    // cache sizes measured at init, an empty cache reports no tensors
    size_t kv_bytes_cached        = 0;
    size_t recurrent_bytes_cached = 0;

    Capture cap;

    DevBuf buf_w_chunk;
    DevBuf buf_x_rot;
    DevBuf buf_grad;
    DevBuf buf_logits;
    DevBuf buf_norm_keep;
    DevBuf buf_row_dst;
    DevBuf buf_keep_dst;
    DevBuf buf_ids;
    DevBuf buf_targets;
    DevBuf buf_stage;
};

} // namespace backbone_llama
