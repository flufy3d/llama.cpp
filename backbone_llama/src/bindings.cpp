#include "engine.hpp"
#include "kernels.cuh"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>

namespace py = pybind11;
using namespace backbone_llama;

namespace {

using gil_release = py::call_guard<py::gil_scoped_release>;

cudaStream_t as_stream(uint64_t p) {
    return (cudaStream_t) (uintptr_t) p;
}

py::dict hadamard_dict(const HadamardInfo & h) {
    py::dict d;
    d["present"]                   = h.present;
    d["version"]                   = h.version;
    d["tied_output"]               = h.tied_output;
    d["block_size"]                = h.block_size;
    d["sign_mode"]                 = h.sign_mode;
    d["sign_widths"]               = h.sign_widths;
    d["has_signs_embd"]            = h.has_signs_embd;
    d["weight_names"]              = h.weight_names;
    d["inverse_weight_names"]      = h.inverse_weight_names;
    d["lm_head_has_hadamard"]      = h.lm_head_has_hadamard;
    d["tok_embd_has_inv_hadamard"] = h.tok_embd_has_inv_hadamard;
    return d;
}

// a state value is either bytes-like (host data) or an int (device pointer)
void read_state_value(const py::handle & v, const void *& host, uint64_t & dev, size_t & size, py::list & keep, const char * what, int il) {
    if (py::isinstance<py::int_>(v)) {
        dev = v.cast<uint64_t>();
        return;
    }
    py::buffer buf = py::reinterpret_borrow<py::buffer>(v);
    py::buffer_info info = buf.request();
    if (!PyBuffer_IsContiguous(info.view(), 'C')) {
        throw std::invalid_argument(std::string(what) + " state of layer " + std::to_string(il) + " is not C-contiguous");
    }
    host = info.ptr;
    size = (size_t) (info.size * info.itemsize);
    keep.append(buf);
}

} // namespace

PYBIND11_MODULE(_backbone_llama, m) {
    m.doc() = "backbone_llama: llama.cpp backbone with CUDA taps and lm_head kernels";

    py::class_<BonsaiEngine>(m, "BonsaiEngine")
        .def(py::init<const std::string &, uint32_t, uint32_t, uint32_t, int, bool, uint32_t, int>(),
             py::arg("gguf_path"), py::arg("n_ctx") = 8192, py::arg("n_batch") = 1024, py::arg("n_seq_max") = 4,
             py::arg("n_gpu_layers") = 99, py::arg("flash_attn") = true, py::arg("n_ubatch") = 512, py::arg("device") = 0,
             gil_release())
        .def("close", &BonsaiEngine::close, gil_release())
        .def_property_readonly("is_open", &BonsaiEngine::is_open)
        .def("cuda_stream", &BonsaiEngine::cuda_stream)
        .def("seq_n_past", &BonsaiEngine::seq_n_past, py::arg("seq_id"))
        .def("memory_usage", [](const BonsaiEngine & e) {
            const MemoryUsage mu = e.memory_usage();
            py::dict d;
            d["weights"]    = mu.weights;
            d["kv"]         = mu.kv;
            d["recurrent"]  = mu.recurrent;
            d["compute"]    = mu.compute;
            d["scratch"]    = mu.scratch;
            d["total"]      = mu.total;
            d["free"]       = mu.free;
            d["total_vram"] = mu.total_vram;
            return d;
        })
        .def("encode", &BonsaiEngine::encode, py::arg("text"), py::arg("add_special") = false, py::arg("parse_special") = true)
        .def("encode_batch", &BonsaiEngine::encode_batch, py::arg("texts"), py::arg("add_special") = false, py::arg("parse_special") = true)
        .def("decode", &BonsaiEngine::decode, py::arg("ids"), py::arg("skip_special") = true)
        .def("output_norm_weight_copy", &BonsaiEngine::output_norm_weight_copy, py::arg("out_ptr"), py::arg("stream_ptr"), gil_release())
        .def("forward_taps_raw", &BonsaiEngine::forward_taps_raw,
             py::arg("token_ids"), py::arg("tap_layers"), py::arg("pos_offset"), py::arg("seq_id"), py::arg("use_cache"),
             py::arg("compute_logits"), py::arg("logits_to_keep"), py::arg("out_is_bf16"), py::arg("out_taps_ptr"), py::arg("out_logits_ptr"),
             gil_release())
        .def("forward_taps_batch_raw", &BonsaiEngine::forward_taps_batch_raw,
             py::arg("token_ids_list"), py::arg("seq_ids"), py::arg("pos_offsets"), py::arg("tap_layers"), py::arg("use_cache"),
             py::arg("compute_logits"), py::arg("logits_to_keep"), py::arg("out_is_bf16"), py::arg("out_taps_ptr"), py::arg("out_logits_ptr"),
             gil_release())
        .def("native_logits_raw", &BonsaiEngine::native_logits_raw,
             py::arg("token_ids"), py::arg("pos_offset"), py::arg("seq_id"), py::arg("use_cache"), py::arg("out_logits_ptr"), gil_release())
        .def("capture_input_embed_raw", &BonsaiEngine::capture_input_embed_raw, py::arg("token_ids"), py::arg("out_ptr"), gil_release())
        .def("lm_head_fwd_raw", &BonsaiEngine::lm_head_fwd_raw,
             py::arg("x_ptr"), py::arg("M"), py::arg("in_is_bf16"), py::arg("out_ptr"), py::arg("stream_ptr"), gil_release())
        .def("lm_head_bwd_input_raw", &BonsaiEngine::lm_head_bwd_input_raw,
             py::arg("grad_logits_ptr"), py::arg("M"), py::arg("in_is_bf16"), py::arg("out_ptr"), py::arg("stream_ptr"), gil_release())
        .def("embed_ids_raw", &BonsaiEngine::embed_ids_raw,
             py::arg("ids_ptr"), py::arg("T"), py::arg("is_gpu_ptr"), py::arg("out_ptr"), py::arg("stream_ptr"), gil_release())
        .def("score_tokens_raw", &BonsaiEngine::score_tokens_raw,
             py::arg("token_ids"), py::arg("positions"), py::arg("seq_id"), py::arg("use_cache"), py::arg("out_nll_ptr"), py::arg("stream_ptr"),
             gil_release())
        .def("cache_clear", &BonsaiEngine::cache_clear, py::arg("seq_id"))
        .def("cache_copy", &BonsaiEngine::cache_copy, py::arg("src_seq_id"), py::arg("dst_seq_id"))
        .def("cache_trim", &BonsaiEngine::cache_trim, py::arg("seq_id"), py::arg("pos_min"))
        .def("state_save_bytes", [](BonsaiEngine & e, int seq_id) {
            std::string s;
            {
                py::gil_scoped_release rel;
                s = e.state_save_bytes(seq_id);
            }
            return py::bytes(s);
        }, py::arg("seq_id"))
        .def("state_restore_bytes", [](BonsaiEngine & e, int seq_id, const py::bytes & data) {
            std::string s = data;
            py::gil_scoped_release rel;
            e.state_restore_bytes(seq_id, s);
        }, py::arg("seq_id"), py::arg("data"))
        .def("gdn_states_get", [](BonsaiEngine & e, int seq_id) {
            std::vector<GdnLayerState> st;
            {
                py::gil_scoped_release rel;
                st = e.gdn_states_get(seq_id);
            }
            py::list out;
            for (const auto & s : st) {
                py::dict d;
                d["layer"]           = s.layer;
                d["conv"]            = py::bytes(s.conv);
                d["conv_shape"]      = s.conv_shape;
                d["recurrent"]       = py::bytes(s.recurrent);
                d["recurrent_shape"] = s.recurrent_shape;
                d["dtype"]           = s.dtype;
                out.append(d);
            }
            return out;
        }, py::arg("seq_id"))
        .def("gdn_states_set", [](BonsaiEngine & e, int seq_id, const py::list & states, int pos) {
            std::vector<GdnLayerInput> in;
            py::list keep;
            for (const auto & item : states) {
                py::dict d = py::reinterpret_borrow<py::dict>(item);
                GdnLayerInput li;
                li.layer = d["layer"].cast<int>();
                read_state_value(d["conv"], li.conv_host, li.conv_dev, li.conv_size, keep, "conv", li.layer);
                read_state_value(d["recurrent"], li.recurrent_host, li.recurrent_dev, li.recurrent_size, keep, "recurrent", li.layer);
                // a device pointer carries its size in "conv_nbytes" / "recurrent_nbytes"
                if (li.conv_dev) {
                    li.conv_size = d.contains("conv_nbytes") ? d["conv_nbytes"].cast<size_t>() : 0;
                }
                if (li.recurrent_dev) {
                    li.recurrent_size = d.contains("recurrent_nbytes") ? d["recurrent_nbytes"].cast<size_t>() : 0;
                }
                in.push_back(li);
            }
            py::gil_scoped_release rel;
            e.gdn_states_set(seq_id, in, pos);
        }, py::arg("seq_id"), py::arg("states"), py::arg("pos") = -1)
        .def_readonly("n_embd", &BonsaiEngine::n_embd)
        .def_readonly("n_layer", &BonsaiEngine::n_layer)
        .def_readonly("n_vocab", &BonsaiEngine::n_vocab)
        .def_readonly("n_ctx", &BonsaiEngine::user_n_ctx)
        .def_readonly("n_batch", &BonsaiEngine::user_n_batch)
        .def_readonly("n_ubatch", &BonsaiEngine::user_n_ubatch)
        .def_readonly("n_seq_max", &BonsaiEngine::user_n_seq_max)
        .def_readonly("scratch_seq_id", &BonsaiEngine::scratch_seq_id)
        .def_readonly("device", &BonsaiEngine::device)
        .def_readonly("norm_eps", &BonsaiEngine::norm_eps)
        .def_readonly("pad_token_id", &BonsaiEngine::pad_token_id)
        .def_readonly("eos_token_id", &BonsaiEngine::eos_token_id)
        .def_readonly("bos_token_id", &BonsaiEngine::bos_token_id)
        .def_readonly("layer_types", &BonsaiEngine::layer_types)
        .def_readonly("full_attn_layers", &BonsaiEngine::full_attn_layers)
        .def_readonly("gdn_layers", &BonsaiEngine::gdn_layers)
        .def_readonly("lm_head_weight_name", &BonsaiEngine::lm_head_weight_name)
        .def_readonly("lm_head_weight_type", &BonsaiEngine::lm_head_weight_type)
        .def_readonly("tok_embd_weight_type", &BonsaiEngine::tok_embd_weight_type)
        .def_readonly("last_lm_head_eval_count", &BonsaiEngine::last_lm_head_eval_count)
        .def_property_readonly("scratch_bytes", &BonsaiEngine::scratch_bytes)
        .def_property_readonly("signs_embd_ptr", [](const BonsaiEngine & e) { return (uint64_t) (uintptr_t) e.signs_embd_device(); })
        .def_property_readonly("metadata", [](const BonsaiEngine & e) {
            py::dict d;
            for (const auto & kv : e.metadata) {
                d[py::str(kv.first)] = py::cast(kv.second);
            }
            return d;
        })
        .def_property_readonly("prism_hadamard", [](const BonsaiEngine & e) { return hadamard_dict(e.hadamard); })
        .def_property_readonly("gdn_state_shapes", [](const BonsaiEngine & e) {
            py::list out;
            for (const auto & s : e.gdn_state_shapes) {
                py::dict d;
                d["layer"]           = s.layer;
                d["conv_shape"]      = s.conv_shape;
                d["conv_dtype"]      = "f32";
                d["recurrent_shape"] = s.recurrent_shape;
                d["recurrent_dtype"] = "f32";
                out.append(d);
            }
            return out;
        });

    // standalone kernels, for tests
    m.def("hadamard_transform_raw", [](uint64_t in_ptr, bool in_is_bf16, uint64_t out_ptr, uint64_t signs_ptr, int64_t n_rows, int64_t n_embd,
                                       int block_size, bool forward, uint64_t stream_ptr) {
        bb_hadamard_transform((const void *) (uintptr_t) in_ptr, in_is_bf16, (float *) (uintptr_t) out_ptr, (const float *) (uintptr_t) signs_ptr,
                              n_rows, n_embd, block_size, forward, as_stream(stream_ptr));
    }, py::arg("in_ptr"), py::arg("in_is_bf16"), py::arg("out_ptr"), py::arg("signs_ptr"), py::arg("n_rows"), py::arg("n_embd"),
       py::arg("block_size"), py::arg("forward"), py::arg("stream_ptr"), gil_release());

    m.def("rms_norm_raw", [](uint64_t x_ptr, uint64_t w_ptr, uint64_t y_ptr, int64_t n_rows, int64_t D, float eps, uint64_t stream_ptr) {
        bb_rms_norm_f32((const float *) (uintptr_t) x_ptr, (const float *) (uintptr_t) w_ptr, (float *) (uintptr_t) y_ptr, n_rows, D, eps, as_stream(stream_ptr));
    }, py::arg("x_ptr"), py::arg("w_ptr"), py::arg("y_ptr"), py::arg("n_rows"), py::arg("D"), py::arg("eps"), py::arg("stream_ptr"), gil_release());

    m.def("cross_entropy_nll_raw", [](uint64_t logits_ptr, int64_t B, int64_t V, uint64_t targets_ptr, uint64_t out_ptr, uint64_t stream_ptr) {
        bb_cross_entropy_nll_f32((const float *) (uintptr_t) logits_ptr, B, V, (const int32_t *) (uintptr_t) targets_ptr, (float *) (uintptr_t) out_ptr, as_stream(stream_ptr));
    }, py::arg("logits_ptr"), py::arg("B"), py::arg("V"), py::arg("targets_ptr"), py::arg("out_ptr"), py::arg("stream_ptr"), gil_release());

    m.def("dequant_rows_raw", [](uint64_t w_ptr, int type, size_t row_stride, int64_t row0, int64_t n_rows, int64_t K, uint64_t out_ptr, uint64_t stream_ptr) {
        bb_dequant_rows_f32((const void *) (uintptr_t) w_ptr, (ggml_type) type, row_stride, row0, n_rows, K, (float *) (uintptr_t) out_ptr, as_stream(stream_ptr));
    }, py::arg("w_ptr"), py::arg("type"), py::arg("row_stride"), py::arg("row0"), py::arg("n_rows"), py::arg("K"), py::arg("out_ptr"), py::arg("stream_ptr"),
       gil_release());

    m.def("q2_0_gemv_raw", [](uint64_t w_ptr, size_t row_stride, uint64_t x_ptr, int64_t V, int64_t K, uint64_t out_ptr, uint64_t stream_ptr) {
        bb_q2_0_gemv_f32((const void *) (uintptr_t) w_ptr, row_stride, (const float *) (uintptr_t) x_ptr, V, K, (float *) (uintptr_t) out_ptr, as_stream(stream_ptr));
    }, py::arg("w_ptr"), py::arg("row_stride"), py::arg("x_ptr"), py::arg("V"), py::arg("K"), py::arg("out_ptr"), py::arg("stream_ptr"), gil_release());

    m.attr("GGML_TYPE_F32")  = (int) GGML_TYPE_F32;
    m.attr("GGML_TYPE_F16")  = (int) GGML_TYPE_F16;
    m.attr("GGML_TYPE_BF16") = (int) GGML_TYPE_BF16;
    m.attr("GGML_TYPE_Q2_0") = (int) GGML_TYPE_Q2_0;
    m.attr("GGML_TYPE_Q4_0") = (int) GGML_TYPE_Q4_0;
    m.attr("GGML_TYPE_Q8_0") = (int) GGML_TYPE_Q8_0;
    m.attr("GGML_TYPE_Q6_K") = (int) GGML_TYPE_Q6_K;
}
