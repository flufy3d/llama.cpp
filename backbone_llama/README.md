# backbone_llama

Run the Ternary-Bonsai-2 (Qwen3.5 hybrid GDN + attention, Q2_0) GGUF models from PyTorch as a frozen backbone. You get:

- hidden-state taps from any layer, written straight into torch tensors
- an exact f32 `lm_head` forward and input gradient (`lm_head_fwd` / `lm_head_bwd_input`) with the Prism Hadamard rotation and Q2_0 dequant
- `embed_ids`, the native llama.cpp logits, scoring helpers
- multi-sequence KV + GDN cache control: copy, save / restore, read / write GDN states

## Architecture

- A thin C++/CUDA layer (`src/engine.cpp`, `src/kernels.cu`) over upstream llama.cpp, linked to the shared `libllama` / `libggml*` from `../build/bin`.
- Python binding with pybind11 (`src/bindings.cpp`). The extension does not link libtorch. Tensors cross the boundary as raw device pointers plus a CUDA stream handle, so any torch build with the same CUDA major version works.
- No dependency on the PrismML fork. The upstream hooks it needs (CUDA stream getter, backend getter, model tensor lookup, skip the `lm_head` when a ubatch has no outputs) are in `patches/0001-backbone-hooks.patch` (7 files, 18 added lines).
- Taps are read with the `cb_eval` graph callback on the llama.cpp CUDA stream and scattered into the output tensor on the device. When only taps are requested, the `lm_head` matmul is skipped (`engine.last_lm_head_eval_count == 0`).

## Build

```bash
# llama.cpp (shared, CUDA, no CUDA graphs) + extension
./backbone_llama/build.sh                       # CUDA_ARCH=120 by default
SKIP_LLAMA_BUILD=1 ./backbone_llama/build.sh    # reuse an existing ./build
```

The same steps with explicit CMake commands:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DBUILD_SHARED_LIBS=ON -DGGML_CUDA_GRAPHS=OFF -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF
cmake --build build --config Release

cmake -S backbone_llama -B backbone_llama/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_BUILD_DIR=$PWD/build \
      -DPython3_EXECUTABLE=$(command -v python3)
cmake --build backbone_llama/build --config Release
```

The extension `_backbone_llama*.so` is written to `backbone_llama/python/backbone_llama/`.

* `LLAMA_BUILD_APP=OFF` is required: the unified `llama` binary links the server/CLI impl
  libraries, which `LLAMA_BUILD_SERVER=OFF` does not build.
* The extension is built for the interpreter that runs CMake's `FindPython3`.  Use
  `-DPython3_EXECUTABLE=/usr/bin/python3` (or `PYTHON_EXECUTABLE=... ./backbone_llama/build.sh`)
  when the default `python3` is not the interpreter that will import it.  A stale
  `backbone_llama/build/CMakeCache.txt` keeps the old interpreter; delete it after switching.

## Import and runtime environment

```bash
export PYTHONPATH=/path/to/llama.cpp/backbone_llama/python
python3 -c "import backbone_llama; print(backbone_llama.__file__)"
```

- `LD_LIBRARY_PATH` is not needed. The RPATH of the extension has `<LLAMA_BUILD_DIR>/bin`, `$ORIGIN/../../../build/bin` and the CUDA toolkit lib dir. If you move the llama.cpp build, rebuild or set `LD_LIBRARY_PATH`.
- Optional install (packages the prebuilt `.so`, it does not compile): `pip install -e backbone_llama` or `pip wheel backbone_llama`.
- Without `PYTHONPATH` and without an install, `import backbone_llama` fails (as expected).

## Usage

```python
import torch
import backbone_llama as bl

eng = bl.BonsaiEngine("Ternary-Bonsai-2-9B-Q2_0.gguf", n_ctx=1024, n_seq_max=4, n_batch=1024, n_ubatch=512)
ids = eng.encode("Hello world", add_special=False)
L = eng.n_layer - 1

# pre-allocated outputs: llama.cpp writes into them directly (zero copy)
taps = torch.empty((2, len(ids), eng.n_embd), dtype=torch.bfloat16, device="cuda")
eng.forward_taps(ids, tap_layers=[15, L], dtype=torch.bfloat16, use_cache=False, out_taps=taps)

# final norm + lm_head on the current torch stream
x = bl.rms_norm(taps[1].float().contiguous(), eng.output_norm_weight(), eng.rms_norm_eps)
logits = eng.lm_head_fwd(x)                  # [T, n_vocab] f32
grad_x = eng.lm_head_bwd_input(torch.randn_like(logits))   # exact adjoint of lm_head_fwd

# optional: put torch work on the llama.cpp stream itself
s = torch.cuda.ExternalStream(eng.cuda_stream())
with torch.cuda.stream(s):
    y = eng.embed_ids(ids)                   # kernels run on the current (external) stream

# incremental decode with the hybrid cache
eng.cache_clear(0)
out = eng.forward_taps(ids, [L], pos_offset=0, seq_id=0, use_cache=True)
eng.cache_copy(0, 1)                         # fork the prefix (KV + GDN)
st = eng.state_save(0)                       # bytes, can go to any slot with state_restore
eng.close()
```

Stream rules: methods that run llama.cpp (`forward_taps*`, `native_logits`, `capture_input_embed`) make the llama.cpp stream wait for the current torch stream, and the current torch stream wait for the llama.cpp stream on exit. Their outputs are also recorded for the caching allocator. Kernel methods (`lm_head_*`, `embed_ids`, `rms_norm`) run on the current torch stream, or on `stream=` if you give one. A host sync is never needed between them.

## Rebase on upstream

The only change to llama.cpp is the hook patch. Keep it as a single commit (<= 20 lines) under the `backbone_llama/` commits:

```bash
git fetch upstream
git checkout backbone
git rebase upstream/master          # the hook commit is small, conflicts are rare and local
# or rebuild the branch from scratch:
git checkout -B backbone upstream/master
git apply backbone_llama/patches/0001-backbone-hooks.patch && git commit -am "backbone hooks"
# regenerate the patch after a conflict fix:
git diff upstream/master -- ggml src include > backbone_llama/patches/0001-backbone-hooks.patch
```

After the rebase, rebuild with `./backbone_llama/build.sh` and run the verification below.

## Verification

```bash
PYTHONPATH=$PWD/backbone_llama/python /usr/bin/python3 backbone_llama/tests/verify_backbone_llama.py \
    --report /tmp/verify_backbone_llama_report.json
```

Model paths are found in `~/.cache/huggingface/hub` (or pass `--model-9b/--model-4b/--model-27b`, `--hf-tokenizer`, `--llama-completion`, `--bonsai4b-npz`). Use `--skip bench,27b` for a quick run. The script checks:

- 152 tokenizer probes against the HF Qwen3.5 tokenizer
- 9B / 4B / 27B logits and embedding alignment (raw and Q8_1-matched)
- 32-step greedy decoding against `llama-completion`
- directional finite-difference check of `lm_head_bwd_input`
- hybrid cache consistency, `cache_copy`, `state_save` / `state_restore`, GDN states and `cache_trim`
- VRAM and throughput
- importability and `ldd`
- stream race and tensor lifetime regressions

Each row is PASS, FAIL, info, or MISS*. MISS* means the threshold is missed for a cause that is measured and given in the row note.

## Known limitations

- `cache_trim`: only the KV (attention) layers can be cut at any position. The GDN recurrent layers keep only the final state, so `cache_trim(seq, pos)` inside the sequence raises `RuntimeError`, and the cache is not changed. Replay the prefix, or use `cache_copy` / `state_save` + `state_restore` at the fork point.
- `lm_head_fwd` vs `native_logits`: the ggml-cuda Q2_0 MMQ / MMVQ kernels quantize the activations to 8-bit Q8_1 (block 32) before the dot product. This gives about 0.03 to 0.06 max_abs against exact f32 (cosine 0.999998, same argmax). `lm_head_fwd` keeps f32 activations, so `lm_head_fwd` and `lm_head_bwd_input` are exact linear adjoints. When the same Q8_1 rounding is applied in torch, the match is about 1e-5. Rarely, an element on an exact .5 rounding tie flips by one step, because ggml-cuda is built with fast math. The verify script finds and reports these.
- llama.cpp numerics depend on the batch width: ggml-cuda selects kernels by the number of tokens in the ubatch. A 48-token prefill differs from the first 48 rows of a 64-token pass (up to about 1.3 abs on the last-layer hidden state, with or without the cache). Cached and uncached results are identical when the shapes are the same (see the `n_ubatch=1` cache check).
- `GGML_CUDA_GRAPHS=OFF` is required: the `cb_eval` tap callback does not work with CUDA graph capture.
- `score_batch` uses `forward_taps_batch` with `use_cache=False` on slots `0 .. n_seq_max-1`, so it clears those slots.
- WSL2: do not use `nvidia-smi` for memory numbers. Use `engine.memory_usage()` and `torch.cuda.mem_get_info()`.
