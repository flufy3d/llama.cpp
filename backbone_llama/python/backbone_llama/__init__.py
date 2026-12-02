"""Thin torch wrapper over the _backbone_llama extension.

Work enqueued by llama.cpp runs on its own CUDA stream (engine.cuda_stream()).
Methods that let llama.cpp write into torch tensors order that stream after the
current torch stream on entry and make the current torch stream wait on it on
exit, so results are ready on the current torch stream without a host sync.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch

from . import _backbone_llama

__all__ = ["BonsaiEngine", "rms_norm"]

_STATE_DTYPES = {
    "f32": torch.float32,
    "f16": torch.float16,
    "bf16": torch.bfloat16,
}

_SCORE_CHUNK = 64


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, out: torch.Tensor | None = None,
             stream: int | None = None) -> torch.Tensor:
    """y = x * rsqrt(mean(x^2, -1) + eps) * weight over the last dim; f32 contiguous CUDA tensors, runs on `stream`."""
    for name, t in (("x", x), ("weight", weight)):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if not t.is_cuda or t.dtype != torch.float32 or not t.is_contiguous():
            raise ValueError(f"{name} must be a contiguous float32 CUDA tensor")
    if x.dim() < 1 or x.dim() > 3:
        raise ValueError(f"x must be 1D, 2D or 3D, got shape {tuple(x.shape)}")
    D = x.shape[-1]
    if weight.dim() != 1 or weight.shape[0] != D:
        raise ValueError(f"weight must have shape [{D}], got {tuple(weight.shape)}")
    if weight.device != x.device:
        raise ValueError(f"weight is on {weight.device}, expected {x.device}")
    if out is None:
        out = torch.empty_like(x)
    elif (tuple(out.shape) != tuple(x.shape) or out.dtype != torch.float32 or out.device != x.device
          or not out.is_contiguous()):
        raise ValueError(f"out must be a contiguous float32 tensor of shape {tuple(x.shape)} on {x.device}")
    n_rows = x.numel() // D if D > 0 else 0
    if n_rows > 0:
        sp = torch.cuda.current_stream(x.device).cuda_stream if stream is None else int(stream)
        _backbone_llama.rms_norm_raw(x.data_ptr(), weight.data_ptr(), out.data_ptr(), n_rows, D, float(eps), sp)
    return out


def _as_id_list(ids) -> list[int]:
    if isinstance(ids, torch.Tensor):
        if ids.dim() != 1:
            raise ValueError(f"expected a 1D tensor of token ids, got shape {tuple(ids.shape)}")
        return ids.detach().cpu().to(torch.int32).tolist()
    return [int(i) for i in ids]


class BonsaiEngine:
    def __init__(
        self,
        gguf_path: str,
        n_ctx: int = 8192,
        n_batch: int = 1024,
        n_seq_max: int = 4,
        n_gpu_layers: int = 99,
        flash_attn: bool = True,
        n_ubatch: int = 512,
        device: int = 0,
    ):
        self._device = torch.device(f"cuda:{device}")
        self._eng = _backbone_llama.BonsaiEngine(
            gguf_path,
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_seq_max=n_seq_max,
            n_gpu_layers=n_gpu_layers,
            flash_attn=flash_attn,
            n_ubatch=n_ubatch,
            device=device,
        )
        self._ext_stream = torch.cuda.ExternalStream(self._eng.cuda_stream(), device=self._device)
        self._guard_stream = torch.cuda.Stream(device=self._device)
        self._norm_w: torch.Tensor | None = None

    # lifecycle

    def __enter__(self) -> "BonsaiEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._eng is not None and self._eng.is_open:
            self._eng.close()
        self._norm_w = None

    # info

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def n_layer(self) -> int:
        return int(self._eng.n_layer)

    @property
    def n_embd(self) -> int:
        return int(self._eng.n_embd)

    @property
    def n_vocab(self) -> int:
        return int(self._eng.n_vocab)

    @property
    def n_seq_max(self) -> int:
        return int(self._eng.n_seq_max)

    @property
    def eos_token_id(self) -> int | None:
        return None if self._eng.eos_token_id < 0 else int(self._eng.eos_token_id)

    @property
    def bos_token_id(self) -> int | None:
        return None if self._eng.bos_token_id < 0 else int(self._eng.bos_token_id)

    @property
    def pad_token_id(self) -> int | None:
        return None if self._eng.pad_token_id < 0 else int(self._eng.pad_token_id)

    @property
    def full_attn_layers(self) -> list[int]:
        return list(self._eng.full_attn_layers)

    @property
    def layer_types(self) -> list[str]:
        return list(self._eng.layer_types)

    @property
    def gdn_layers(self) -> list[int]:
        return list(self._eng.gdn_layers)

    @property
    def gdn_state_shapes(self) -> list[dict]:
        return self._eng.gdn_state_shapes

    @property
    def rms_norm_eps(self) -> float:
        return float(self._eng.norm_eps)

    @property
    def metadata(self) -> dict:
        return self._eng.metadata

    @property
    def last_lm_head_eval_count(self) -> int:
        return int(self._eng.last_lm_head_eval_count)

    def cuda_stream(self) -> int:
        return int(self._eng.cuda_stream())

    def memory_usage(self) -> dict:
        return self._eng.memory_usage()

    def seq_n_past(self, seq_id: int) -> int:
        return int(self._eng.seq_n_past(seq_id))

    # stream handoff

    def _cur_stream(self) -> torch.cuda.Stream:
        return torch.cuda.current_stream(self._device)

    def _enter_llama(self) -> None:
        self._ext_stream.wait_stream(self._cur_stream())

    def _leave_llama(self) -> None:
        self._cur_stream().wait_stream(self._ext_stream)

    def _record(self, *ts: torch.Tensor | None) -> None:
        # keeps the caching allocator from reusing outputs while the llama stream may still write them.
        # the record goes to a torch-owned stream that waits on the llama stream: a tensor recorded on the
        # llama stream itself would raise when freed after close() destroyed that stream
        self._guard_stream.wait_stream(self._ext_stream)
        for t in ts:
            if t is not None:
                t.record_stream(self._guard_stream)

    def _stream_ptr(self, stream: int | None) -> int:
        return self._cur_stream().cuda_stream if stream is None else int(stream)

    # validation

    def _check_out(self, t: torch.Tensor, shape: Sequence[int], dtype: torch.dtype, name: str) -> None:
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tuple(t.shape) != tuple(shape):
            raise ValueError(f"{name} has shape {tuple(t.shape)}, expected {tuple(shape)}")
        if t.dtype != dtype:
            raise ValueError(f"{name} has dtype {t.dtype}, expected {dtype}")
        if t.device != self._device:
            raise ValueError(f"{name} is on {t.device}, expected {self._device}")
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    def _out(self, out: torch.Tensor | None, shape: Sequence[int], dtype: torch.dtype, name: str) -> torch.Tensor:
        if out is None:
            return torch.empty(tuple(shape), dtype=dtype, device=self._device)
        self._check_out(out, shape, dtype, name)
        return out

    def _check_in(self, x: torch.Tensor, width: int, name: str) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if x.dim() != 2 or x.shape[1] != width:
            raise ValueError(f"{name} must have shape [M, {width}], got {tuple(x.shape)}")
        if x.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"{name} must be float32 or bfloat16, got {x.dtype}")
        if x.device != self._device:
            raise ValueError(f"{name} is on {x.device}, expected {self._device}")
        if not x.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        return x

    @staticmethod
    def _taps_dtype(dtype: torch.dtype) -> bool:
        if dtype == torch.float32:
            return False
        if dtype == torch.bfloat16:
            return True
        raise ValueError(f"dtype must be torch.float32 or torch.bfloat16, got {dtype}")

    # tokenizer

    def encode(self, text: str, add_special: bool = False, parse_special: bool = True) -> list[int]:
        return self._eng.encode(text, add_special, parse_special)

    def encode_batch(self, texts: Sequence[str], add_special: bool = False, parse_special: bool = True) -> list[list[int]]:
        return self._eng.encode_batch(list(texts), add_special, parse_special)

    def decode(self, ids, skip_special: bool = True) -> str:
        return self._eng.decode(_as_id_list(ids), skip_special)

    # weights

    def output_norm_weight(self, out: torch.Tensor | None = None, stream: int | None = None) -> torch.Tensor:
        """f32 [n_embd] output_norm weight; without `out` a cached tensor is returned (do not modify it)."""
        n = self.n_embd
        if out is None:
            if self._norm_w is None:
                w = torch.empty(n, dtype=torch.float32, device=self._device)
                self._eng.output_norm_weight_copy(w.data_ptr(), self._stream_ptr(stream))
                self._norm_w = w
            return self._norm_w
        self._check_out(out, (n,), torch.float32, "out")
        self._eng.output_norm_weight_copy(out.data_ptr(), self._stream_ptr(stream))
        return out

    # forward

    def forward_taps(
        self,
        token_ids,
        tap_layers: Sequence[int],
        pos_offset: int = 0,
        seq_id: int = 0,
        use_cache: bool = True,
        compute_logits: bool = False,
        logits_to_keep=None,
        dtype: torch.dtype = torch.float32,
        out_taps: torch.Tensor | None = None,
        out_logits: torch.Tensor | None = None,
    ) -> dict:
        ids = _as_id_list(token_ids)
        taps = [int(i) for i in tap_layers]
        T = len(ids)
        is_bf16 = self._taps_dtype(dtype)
        out_taps = self._out(out_taps, (len(taps), T, self.n_embd), dtype, "out_taps")

        keep: list[int] = []
        logits_ptr = 0
        if compute_logits:
            keep = list(range(T)) if logits_to_keep is None else _as_id_list(logits_to_keep)
            if len(keep) == 0:
                raise ValueError("logits_to_keep is empty")
            out_logits = self._out(out_logits, (len(keep), self.n_vocab), torch.float32, "out_logits")
            logits_ptr = out_logits.data_ptr()

        self._enter_llama()
        try:
            self._eng.forward_taps_raw(ids, taps, pos_offset, seq_id, use_cache, compute_logits, keep, is_bf16,
                                       out_taps.data_ptr(), logits_ptr)
        finally:
            self._leave_llama()
        self._record(out_taps, out_logits if compute_logits else None)

        res = {"taps": out_taps}
        if compute_logits:
            res["logits"] = out_logits
        return res

    def forward_taps_batch(
        self,
        token_ids: Sequence,
        seq_ids: Sequence[int],
        pos_offsets: Sequence[int],
        tap_layers: Sequence[int],
        use_cache: bool = False,
        compute_logits: bool = False,
        logits_to_keep=None,
        dtype: torch.dtype = torch.float32,
        out_taps: torch.Tensor | None = None,
        out_logits: torch.Tensor | None = None,
    ) -> dict:
        """Batched forward over several sequences. With use_cache=False the caches of seq_ids are cleared."""
        id_lists = [_as_id_list(t) for t in token_ids]
        sids = [int(s) for s in seq_ids]
        offs = [int(p) for p in pos_offsets]
        taps = [int(i) for i in tap_layers]
        is_bf16 = self._taps_dtype(dtype)

        lens = [len(x) for x in id_lists]
        cu = [0]
        for n in lens:
            cu.append(cu[-1] + n)
        sum_T = cu[-1]
        cu_seqlens = torch.tensor(cu, dtype=torch.int32)

        out_taps = self._out(out_taps, (len(taps), sum_T, self.n_embd), dtype, "out_taps")

        keep: list[int] = []
        logits_ptr = 0
        if compute_logits:
            keep = list(range(sum_T)) if logits_to_keep is None else _as_id_list(logits_to_keep)
            if len(keep) == 0:
                raise ValueError("logits_to_keep is empty")
            out_logits = self._out(out_logits, (len(keep), self.n_vocab), torch.float32, "out_logits")
            logits_ptr = out_logits.data_ptr()

        self._enter_llama()
        try:
            self._eng.forward_taps_batch_raw(id_lists, sids, offs, taps, use_cache, compute_logits, keep, is_bf16,
                                             out_taps.data_ptr(), logits_ptr)
        finally:
            self._leave_llama()
        self._record(out_taps, out_logits if compute_logits else None)

        res = {"taps": out_taps, "cu_seqlens": cu_seqlens}
        if compute_logits:
            res["logits"] = out_logits
        return res

    def native_logits(self, token_ids, pos_offset: int = 0, seq_id: int = 0, use_cache: bool = False,
                      out: torch.Tensor | None = None) -> torch.Tensor:
        ids = _as_id_list(token_ids)
        out = self._out(out, (len(ids), self.n_vocab), torch.float32, "out")
        self._enter_llama()
        try:
            self._eng.native_logits_raw(ids, pos_offset, seq_id, use_cache, out.data_ptr())
        finally:
            self._leave_llama()
        self._record(out)
        return out

    def capture_input_embed(self, token_ids, out: torch.Tensor | None = None) -> torch.Tensor:
        ids = _as_id_list(token_ids)
        out = self._out(out, (len(ids), self.n_embd), torch.float32, "out")
        self._enter_llama()
        try:
            self._eng.capture_input_embed_raw(ids, out.data_ptr())
        finally:
            self._leave_llama()
        self._record(out)
        return out

    # lm_head / embedding kernels (run on `stream`, default: current torch stream)

    def lm_head_fwd(self, x: torch.Tensor, out: torch.Tensor | None = None, stream: int | None = None) -> torch.Tensor:
        squeeze = x.dim() == 1
        if squeeze:
            x = x.unsqueeze(0)
        self._check_in(x, self.n_embd, "x")
        M = x.shape[0]
        if out is not None and squeeze and out.dim() == 1:
            out = out.unsqueeze(0)
        out = self._out(out, (M, self.n_vocab), torch.float32, "out")
        self._eng.lm_head_fwd_raw(x.data_ptr(), M, x.dtype == torch.bfloat16, out.data_ptr(), self._stream_ptr(stream))
        return out.squeeze(0) if squeeze else out

    def lm_head_bwd_input(self, grad_logits: torch.Tensor, out: torch.Tensor | None = None,
                          stream: int | None = None) -> torch.Tensor:
        squeeze = grad_logits.dim() == 1
        if squeeze:
            grad_logits = grad_logits.unsqueeze(0)
        self._check_in(grad_logits, self.n_vocab, "grad_logits")
        M = grad_logits.shape[0]
        if out is not None and squeeze and out.dim() == 1:
            out = out.unsqueeze(0)
        out = self._out(out, (M, self.n_embd), torch.float32, "out")
        self._eng.lm_head_bwd_input_raw(grad_logits.data_ptr(), M, grad_logits.dtype == torch.bfloat16, out.data_ptr(),
                                        self._stream_ptr(stream))
        return out.squeeze(0) if squeeze else out

    def embed_ids(self, ids, out: torch.Tensor | None = None, stream: int | None = None) -> torch.Tensor:
        if isinstance(ids, torch.Tensor):
            if ids.dim() != 1:
                raise ValueError(f"ids must be 1D, got shape {tuple(ids.shape)}")
            if ids.is_cuda and ids.device != self._device:
                raise ValueError(f"ids is on {ids.device}, expected {self._device}")
            t = ids.detach().to(torch.int32).contiguous()
        else:
            t = torch.tensor([int(i) for i in ids], dtype=torch.int32)
        T = t.numel()
        out = self._out(out, (T, self.n_embd), torch.float32, "out")
        if T > 0:
            # a host buffer is staged by cudaMemcpyAsync before the call returns
            self._eng.embed_ids_raw(t.data_ptr(), T, t.is_cuda, out.data_ptr(), self._stream_ptr(stream))
        return out

    # scoring

    def score_tokens(self, token_ids, positions=None, seq_id: int = 0, use_cache: bool = False,
                     out: torch.Tensor | None = None) -> torch.Tensor:
        """out[k] = -log p(token_ids[positions[k]] | token_ids[:positions[k]])."""
        ids = _as_id_list(token_ids)
        pos = list(range(1, len(ids))) if positions is None else _as_id_list(positions)
        out = self._out(out, (len(pos),), torch.float32, "out")
        if len(pos) == 0:
            return out
        self._eng.score_tokens_raw(ids, pos, seq_id, use_cache, out.data_ptr(), self._cur_stream().cuda_stream)
        return out

    def score_batch(self, sequences: Sequence, out: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token NLL for each sequence, padded with zeros: out[b, k] scores sequences[b][k + 1].

        Runs forward_taps_batch on seq ids [0, n_seq_max) without cache, which clears those sequences.
        """
        seqs = [_as_id_list(s) for s in sequences]
        B = len(seqs)
        if B == 0:
            raise ValueError("sequences is empty")
        max_T = max(len(s) for s in seqs)
        width = max(0, max_T - 1)
        lengths = torch.tensor([max(0, len(s) - 1) for s in seqs], dtype=torch.int32)
        if out is None:
            out = torch.zeros((B, width), dtype=torch.float32, device=self._device)
        else:
            self._check_out(out, (B, width), torch.float32, "out")
            out.zero_()
        if width == 0:
            return out, lengths

        cur = self._cur_stream()
        sp = cur.cuda_stream
        D, V = self.n_embd, self.n_vocab
        w = self.output_norm_weight()
        eps = self.rms_norm_eps
        last = self.n_layer - 1
        y = torch.empty((_SCORE_CHUNK, D), dtype=torch.float32, device=self._device)
        logits = torch.empty((_SCORE_CHUNK, V), dtype=torch.float32, device=self._device)

        todo = [b for b in range(B) if len(seqs[b]) >= 2]
        n_seq = self.n_seq_max
        for c0 in range(0, len(todo), n_seq):
            chunk = todo[c0:c0 + n_seq]
            inputs = [seqs[b][:-1] for b in chunk]
            targets = torch.tensor([t for b in chunk for t in seqs[b][1:]], dtype=torch.int32, device=self._device)
            res = self.forward_taps_batch(inputs, list(range(len(chunk))), [0] * len(chunk), [last], use_cache=False)
            h = res["taps"][0]
            rows = h.shape[0]
            nll = torch.empty(rows, dtype=torch.float32, device=self._device)
            for r0 in range(0, rows, _SCORE_CHUNK):
                m = min(_SCORE_CHUNK, rows - r0)
                _backbone_llama.rms_norm_raw(h[r0].data_ptr(), w.data_ptr(), y.data_ptr(), m, D, eps, sp)
                self._eng.lm_head_fwd_raw(y.data_ptr(), m, False, logits.data_ptr(), sp)
                _backbone_llama.cross_entropy_nll_raw(logits.data_ptr(), m, V, targets[r0].data_ptr(), nll[r0].data_ptr(), sp)
            cu = res["cu_seqlens"].tolist()
            for i, b in enumerate(chunk):
                out[b, : cu[i + 1] - cu[i]] = nll[cu[i]:cu[i + 1]]
        return out, lengths

    # cache and state

    def cache_clear(self, seq_id: int = -1) -> None:
        self._eng.cache_clear(seq_id)

    def cache_copy(self, src_seq_id: int, dst_seq_id: int) -> None:
        self._eng.cache_copy(src_seq_id, dst_seq_id)

    def cache_trim(self, seq_id: int, pos_min: int) -> None:
        self._eng.cache_trim(seq_id, pos_min)

    def state_save(self, seq_id: int) -> dict:
        return {"seq_id": seq_id, "n_past": self.seq_n_past(seq_id), "data": self._eng.state_save_bytes(seq_id)}

    def state_restore(self, seq_id: int, state: dict) -> None:
        self._eng.state_restore_bytes(seq_id, state["data"])

    def gdn_states(self, seq_id: int) -> list[dict]:
        """GDN conv / recurrent states of seq_id as flat device tensors; empty if the sequence has no state."""
        out = []
        for s in self._eng.gdn_states_get(seq_id):
            dt = _STATE_DTYPES.get(s["dtype"])
            if dt is None:
                raise RuntimeError(f"unsupported GDN state dtype {s['dtype']}")
            conv = torch.frombuffer(bytearray(s["conv"]), dtype=dt).to(self._device)
            rec = torch.frombuffer(bytearray(s["recurrent"]), dtype=dt).to(self._device)
            out.append({
                "layer": int(s["layer"]),
                "conv": conv,
                "conv_shape": list(s["conv_shape"]),
                "recurrent": rec,
                "recurrent_shape": list(s["recurrent_shape"]),
                "dtype": dt,
            })
        return out

    def set_gdn_states(self, seq_id: int, states: Iterable[dict], pos: int = -1) -> None:
        """Writes GDN states (device tensors, CPU tensors or bytes per layer); pos < 0 keeps the current position."""
        keep = []
        items = []
        any_dev = False
        for s in states:
            d = {"layer": int(s["layer"])}
            for key in ("conv", "recurrent"):
                v = s[key]
                if isinstance(v, torch.Tensor):
                    if v.is_cuda:
                        if v.device != self._device:
                            raise ValueError(f"{key} state of layer {d['layer']} is on {v.device}, expected {self._device}")
                        v = v.detach().contiguous()
                        keep.append(v)
                        d[key] = int(v.data_ptr())
                        d[key + "_nbytes"] = v.numel() * v.element_size()
                        any_dev = True
                    else:
                        d[key] = v.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
                elif isinstance(v, (bytes, bytearray, memoryview)):
                    d[key] = v
                else:
                    raise TypeError(f"{key} state of layer {d['layer']} must be a torch.Tensor or bytes-like")
            items.append(d)
        if any_dev:
            # device data is read on the llama stream
            self._enter_llama()
        self._eng.gdn_states_set(seq_id, items, pos)
        del keep
