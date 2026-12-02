#!/usr/bin/env python3
"""End-to-end verification of backbone_llama against llama.cpp.

Runs native alignment, lm_head gradient, hybrid cache, VRAM / throughput, importability and
stream regression checks on the Ternary-Bonsai-2 9B / 4B / 27B Q2_0 GGUFs, prints a summary
table and writes a JSON report.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
import traceback

import torch
import torch.nn.functional as F

import backbone_llama as bl
from backbone_llama import _backbone_llama as _ext

MiB = 1 << 20
HUB = os.path.expanduser("~/.cache/huggingface/hub")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BB_PYTHON_DIR = os.path.join(REPO_ROOT, "backbone_llama", "python")

ROWS: list[dict] = []
KNOWN = "known"  # threshold missed for a reason measured and explained in the note; not counted as pass


def record(section: str, name: str, value, threshold: str, ok, note: str = ""):
    ROWS.append({"section": section, "check": name, "value": value, "threshold": threshold, "pass": ok, "note": note})
    return ok


# ---------------------------------------------------------------- helpers

def find_gguf(tag: str) -> str | None:
    hits = sorted(glob.glob(os.path.join(HUB, f"models--prism-ml--Ternary-Bonsai-2-{tag}-gguf", "snapshots", "*", f"Ternary-Bonsai-2-{tag}-Q2_0.gguf")))
    return hits[0] if hits else None


def find_hf_tokenizer() -> str | None:
    hits = sorted(glob.glob(os.path.join(HUB, "models--Qwen--Qwen3.5-4B", "snapshots", "*", "tokenizer.json")))
    return os.path.dirname(hits[0]) if hits else None


def free_cuda() -> None:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def used_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return total - free


def mib(x: float) -> float:
    return round(float(x) / MiB, 1)


class PeakSampler:
    """Polls torch.cuda.mem_get_info() in a thread and keeps the lowest free value."""

    def __init__(self, interval: float = 0.0005):
        self.interval = interval
        self.min_free = None
        self._stop = threading.Event()
        self._th = None

    def __enter__(self):
        self.min_free = torch.cuda.mem_get_info()[0]
        self._stop.clear()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()
        return self

    def _run(self):
        torch.cuda.set_device(0)
        while not self._stop.is_set():
            f = torch.cuda.mem_get_info()[0]
            if f < self.min_free:
                self.min_free = f
            time.sleep(self.interval)

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        self._stop.set()
        self._th.join()
        f = torch.cuda.mem_get_info()[0]
        self.min_free = min(self.min_free, f)

    @property
    def peak_used(self) -> int:
        return torch.cuda.mem_get_info()[1] - self.min_free


def breakdown(eng: bl.BonsaiEngine) -> dict:
    return {k: mib(v) for k, v in eng.memory_usage().items()}


def load_engine(path: str, **kw):
    free_cuda()
    base = used_bytes()
    t0 = time.time()
    with PeakSampler() as ps:
        eng = bl.BonsaiEngine(path, **kw)
    info = {
        "params": kw,
        "load_s": round(time.time() - t0, 2),
        "baseline_used_mib": mib(base),
        "load_delta_mib": mib(used_bytes() - base),
        "load_peak_delta_mib": mib(ps.peak_used - base),
        "breakdown_mib": breakdown(eng),
    }
    return eng, base, info


def close_engine(eng) -> None:
    if eng is not None:
        eng.close()
    free_cuda()


def diff_stats(ours: torch.Tensor, ref: torch.Tensor) -> dict:
    a = ours.double()
    b = ref.double()
    d = (a - b).abs()
    res = {
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "rel_max": float(d.max() / b.abs().max().clamp_min(1e-30)),
        "cosine_sim": float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0)),
    }
    if a.dim() == 2:
        res["argmax_match_rate"] = float((a.argmax(-1) == b.argmax(-1)).double().mean())
    return res


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).abs().max())


def hadamard(eng: bl.BonsaiEngine, x: torch.Tensor, forward: bool) -> torch.Tensor:
    h = eng._eng.prism_hadamard
    if not h["lm_head_has_hadamard"]:
        return x.clone()
    y = torch.empty_like(x)
    _ext.hadamard_transform_raw(x.data_ptr(), False, y.data_ptr(), eng._eng.signs_embd_ptr, x.shape[0], x.shape[1],
                                int(h["block_size"]), forward, torch.cuda.current_stream().cuda_stream)
    return y


def _roundf(v: torch.Tensor) -> torch.Tensor:
    # C roundf: ties away from zero
    r = torch.round(v)
    t = torch.trunc(v)
    tie = (v - t).abs() == 0.5
    return torch.where(tie, t + torch.sign(v), r)


def q8_1_dequant(x: torch.Tensor, mode: str) -> torch.Tensor:
    """Block-32 symmetric Q8_1 round trip as done by ggml-cuda before the Q2_0 dot product.

    mmq: d_inv = 127 / amax, q = roundf(x * d_inv), d = 1 / d_inv kept in f32 (MMQ D4 layout)
    mmvq: d = amax / 127, q = roundf(x / d), d stored as f16 (block_q8_1 ds)
    """
    T, D = x.shape
    xb = x.reshape(T, D // 32, 32)
    amax = xb.abs().amax(-1, keepdim=True)
    zero = amax == 0
    safe = torch.where(zero, torch.ones_like(amax), amax)
    if mode == "mmq":
        d_inv = 127.0 / safe
        q = _roundf(xb * d_inv)
        d = 1.0 / d_inv
    elif mode == "mmvq":
        d = safe / 127.0
        q = _roundf(xb / d)
        d = d.half().float()
    else:
        raise ValueError(mode)
    q = torch.where(zero, torch.zeros_like(q), q)
    return (q * d).reshape(T, D)


def q8_tie_analysis(eng: bl.BonsaiEngine, xr: torch.Tensor, xq: torch.Tensor, native: torch.Tensor, mode: str, tol: float = 1e-4) -> dict:
    """Explains the residual of the Q8_1-matched logits by single-step Q8_1 rounding flips.

    ggml-cuda is built with -use_fast_math, so 127/amax and x*d_inv may differ from torch by a few ulp and flip
    roundf() for values on a .5 tie. For each row with residual > tol, the rotated-domain element k that best explains
    the residual is found with lm_head_bwd_input, the residual must be +-1 quant step times column k of W, and the
    element must sit on a .5 tie. The corrected residual is reported.
    """
    D = xr.shape[1]
    lq = eng.lm_head_fwd(hadamard(eng, xq, False))
    err = (native - lq).clone()
    rows = (err.abs().amax(-1) > tol).nonzero().flatten().tolist()
    flips = []
    unexplained = []
    for r in rows:
        for _ in range(8):
            if float(err[r].abs().max()) <= tol:
                break
            c = hadamard(eng, eng.lm_head_bwd_input(err[r:r + 1].contiguous()), True)[0]
            k = int(c.abs().argmax())
            ek = torch.zeros(1, D, device=xr.device)
            ek[0, k] = 1.0
            col = eng.lm_head_fwd(hadamard(eng, ek, False))[0]
            delta = float(c[k] / (col @ col))
            blk = xr[r, (k // 32) * 32:(k // 32 + 1) * 32]
            amax = float(blk.abs().max())
            if mode == "mmq":
                d_inv = 127.0 / amax
                step = 1.0 / d_inv
                v = float(xr[r, k]) * d_inv
            else:
                step = float(torch.tensor(amax / 127.0).half().float())
                v = float(xr[r, k]) / (amax / 127.0)
            ratio = delta / step
            tie_dist = abs(abs(v - torch.floor(torch.tensor(v)).item()) - 0.5)
            if abs(abs(ratio) - 1.0) > 0.01 or tie_dist > 1e-4:
                unexplained.append({"row": r, "k": k, "ratio": ratio, "tie_dist": tie_dist})
                break
            err[r] -= math.copysign(step, ratio) * col
            flips.append({"row": r, "k": k, "ratio": round(ratio, 5), "x_times_dinv": v, "tie_dist": tie_dist})
    return {"rows_over_tol": len(rows), "flips": flips, "unexplained": unexplained,
            "corrected_max_abs": float(err.abs().max()), "all_explained": not unexplained}


def record_q8(sec: str, res: dict, eng, x: torch.Tensor, native: torch.Tensor, mode: str) -> None:
    xr = hadamard(eng, x, True)
    q8 = {}
    for m in ("mmq", "mmvq"):
        xq = q8_1_dequant(xr, m)
        q8[m] = diff_stats(eng.lm_head_fwd(hadamard(eng, xq, False)), native)
    res["q8_matched"] = q8
    res["q8_expected_mode"] = mode
    res["q8_matched_max_abs"] = q8[mode]["max_abs"]
    ties = q8_tie_analysis(eng, xr, q8_1_dequant(xr, mode), native, mode)
    res["q8_tie_analysis"] = ties
    v = q8[mode]["max_abs"]
    if v < 1e-3:
        record(sec, f"Q8_1-matched ({mode}) max_abs", f"{v:.3e}", "< 1e-3", True)
    else:
        record(sec, f"Q8_1-matched ({mode}) max_abs", f"{v:.3e}", "< 1e-3", KNOWN,
               f"{len(ties['flips'])} single-step Q8_1 flips on .5 ties (fast-math division in ggml-cuda), see next row")
    record(sec, "Q8_1-matched, .5-tie flips applied", f"{ties['corrected_max_abs']:.3e} ({len(ties['flips'])} flips)",
           "< 1e-3, all flips on ties", ties["corrected_max_abs"] < 1e-3 and ties["all_explained"])


def eog_ids(eng: bl.BonsaiEngine) -> set:
    s = set()
    if eng.eos_token_id is not None:
        s.add(eng.eos_token_id)
    for t in ("<|im_end|>", "<|endoftext|>"):
        ids = eng.encode(t, add_special=False, parse_special=True)
        if len(ids) == 1:
            s.add(ids[0])
    return s


LONG_TEXT = (
    "The history of mathematics spans thousands of years, from counting marks carved into bone to the abstract "
    "structures studied today. Early civilizations in Mesopotamia and Egypt developed arithmetic and geometry for "
    "trade, taxation and construction. Greek thinkers such as Euclid and Archimedes introduced rigorous proof, "
    "while scholars in India and the Islamic world advanced algebra, trigonometry and the decimal place-value "
    "system. During the Renaissance, these ideas spread across Europe and laid the foundation for calculus, "
    "which Newton and Leibniz developed independently in the seventeenth century."
)


# ---------------------------------------------------------------- 5.1 tokenizer

def build_probes() -> list[str]:
    english = [
        "Hello, world!", "The quick brown fox jumps over the lazy dog.", "I can't believe it's not butter.",
        "She said, \"Let's go home.\"", "Mr. O'Neill's dog barked at 3 a.m.", "e.g. i.e. etc. vs.",
        "Supercalifragilisticexpialidocious", "antidisestablishmentarianism", "HELLO WORLD IN CAPS",
        "camelCaseIdentifierName", "snake_case_identifier_name", "kebab-case-identifier-name",
        "It was the best of times, it was the worst of times.", "Don't stop believing.", "rock'n'roll",
        "A man, a plan, a canal: Panama", "To be, or not to be: that is the question.", "you'll we're they've I'd",
        "The U.S.A. and the U.K. signed the treaty.", "lowercase sentence with no punctuation",
    ]
    chinese = [
        "\u4f60\u597d\uff0c\u4e16\u754c\uff01", "\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u53bb\u516c\u56ed\u6563\u6b65\u5427\u3002", "\u4eba\u5de5\u667a\u80fd\u6b63\u5728\u6539\u53d8\u6211\u4eec\u7684\u751f\u6d3b\u65b9\u5f0f\u3002", "\u6211\u559c\u6b22\u5403\u5317\u4eac\u70e4\u9e2d\u548c\u5c0f\u7b3c\u5305\u3002",
        "\u5e8a\u524d\u660e\u6708\u5149\uff0c\u7591\u662f\u5730\u4e0a\u971c\u3002", "\u4e2d\u534e\u4eba\u6c11\u5171\u548c\u56fd", "\u673a\u5668\u5b66\u4e60\u3001\u6df1\u5ea6\u5b66\u4e60\u4e0e\u5f3a\u5316\u5b66\u4e60", "\u4ed6\u8bf4\uff1a\u201c\u660e\u5929\u89c1\u3002\u201d",
        "\u300a\u7ea2\u697c\u68a6\u300b\u662f\u4e2d\u56fd\u53e4\u5178\u56db\u5927\u540d\u8457\u4e4b\u4e00\u3002", "\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341", "\u7e41\u9ad4\u4e2d\u6587\u6e2c\u8a66\uff1a\u96fb\u8166\u8207\u7db2\u969b\u7db2\u8def", "\u8fd9\u662f\u4e00\u4e2a\u5f88\u957f\u7684\u53e5\u5b50\uff0c\u7528\u6765\u6d4b\u8bd5\u5206\u8bcd\u5668\u5728\u5904\u7406\u8f83\u957f\u4e2d\u6587\u6587\u672c\u65f6\u7684\u8868\u73b0\u662f\u5426\u7a33\u5b9a\u3002",
        "\u82f9\u679c", "\u7684", "\u6211\u4eec", "\u4e0a\u6d77\u6d66\u4e1c\u65b0\u533a\u5f20\u6c5f\u9ad8\u79d1\u6280\u56ed\u533a", "\u8bf7\u95ee\u6d17\u624b\u95f4\u5728\u54ea\u91cc\uff1f", "\uff08\u62ec\u53f7\uff09\u3010\u65b9\u62ec\u53f7\u3011\u300c\u5f15\u53f7\u300d",
        "\u6570\u5b66\uff1a\u52fe\u80a1\u5b9a\u7406", "\u6625\u7720\u4e0d\u89c9\u6653\uff0c\u5904\u5904\u95fb\u557c\u9e1f\u3002",
    ]
    mixed = [
        "\u6211\u5728\u7528Python\u5199\u4ee3\u7801\u3002", "GPU\u663e\u5b58\u4e0d\u591f\u7528\u4e86\uff0c\u9700\u89818GB\u4ee5\u4e0a\u3002", "Hello\u4f60\u597dWorld\u4e16\u754c", "iPhone 15 Pro Max\u552e\u4ef77999\u5143",
        "\u4f7f\u7528PyTorch 2.0\u8bad\u7ec3Transformer\u6a21\u578b", "API\u63a5\u53e3\u8fd4\u56deHTTP 404\u9519\u8bef", "\u4eca\u5929\u662f2024\u5e7412\u67082\u65e5Monday", "Qwen3.5\u6a21\u578b\u652f\u6301\u4e2d\u82f1\u6587",
        "OK\uff0c\u6ca1\u95ee\u9898\uff01", "C++\u548cRust\u54ea\u4e2a\u66f4\u5feb\uff1f", "Email: test@example.com\uff0c\u7535\u8bdd\uff1a138-0000-0000", "\u7248\u672cv1.2.3-beta\u53d1\u5e03\u4e86",
    ]
    code = [
        "def foo(x):\n    return x * 2\n", "for (int i = 0; i < n; ++i) { sum += a[i]; }", "#include <stdio.h>\nint main(void) { return 0; }",
        "import numpy as np\nimport torch", "const x = () => { console.log('hi'); };", "SELECT * FROM users WHERE id = 42;",
        "if __name__ == \"__main__\":\n    main()", "<div class=\"container\"><p>Text</p></div>", "{\"key\": [1, 2, 3], \"nested\": {\"a\": null}}",
        "fn main() { println!(\"Hello\"); }", "x = [i**2 for i in range(10) if i % 2 == 0]", "git commit -m \"fix: bug\" && git push",
        "\tindented_with_tab = True", "public static void main(String[] args) {}", "#!/usr/bin/env bash\nset -euo pipefail",
        "a->b->c; ptr != nullptr; x >>= 2; y <<= 3;",
    ]
    math = [
        "1 + 1 = 2", "E = mc^2", "\\int_0^1 x^2 \\, dx = \\frac{1}{3}", "f(x) = ax^2 + bx + c", "sqrt(16) = 4",
        "3.14159265358979", "x_{i+1} = x_i - \\eta \\nabla L(x_i)", "a^2 + b^2 = c^2", "lim_{n -> inf} (1 + 1/n)^n = e", "2^10 = 1024",
    ]
    unicode = [
        "\U0001f600\U0001f603\U0001f604\U0001f601", "I \u2764\ufe0f NY", "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 family", "\U0001f1e8\U0001f1f3\U0001f1fa\U0001f1f8\U0001f1ef\U0001f1f5", "caf\u00e9 na\u00efve r\u00e9sum\u00e9", "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440!", "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c",
        "\uc548\ub155\ud558\uc138\uc694", "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645", "\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd", "\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac", "\u2211\u220f\u222b\u2202\u221a\u221e\u2248\u2260\u2264\u2265", "\u2192\u2190\u2191\u2193\u21d2\u21d4", "\ufb01 ligature and \u00bd fraction",
    ]
    whitespace = [
        " ", "  ", "   leading spaces", "trailing spaces   ", "\n", "\n\n", "\n\n\n", "line1\nline2\nline3",
        "\t", "\t\t", "a\tb\tc", "\r\n", "windows\r\nline\r\nendings", "multiple    internal     spaces", " \n \n ",
        "paragraph one.\n\nparagraph two.",
    ]
    punct = [
        "!!!", "???", "...", "!?!?", "@#$%^&*()", "---", "___", "''\"\"``", "[](){}<>", ";:,./\\|",
    ]
    numbers = [
        "0", "42", "123456789", "3.14", "-17", "1,000,000", "1e-10", "0x1F", "2024-12-02", "12:34:56", "99.99%", "007",
    ]
    special = [
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
        "<|im_start|>user\nHello<|im_end|>\n", "<|im_start|>assistant\n<think>\n\n</think>\n\nHi!<|im_end|>",
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\n\u4f60\u597d<|im_end|>\n<|im_start|>assistant\n",
        "text<|endoftext|>more text", "<think>reasoning here</think>answer", "<|im_start|><|im_end|>",
        "before <|im_start|> after", "<think></think>", "<|endoftext|><|endoftext|>",
    ]
    edge = [
        "", "a", "Z", "\u4e2d", "\U0001f600", ".", "word " * 200,
        "\u957f\u6587\u672c\u6d4b\u8bd5\u3002" * 120,
    ]
    probes = english + chinese + mixed + code + math + unicode + whitespace + punct + numbers + special + edge
    assert len(probes) == 152, len(probes)
    return probes


def section_tokenizer(eng: bl.BonsaiEngine, hf_dir: str | None) -> dict:
    sec = "5.1.1 tokenizer"
    probes = build_probes()
    res = {"n_probes": len(probes)}
    if hf_dir is None:
        res["status"] = "skipped_hf_tokenizer_not_found"
        record(sec, "HF tokenizer", "missing", "present", False)
        return res
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_dir, local_files_only=True)
    res["hf_dir"] = hf_dir
    id_match = 0
    rt_match = 0
    mismatches = []
    rt_fail = []
    special_ids = {}
    for s in probes:
        ours = eng.encode(s, add_special=False, parse_special=True)
        ref = tok.encode(s, add_special_tokens=False)
        if ours == ref:
            id_match += 1
        else:
            mismatches.append({"probe": s[:80], "ours": ours[:40], "hf": ref[:40]})
        dec = eng.decode(ours, skip_special=False)
        if dec == s:
            rt_match += 1
        else:
            rt_fail.append({"probe": s[:80], "decoded": dec[:80]})
    for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"):
        special_ids[t] = {"ours": eng.encode(t), "hf": tok.encode(t, add_special_tokens=False),
                          "ours_no_parse": eng.encode(t, parse_special=False)[:8]}
    res.update({"id_match": id_match, "roundtrip_match": rt_match, "mismatches": mismatches, "roundtrip_failures": rt_fail,
                "special_tokens": special_ids})
    record(sec, "encode ids == HF", f"{id_match}/{len(probes)}", "152/152", id_match == len(probes))
    record(sec, "decode roundtrip", f"{rt_match}/{len(probes)}", "152/152", rt_match == len(probes))
    return res


# ---------------------------------------------------------------- 5.1.2 alignment

def alignment(eng: bl.BonsaiEngine, label: str, ids: list[int]) -> dict:
    sec = f"5.1.2 align {label}"
    T = len(ids)
    L = eng.n_layer - 1
    h = eng._eng.prism_hadamard
    res = {"T": T, "tap_layer": L, "n_layer": eng.n_layer, "n_embd": eng.n_embd, "n_vocab": eng.n_vocab,
           "hadamard_block_size": h["block_size"], "tied_output": h["tied_output"],
           "lm_head_type": eng._eng.lm_head_weight_type, "tok_embd_type": eng._eng.tok_embd_weight_type}

    out = eng.forward_taps(ids, tap_layers=[L], dtype=torch.float32, compute_logits=False, use_cache=False)
    torch.cuda.synchronize()
    res["lm_head_eval_count_taps_only"] = eng.last_lm_head_eval_count
    record(sec, "lm_head skipped (eval count)", eng.last_lm_head_eval_count, "== 0", eng.last_lm_head_eval_count == 0)

    x = bl.rms_norm(out["taps"][0], eng.output_norm_weight(), eng.rms_norm_eps)
    ours = eng.lm_head_fwd(x)
    native = eng.native_logits(ids, use_cache=False)
    torch.cuda.synchronize()
    res["lm_head_eval_count_native"] = eng.last_lm_head_eval_count

    raw = diff_stats(ours, native)
    raw["strict_raw_pass"] = raw["max_abs"] < 1e-3
    raw["note"] = ("ggml-cuda Q2_0 MMQ/MMVQ quantizes the activations to Q8_1 (block 32, 8-bit) before the dot product; "
                   "lm_head_fwd uses exact f32 activations so that lm_head_fwd / lm_head_bwd_input are exact linear adjoints")
    res["raw_fp32"] = raw
    record(sec, "raw fp32 lm_head_fwd vs native max_abs", round(raw["max_abs"], 6), "< 1e-3 (strict)",
           True if raw["strict_raw_pass"] else KNOWN, "native quantizes activations to Q8_1; lm_head_fwd keeps f32")
    record(sec, "raw fp32 cosine / argmax", f"{raw['cosine_sim']:.8f} / {raw['argmax_match_rate']:.3f}", "info", None)

    # ggml-cuda uses MMVQ (f16 Q8_1 scale) for few columns and MMQ (f32 scale) otherwise
    record_q8(sec, res, eng, x, native, "mmvq" if T <= 8 else "mmq")

    e1 = eng.embed_ids(ids)
    e2 = eng.capture_input_embed(ids)
    torch.cuda.synchronize()
    res["embed_max_abs"] = max_abs(e1, e2)
    record(sec, "embed_ids vs capture_input_embed", f"{res['embed_max_abs']:.3e}", "< 1e-4", res["embed_max_abs"] < 1e-4)
    return res


# ---------------------------------------------------------------- 5.1.3 greedy vs llama-completion

def run_llama_completion(binary: str, model: str, prompt: str, n: int) -> dict:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.path.dirname(binary) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    cmd = [binary, "-m", model, "-ngl", "99", "-fa", "on", "-c", "1024", "-no-cnv", "--no-warmup", "--temp", "0", "--top-k", "1",
           "--repeat-penalty", "1.0", "-n", str(n), "--no-display-prompt", "--verbose-prompt", "-p", prompt]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, timeout=900)
    out = p.stdout.decode("utf-8", errors="replace")
    err = p.stderr.decode("utf-8", errors="replace")
    prompt_ids = []
    in_prompt = False
    for line in err.splitlines():
        if "number of tokens in prompt" in line:
            in_prompt = True
            continue
        if in_prompt:
            body = line.split(" I ", 1)[-1].strip() if " I " in line else line.strip()
            if "->" not in body:
                if prompt_ids:
                    break
                continue
            try:
                prompt_ids.append(int(body.split("->", 1)[0].strip()))
            except ValueError:
                break
    # llama-completion prints "\n\n" on exit, and " [end of text]\n" before it when an EOG token stops generation
    text = out[:-2] if out.endswith("\n\n") else out
    stopped_eog = text.endswith(" [end of text]\n")
    if stopped_eog:
        text = text[: -len(" [end of text]\n")]
    return {"cmd": " ".join(cmd[:-1]) + " -p <prompt>", "returncode": p.returncode, "elapsed_s": round(time.time() - t0, 1),
            "stdout_raw": out, "text": text, "stopped_eog": stopped_eog, "prompt_ids": prompt_ids, "stderr_tail": err[-1500:] if p.returncode else ""}


def greedy_taps(eng, prompt_ids, n, seq, eog):
    L = eng.n_layer - 1
    w = eng.output_norm_weight()
    eng.cache_clear(seq)
    toks = []
    r = eng.forward_taps(prompt_ids, [L], pos_offset=0, seq_id=seq, use_cache=True)
    n_past = len(prompt_ids)
    for i in range(n):
        x = bl.rms_norm(r["taps"][0][-1:].contiguous(), w, eng.rms_norm_eps)
        tok = int(eng.lm_head_fwd(x)[0].argmax())
        toks.append(tok)
        if tok in eog or i == n - 1:
            break
        r = eng.forward_taps([tok], [L], pos_offset=n_past, seq_id=seq, use_cache=True)
        n_past += 1
    return toks


def greedy_native(eng, prompt_ids, n, seq, eog):
    eng.cache_clear(seq)
    toks = []
    lg = eng.native_logits(prompt_ids, pos_offset=0, seq_id=seq, use_cache=True)
    n_past = len(prompt_ids)
    for i in range(n):
        tok = int(lg[-1].argmax())
        toks.append(tok)
        if tok in eog or i == n - 1:
            break
        lg = eng.native_logits([tok], pos_offset=n_past, seq_id=seq, use_cache=True)
        n_past += 1
    return toks


def match_rate(a: list, b: list) -> float:
    n = max(len(a), len(b))
    if n == 0:
        return 1.0
    return sum(1 for i in range(min(len(a), len(b))) if a[i] == b[i]) / n


def first_div(a: list, b: list) -> int:
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def section_greedy(eng, lc: dict, prompt: str, n: int) -> dict:
    sec = "5.1.3 greedy 9B"
    eog = eog_ids(eng)
    prompt_ids = eng.encode(prompt, add_special=False)
    res = {"prompt": prompt, "prompt_ids": prompt_ids, "add_bos": eng.metadata.get("tokenizer.ggml.add_bos_token"),
           "llama_completion": {k: v for k, v in lc.items() if k != "stdout_raw"}}
    res["prompt_ids_match_llama_completion"] = lc["prompt_ids"] == prompt_ids
    record(sec, "prompt tokens == llama-completion", lc["prompt_ids"] == prompt_ids, "equal", lc["prompt_ids"] == prompt_ids)

    t_taps = greedy_taps(eng, prompt_ids, n, 0, eog)
    t_nat = greedy_native(eng, prompt_ids, n, 1, eog)
    eng.cache_clear(-1)
    text_taps = eng.decode(t_taps, skip_special=False)
    text_nat = eng.decode(t_nat, skip_special=False)
    lc_text = lc["text"]
    # llama-completion does not print ids; its text is re-tokenized (exact when the text matches)
    lc_ids = eng.encode(lc_text, add_special=False)
    # the printed text skips EOG pieces
    vis_nat = eng.decode([t for t in t_nat if t not in eog], skip_special=False)
    vis_taps = eng.decode([t for t in t_taps if t not in eog], skip_special=False)

    res.update({
        "tokens_taps_lm_head": t_taps, "tokens_native": t_nat, "tokens_llama_retokenized": lc_ids,
        "text_taps_lm_head": text_taps, "text_native": text_nat, "text_llama": lc_text,
        "taps_vs_native_token_match": match_rate(t_taps, t_nat), "taps_vs_native_first_divergence": first_div(t_taps, t_nat),
        "native_vs_llama_text_match": vis_nat == lc_text, "taps_vs_llama_text_match": vis_taps == lc_text,
        "native_vs_llama_token_match_retok": match_rate([t for t in t_nat if t not in eog], lc_ids),
        "taps_vs_llama_token_match_retok": match_rate([t for t in t_taps if t not in eog], lc_ids),
    })
    record(sec, "native_logits greedy text == llama-completion", res["native_vs_llama_text_match"], "exact", res["native_vs_llama_text_match"])
    record(sec, "native token match (retokenized llama text)", f"{res['native_vs_llama_token_match_retok']:.3f}", "1.0",
           res["native_vs_llama_token_match_retok"] == 1.0)
    record(sec, "taps+lm_head greedy text == llama-completion", res["taps_vs_llama_text_match"], "exact", res["taps_vs_llama_text_match"],
           "" if res["taps_vs_llama_text_match"] else f"first divergence vs native at step {res['taps_vs_native_first_divergence']}")
    record(sec, "taps+lm_head vs native token match", f"{res['taps_vs_native_token_match']:.3f}", "1.0", res["taps_vs_native_token_match"] == 1.0)
    return res


# ---------------------------------------------------------------- 5.2 gradient

def section_grad(eng, label: str) -> dict:
    sec = f"5.2 grad {label}"
    D, V = eng.n_embd, eng.n_vocab
    g = torch.Generator(device="cpu").manual_seed(1234)
    x = torch.randn(4, D, generator=g).cuda()
    v = torch.randn(4, V, generator=g).cuda()
    dx = torch.randn(4, D, generator=g).cuda()
    eps = 1e-2

    def dirderiv(xp, xm, vv):
        fp = (vv.double() * eng.lm_head_fwd(xp).double()).sum()
        fm = (vv.double() * eng.lm_head_fwd(xm).double()).sum()
        return float((fp - fm) / (2 * eps))

    # warm the scratch buffers so the VRAM probe below measures a steady-state call
    eng.lm_head_fwd(x)
    torch.cuda.synchronize()

    fd = dirderiv(x + eps * dx, x - eps * dx, v)
    free_cuda()
    before = used_bytes()
    with PeakSampler() as ps:
        gx = eng.lm_head_bwd_input(v)
    transient = ps.peak_used - before
    an = float((gx.double() * dx.double()).sum())
    rel = abs(fd - an) / max(abs(an), 1e-30)

    # bf16 inputs: the perturbation actually seen by the kernel is (xp_bf16 - xm_bf16)
    xp = (x + eps * dx).bfloat16()
    xm = (x - eps * dx).bfloat16()
    vb = v.bfloat16()
    fd_b = dirderiv(xp, xm, vb.float())
    gx_b = eng.lm_head_bwd_input(vb)
    an_b = float((gx_b.double() * ((xp.double() - xm.double()) / (2 * eps))).sum())
    rel_b = abs(fd_b - an_b) / max(abs(an_b), 1e-30)
    gx_ref = eng.lm_head_bwd_input(vb.float())
    bwd_bf16_vs_f32 = max_abs(gx_b, gx_ref)

    res = {"eps": eps, "fd": fd, "analytic": an, "rel_err_f32": rel, "fd_bf16": fd_b, "analytic_bf16": an_b,
           "rel_err_bf16": rel_b, "bwd_bf16_input_vs_f32_upcast_max_abs": bwd_bf16_vs_f32,
           "bwd_transient_vram_mib": mib(transient), "used_before_mib": mib(before),
           "engine_scratch_mib_after": mib(eng.memory_usage()["scratch"]),
           "note": "lm_head scratch (dequant chunk) is grown by the preceding lm_head_fwd and kept; the probe measures one bwd call"}
    record(sec, "f32 rel_err (directional FD)", f"{rel:.3e}", "< 1e-3", rel < 1e-3)
    record(sec, "bf16 rel_err (directional FD)", f"{rel_b:.3e}", "< 1e-3", rel_b < 1e-3)
    record(sec, "bwd transient VRAM", f"{mib(transient)} MiB", "< 200 MiB", transient < 200 * MiB)
    return res


# ---------------------------------------------------------------- 5.3 hybrid cache

def greedy_cached_logits(eng, seq, first_row, n_past, n):
    L = eng.n_layer - 1
    toks = []
    tok = int(first_row.argmax())
    for i in range(n):
        toks.append(tok)
        if i == n - 1:
            break
        r = eng.forward_taps([tok], [L], pos_offset=n_past, seq_id=seq, use_cache=True, compute_logits=True)
        n_past += 1
        tok = int(r["logits"][-1].argmax())
    return toks


def greedy_oneshot(eng, ids, first_row, n):
    L = eng.n_layer - 1
    ids = list(ids)
    toks = []
    tok = int(first_row.argmax())
    for i in range(n):
        toks.append(tok)
        if i == n - 1:
            break
        ids.append(tok)
        r = eng.forward_taps(ids, [L], use_cache=False, compute_logits=True, logits_to_keep=[len(ids) - 1])
        tok = int(r["logits"][0].argmax())
    return toks


def section_cache(eng, label: str, shape_matched: bool) -> dict:
    """Hybrid KV + GDN cache consistency.

    With shape_matched (n_ubatch=1) every path runs the same kernels on the same shapes, so cached and one-shot results
    must agree to the thresholds. With a large n_ubatch, ggml-cuda picks kernels by batch width, so a 48-token prefill
    differs from the first 48 rows of a 64-token one-shot even without any cache; that part is measured separately.
    """
    sec = f"5.3 cache 9B {label}"
    L = eng.n_layer - 1
    taps = [3, 15, L]
    ids = eng.encode(LONG_TEXT, add_special=False)
    assert len(ids) >= 64
    P, Q = ids[:48], ids[48:64]
    nP = len(P)
    res = {"tap_layers": taps, "len_P": len(P), "len_Q": len(Q), "n_ubatch": eng._eng.n_ubatch, "shape_matched": shape_matched}

    one = eng.forward_taps(P + Q, taps, use_cache=False, compute_logits=True)
    one_taps = one["taps"].clone()
    one_logits = one["logits"].clone()
    p_only = eng.forward_taps(P, taps, use_cache=False, compute_logits=True)
    p_only_taps, p_only_logits = p_only["taps"].clone(), p_only["logits"].clone()

    eng.cache_clear(-1)
    pre = eng.forward_taps(P, taps, pos_offset=0, seq_id=0, use_cache=True, compute_logits=True)
    pre_taps, pre_logits = pre["taps"].clone(), pre["logits"].clone()
    eng.cache_copy(0, 1)
    st = eng.state_save(0)
    res["state_bytes"] = len(st["data"])

    slots = {}
    for s in (0, 1, 2):
        if s == 2:
            eng.state_restore(2, st)
        res.setdefault("n_past_before_Q", {})[s] = eng.seq_n_past(s)
        r = eng.forward_taps(Q, taps, pos_offset=nP, seq_id=s, use_cache=True, compute_logits=True)
        slots[s] = {"taps": r["taps"].clone(), "logits": r["logits"].clone()}

    shape = {
        "oneshot48_vs_oneshot64_taps_max_abs": max_abs(p_only_taps, one_taps[:, :nP]),
        "oneshot48_vs_oneshot64_taps_per_layer": {str(l): max_abs(p_only_taps[i], one_taps[i, :nP]) for i, l in enumerate(taps)},
        "oneshot48_vs_oneshot64_logits_max_abs": max_abs(p_only_logits, one_logits[:nP]),
        "cachedP_vs_oneshot48_taps_max_abs": max_abs(pre_taps, p_only_taps),
        "cachedP_vs_oneshot48_logits_max_abs": max_abs(pre_logits, p_only_logits),
    }
    res["shape_dependence"] = shape
    shape_explained = shape["cachedP_vs_oneshot48_taps_max_abs"] < 1e-4 and shape["cachedP_vs_oneshot48_logits_max_abs"] < 1e-3
    record(sec, "cached P vs use_cache=False P (same shape)", f"{shape['cachedP_vs_oneshot48_taps_max_abs']:.3e}", "< 1e-4",
           shape["cachedP_vs_oneshot48_taps_max_abs"] < 1e-4)
    if not shape_matched:
        record(sec, "use_cache=False 48 vs 64 tokens (no cache)", f"{shape['oneshot48_vs_oneshot64_taps_max_abs']:.3e}", "info", None,
               "ggml-cuda kernel choice depends on batch width")

    def gate(name, value, thr):
        ok = value < thr
        if ok or shape_matched:
            return record(sec, name, f"{value:.3e}", f"< {thr:g}", ok)
        return record(sec, name, f"{value:.3e}", f"< {thr:g}", KNOWN if shape_explained else False,
                      "batch-width numerics of llama.cpp (see 'use_cache=False 48 vs 64'); shape-matched run is the gate")

    errs = {
        "taps_P_max_abs": max_abs(pre_taps, one_taps[:, :nP]),
        "logits_P_rows_max_abs": max_abs(pre_logits, one_logits[:nP]),
    }
    for s in (0, 1, 2):
        errs[f"slot{s}"] = {
            "taps_Q_max_abs": max_abs(slots[s]["taps"], one_taps[:, nP:]),
            "logits_last_row_max_abs": max_abs(slots[s]["logits"][-1], one_logits[-1]),
            "logits_other_rows_max_abs": max(max_abs(slots[s]["logits"][:-1], one_logits[nP:-1]), errs["logits_P_rows_max_abs"]),
            "taps_Q_vs_slot0_max_abs": max_abs(slots[s]["taps"], slots[0]["taps"]),
            "logits_vs_slot0_max_abs": max_abs(slots[s]["logits"], slots[0]["logits"]),
        }
    res["errors"] = errs
    gate("taps on P vs one-shot", errs["taps_P_max_abs"], 1e-4)
    for s in (0, 1, 2):
        e = errs[f"slot{s}"]
        tag = {0: "slot0", 1: "slot1 (cache_copy)", 2: "slot2 (state_restore)"}[s]
        gate(f"{tag} taps on Q", e["taps_Q_max_abs"], 1e-3)
        gate(f"{tag} logits last row", e["logits_last_row_max_abs"], 1e-3)
        gate(f"{tag} logits other rows", e["logits_other_rows_max_abs"], 3e-3)
        if s:
            v = max(e["taps_Q_vs_slot0_max_abs"], e["logits_vs_slot0_max_abs"])
            record(sec, f"{tag} vs slot0 (taps + logits)", f"{v:.3e}", "== 0", v == 0.0)

    # 32-token greedy continuation: each slot vs one-shot recompute
    ref = greedy_oneshot(eng, P + Q, one_logits[-1], 32)
    for s in (0, 1, 2):
        cont = greedy_cached_logits(eng, s, slots[s]["logits"][-1], nP + len(Q), 32)
        rate = match_rate(cont, ref)
        res.setdefault("greedy32_match", {})[s] = rate
        res.setdefault("greedy32_tokens", {})[s] = cont
        name = f"slot{s} 32-token greedy vs one-shot"
        note = "" if rate == 1.0 else f"first divergence at {first_div(cont, ref)}"
        if rate == 1.0 or shape_matched:
            record(sec, name, f"{rate:.3f}", "1.0", rate == 1.0, note)
        else:
            record(sec, name, f"{rate:.3f}", "1.0", KNOWN if shape_explained else False,
                   note + "; T=1 decode vs full recompute use different kernels")
    res["greedy32_ref"] = ref

    # cache_copy isolation
    eng.cache_clear(-1)
    pre = eng.forward_taps(P, [L], pos_offset=0, seq_id=0, use_cache=True, compute_logits=True, logits_to_keep=[nP - 1])
    row = pre["logits"][0].clone()
    eng.cache_copy(0, 1)
    g0 = greedy_cached_logits(eng, 0, row, nP, 16)
    g1 = greedy_cached_logits(eng, 1, row, nP, 16)
    iso = sum(1 for a, b in zip(g0, g1) if a == b)
    res["cache_copy_isolation"] = {"slot0": g0, "slot1": g1, "match": f"{iso}/16"}
    record(sec, "cache_copy isolation (16 greedy)", f"{iso}/16", "16/16", iso == 16 and len(g0) == len(g1) == 16)

    # gdn_states / set_gdn_states
    eng.cache_clear(-1)
    eng.forward_taps(P, [3], pos_offset=0, seq_id=0, use_cache=True)
    g = eng.gdn_states(0)
    g_copy = [{**d, "conv": d["conv"].clone(), "recurrent": d["recurrent"].clone()} for d in g]
    eng.cache_copy(0, 1)
    zeros = [{"layer": d["layer"], "conv": torch.zeros_like(d["conv"]), "recurrent": torch.zeros_like(d["recurrent"])} for d in g]
    eng.set_gdn_states(1, zeros)
    z_back = eng.gdn_states(1)
    zero_ok = all(float(d["conv"].abs().max()) == 0 and float(d["recurrent"].abs().max()) == 0 for d in z_back)
    eng.set_gdn_states(1, [{"layer": d["layer"], "conv": d["conv"].cpu(), "recurrent": d["recurrent"].cpu()} for d in g_copy])
    back = eng.gdn_states(1)
    rt_ok = len(back) == len(g_copy) and all(torch.equal(a["conv"], b["conv"]) and torch.equal(a["recurrent"], b["recurrent"])
                                             for a, b in zip(back, g_copy))
    eng.set_gdn_states(1, g_copy)
    r0 = eng.forward_taps(Q, taps, pos_offset=nP, seq_id=0, use_cache=True, compute_logits=True)
    r1 = eng.forward_taps(Q, taps, pos_offset=nP, seq_id=1, use_cache=True, compute_logits=True)
    func = max(max_abs(r0["taps"], r1["taps"]), max_abs(r0["logits"], r1["logits"]))
    res["gdn_states"] = {"n_layers": len(g), "dtype": str(g[0]["dtype"]) if g else None,
                         "conv_shape": g[0]["conv_shape"] if g else None, "recurrent_shape": g[0]["recurrent_shape"] if g else None,
                         "zero_write_ok": zero_ok, "bytes_roundtrip_exact": rt_ok, "decode_after_restore_max_abs": func}
    record(sec, "gdn_states/set_gdn_states roundtrip", f"zero={zero_ok} exact={rt_ok}", "exact", zero_ok and rt_ok)
    record(sec, "decode after set_gdn_states vs slot0", f"{func:.3e}", "== 0", func == 0.0)

    # cache_trim
    eng.cache_clear(-1)
    eng.forward_taps(P, [3], pos_offset=0, seq_id=0, use_cache=True)
    raised, msg = False, ""
    try:
        eng.cache_trim(0, 16)
    except RuntimeError as ex:
        raised, msg = True, str(ex)
    n_past_after = eng.seq_n_past(0)
    r_after = eng.forward_taps(Q, taps, pos_offset=nP, seq_id=0, use_cache=True)
    intact = max_abs(r_after["taps"], slots[0]["taps"])
    ok = raised and "GDN" in msg and n_past_after == nP
    res["cache_trim"] = {"raised_runtime_error": raised, "message": msg, "n_past_after": n_past_after,
                         "Q_taps_after_failed_trim_vs_slot0": intact}
    record(sec, "cache_trim(0, 16) raises RuntimeError", raised, "raises, mentions GDN", ok)
    record(sec, "state intact after failed trim", f"{intact:.3e}", "< 1e-3", intact < 1e-3)
    eng.cache_clear(-1)
    return res


# ---------------------------------------------------------------- 5.4 benchmarks

def section_bench_9b(path: str) -> dict:
    sec = "5.4 bench 9B"
    res = {}
    L = 31
    gen = torch.Generator(device="cpu").manual_seed(7)

    def rand_ids(T, V=200000):
        return torch.randint(100, V, (T,), generator=gen).tolist()

    # teacher, 1 x 1024
    eng, base, info = load_engine(path, n_ctx=1024, n_seq_max=1, n_batch=1024, n_ubatch=1024)
    try:
        L = eng.n_layer - 1
        ids = rand_ids(1024)
        with PeakSampler() as ps:
            eng.forward_taps(ids, [L], use_cache=False)
        info.update({"post_forward_delta_mib": mib(used_bytes() - base), "peak_delta_mib": mib(ps.peak_used - base),
                     "breakdown_after_mib": breakdown(eng)})
        res["teacher_seq1"] = info
        record(sec, "teacher n_seq=1 T=1024 peak", f"{info['peak_delta_mib']} MiB", "info", None)
    finally:
        close_engine(eng)

    # teacher, 4 x 1024 + throughput
    eng, base, info = load_engine(path, n_ctx=1024, n_seq_max=4, n_batch=4096, n_ubatch=1024)
    try:
        seqs = [rand_ids(1024) for _ in range(4)]
        with PeakSampler() as ps:
            eng.forward_taps_batch(seqs, [0, 1, 2, 3], [0, 0, 0, 0], [L], use_cache=False)
        info.update({"post_forward_delta_mib": mib(used_bytes() - base), "peak_delta_mib": mib(ps.peak_used - base),
                     "breakdown_after_mib": breakdown(eng)})
        res["teacher_seq4"] = info
        record(sec, "teacher n_seq=4 4x1024 peak", f"{info['peak_delta_mib']} MiB", "info", None)

        tp = {}
        for nseq in (1, 2, 4):
            for T in (512, 1024):
                batch = [s[:T] for s in seqs[:nseq]]
                out = torch.empty((1, nseq * T, eng.n_embd), dtype=torch.float32, device="cuda")
                for _ in range(2):
                    eng.forward_taps_batch(batch, list(range(nseq)), [0] * nseq, [L], use_cache=False, out_taps=out)
                torch.cuda.synchronize()
                n_iter = 5
                t0 = time.perf_counter()
                for _ in range(n_iter):
                    eng.forward_taps_batch(batch, list(range(nseq)), [0] * nseq, [L], use_cache=False, out_taps=out)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / n_iter
                tp[f"{nseq}x{T}"] = {"ms": round(dt * 1e3, 2), "positions_per_s": round(nseq * T / dt, 1)}
                record(sec, f"teacher throughput {nseq}x{T}", f"{tp[f'{nseq}x{T}']['positions_per_s']} pos/s", "info", None)
        res["teacher_throughput"] = tp
    finally:
        close_engine(eng)

    # generation mode
    eng, base, info = load_engine(path, n_ctx=8192, n_seq_max=4, n_batch=1024, n_ubatch=512)
    try:
        w = eng.output_norm_weight()
        prompt = rand_ids(1024)
        with PeakSampler() as ps:
            r = eng.forward_taps(prompt, [L], pos_offset=0, seq_id=0, use_cache=True)
            n_past = len(prompt)
            out_t = torch.empty((1, 1, eng.n_embd), dtype=torch.float32, device="cuda")
            xb = torch.empty((1, eng.n_embd), dtype=torch.float32, device="cuda")
            lb = torch.empty((1, eng.n_vocab), dtype=torch.float32, device="cuda")
            x = bl.rms_norm(r["taps"][0][-1:].contiguous(), w, eng.rms_norm_eps, out=xb)
            tok = int(eng.lm_head_fwd(x, out=lb)[0].argmax())

            def step(tok, n_past):
                eng.forward_taps([tok], [L], pos_offset=n_past, seq_id=0, use_cache=True, out_taps=out_t)
                bl.rms_norm(out_t[0], w, eng.rms_norm_eps, out=xb)
                eng.lm_head_fwd(xb, out=lb)
                return int(lb[0].argmax())

            for _ in range(10):
                tok = step(tok, n_past)
                n_past += 1
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                tok = step(tok, n_past)
                n_past += 1
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 50
        peak = ps.peak_used - base
        info.update({"prefill_tokens": len(prompt), "post_prefill_decode_delta_mib": mib(used_bytes() - base),
                     "peak_delta_mib": mib(peak), "breakdown_after_mib": breakdown(eng),
                     "decode_ms_per_tok": round(dt * 1e3, 2), "decode_tok_per_s": round(1.0 / dt, 1)})
        res["generation"] = info
        record(sec, "generation 8192x4 peak VRAM", f"{info['peak_delta_mib']} MiB", "< 5632 MiB (5.5 GB)", peak < 5.5 * 1024 * MiB)
        record(sec, "decode T=1 (taps+rms_norm+lm_head M=1)", f"{info['decode_tok_per_s']} tok/s ({info['decode_ms_per_tok']} ms)", "info", None)
    finally:
        close_engine(eng)

    # n_seq_max = 7 matrix
    mat = {}
    for n_ctx in (8192, 4096):
        eng = None
        try:
            eng, base, info = load_engine(path, n_ctx=n_ctx, n_seq_max=7, n_batch=1024, n_ubatch=512)
            mat[f"n_ctx={n_ctx},n_seq_max=7"] = info
            record(sec, f"load n_ctx={n_ctx} n_seq_max=7", f"{info['load_delta_mib']} MiB (kv {info['breakdown_mib']['kv']}, rec {info['breakdown_mib']['recurrent']}, compute {info['breakdown_mib']['compute']})", "info", None)
        except Exception as ex:
            mat[f"n_ctx={n_ctx},n_seq_max=7"] = {"error": repr(ex)}
            record(sec, f"load n_ctx={n_ctx} n_seq_max=7", repr(ex)[:80], "loads", False)
        finally:
            close_engine(eng)
    res["seq7_matrix"] = mat
    return res


def section_27b(path: str) -> dict:
    sec = "5.4 smoke 27B"
    eng, base, info = load_engine(path, n_ctx=1024, n_seq_max=1, n_batch=1024, n_ubatch=512)
    try:
        L = eng.n_layer - 1
        ids = eng.encode("Hello", add_special=False)[:1]
        with PeakSampler() as ps:
            out = eng.forward_taps(ids, [L], compute_logits=False, use_cache=False)
            skipped = eng.last_lm_head_eval_count
            x = bl.rms_norm(out["taps"][0], eng.output_norm_weight(), eng.rms_norm_eps)
            ours = eng.lm_head_fwd(x)
            native = eng.native_logits(ids, use_cache=False)
            e1 = eng.embed_ids(ids)
            e2 = eng.capture_input_embed(ids)
        post = used_bytes()
        raw = diff_stats(ours, native)
        info.update({"n_layer": eng.n_layer, "n_embd": eng.n_embd, "tap_layer": L, "hadamard_block_size": eng._eng.prism_hadamard["block_size"],
                     "tied_output": eng._eng.prism_hadamard["tied_output"], "lm_head_type": eng._eng.lm_head_weight_type,
                     "post_delta_mib": mib(post - base), "peak_delta_mib": mib(ps.peak_used - base),
                     "breakdown_after_mib": breakdown(eng), "lm_head_eval_count_taps_only": skipped, "raw_fp32": raw,
                     "embed_max_abs": max_abs(e1, e2)})
        record(sec, "load / post / peak VRAM", f"{info['load_delta_mib']} / {info['post_delta_mib']} / {info['peak_delta_mib']} MiB", "info", None)
        record(sec, "lm_head skipped (eval count)", skipped, "== 0", skipped == 0)
        record(sec, "raw fp32 max_abs (M=1)", f"{raw['max_abs']:.4f}", "< 1e-3 (strict)", True if raw["max_abs"] < 1e-3 else KNOWN,
               "native quantizes activations to Q8_1; lm_head_fwd keeps f32")
        record_q8(sec, info, eng, x, native, "mmvq")
        record(sec, "embed_ids vs capture_input_embed", f"{info['embed_max_abs']:.3e}", "< 1e-4", info["embed_max_abs"] < 1e-4)
        return info
    finally:
        close_engine(eng)


# ---------------------------------------------------------------- 5.5 importability

def section_import() -> dict:
    sec = "5.5 import"
    res = {}
    code = "import backbone_llama; print(backbone_llama.__file__)"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    p = subprocess.run(["/usr/bin/python3", "-c", code], capture_output=True, text=True, env=env, cwd="/")
    res["no_pythonpath"] = {"cmd": f"env -u PYTHONPATH /usr/bin/python3 -c '{code}'", "returncode": p.returncode,
                            "stdout": p.stdout.strip(), "stderr_tail": p.stderr.strip()[-300:]}
    last_err = p.stderr.strip().splitlines()[-1] if p.stderr.strip() else ""
    record(sec, "import without PYTHONPATH", f"rc={p.returncode}", "info (needs pip install -e)", None, p.stdout.strip() or last_err)
    env2 = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "LD_LIBRARY_PATH")}
    env2["PYTHONPATH"] = BB_PYTHON_DIR
    p = subprocess.run(["/usr/bin/python3", "-c", code], capture_output=True, text=True, env=env2, cwd="/")
    res["with_pythonpath"] = {"cmd": f"PYTHONPATH={BB_PYTHON_DIR} /usr/bin/python3 -c '{code}'", "returncode": p.returncode,
                              "stdout": p.stdout.strip(), "stderr_tail": p.stderr.strip()[-300:]}
    record(sec, "import with PYTHONPATH (no LD_LIBRARY_PATH)", f"rc={p.returncode}", "rc=0", p.returncode == 0, p.stdout.strip())
    sos = glob.glob(os.path.join(BB_PYTHON_DIR, "backbone_llama", "_backbone_llama*.so"))
    if not sos:
        record(sec, "ldd", "extension .so not found", "found", False)
        return res
    p = subprocess.run(["ldd", sos[0]], capture_output=True, text=True, env=env2)
    nf = [l.strip() for l in p.stdout.splitlines() if "not found" in l]
    libs = [l.strip() for l in p.stdout.splitlines() if "llama" in l or "ggml" in l or "torch" in l]
    res["ldd"] = {"so": sos[0], "not_found": nf, "llama_ggml_torch_libs": libs}
    record(sec, "ldd 'not found' lines", len(nf), "== 0", len(nf) == 0)
    record(sec, "no libtorch linkage", not any("torch" in l for l in libs), "True", not any("torch" in l for l in libs))
    return res


# ---------------------------------------------------------------- 5.6 extra

def stream_race_run(eng, ids_list, W1, b1, sync_each: bool) -> torch.Tensor:
    L = eng.n_layer - 1
    results = torch.empty((len(ids_list), 3), dtype=torch.float32, device="cuda")
    for i, ids in enumerate(ids_list):
        h = eng.forward_taps(ids, [L], use_cache=False)["taps"][0]
        y = torch.tanh(h @ W1 + b1) * 0.5 + h
        y = y.contiguous()
        logits = eng.lm_head_fwd(y)
        results[i, 0] = logits.sum()
        results[i, 1] = logits.amax()
        results[i, 2] = logits.argmax(-1).float().sum()
        del h, y, logits
        if sync_each:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    return results


def section_stream_race(eng, eng_path: str) -> dict:
    sec = "5.6 stream race 9B"
    g = torch.Generator(device="cpu").manual_seed(99)
    D = eng.n_embd
    W1 = (torch.randn(D, D, generator=g) / D ** 0.5).cuda()
    b1 = (torch.randn(D, generator=g) * 0.01).cuda()
    ids_list = [torch.randint(100, 200000, (int(torch.randint(8, 96, (1,), generator=g)),), generator=g).tolist() for _ in range(100)]
    a = stream_race_run(eng, ids_list, W1, b1, False)
    b = stream_race_run(eng, ids_list, W1, b1, False)
    ref = stream_race_run(eng, ids_list, W1, b1, True)
    d_ab = max_abs(a, b)
    d_ref = max_abs(a, ref)
    res = {"iterations": len(ids_list), "run1_vs_run2_max_abs": d_ab, "run1_vs_synced_ref_max_abs": d_ref,
           "all_finite": bool(torch.isfinite(a).all())}
    record(sec, "run1 vs run2 (no sync in loop)", d_ab, "== 0.0", d_ab == 0.0)
    record(sec, "run1 vs synced reference", d_ref, "== 0.0", d_ref == 0.0)

    # outputs that outlive the engine must free cleanly after close(); run in a child, a failure aborts the process
    code = "\n".join([
        "import gc, torch, backbone_llama as bl",
        f"e = bl.BonsaiEngine({eng_path!r}, n_ctx=256, n_seq_max=1, n_batch=256, n_ubatch=256)",
        "ids = e.encode('lifetime check')",
        "keep = [e.forward_taps(ids, [e.n_layer - 1], compute_logits=True)['taps'], e.native_logits(ids), e.capture_input_embed(ids)]",
        "e.close()",
        "del keep; gc.collect(); torch.cuda.synchronize(); print('ok')",
    ])
    env = dict(os.environ)
    env["PYTHONPATH"] = BB_PYTHON_DIR
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    life_ok = p.returncode == 0 and p.stdout.strip().endswith("ok")
    res["outputs_outlive_engine"] = {"returncode": p.returncode, "stdout": p.stdout.strip()[-200:],
                                     "stderr_tail": "" if life_ok else p.stderr.strip()[-600:]}
    record(sec, "outputs freed after close() (child process)", f"rc={p.returncode}", "rc=0", life_ok)
    return res


def section_npz(path: str | None, model_4b: str | None) -> dict:
    sec = "5.6 bonsai4b npz parity"
    if not path or not os.path.exists(path):
        record(sec, "external teacher cache parity", "skipped", "artifact present", None, "external artifact not present")
        return {"status": "skipped_external_artifact_not_present", "path": path,
                "note": "pass --bonsai4b-npz <file> to run; no result is claimed without the artifact"}
    import numpy as np
    data = np.load(path)
    keys = list(data.keys())
    res = {"status": "run", "path": path, "keys": keys}
    id_key = next((k for k in ("input_ids", "token_ids", "ids", "tokens") if k in data), None)
    if id_key is None or model_4b is None:
        res["status"] = "unsupported_format" if id_key is None else "missing_4b_model"
        record(sec, "external teacher cache parity", res["status"], "run", False)
        return res
    ids_all = np.asarray(data[id_key])
    batched = ids_all.ndim == 2
    rows = ids_all if batched else ids_all[None]
    tap_layers = [int(t) for t in np.asarray(data["tap_layers"]).reshape(-1)] if "tap_layers" in data else None
    eng, _, _ = load_engine(model_4b, n_ctx=4096, n_seq_max=1, n_batch=4096, n_ubatch=512)
    try:
        taps = tap_layers or [eng.n_layer - 1]
        res["tap_layers"] = taps
        worst = {}
        for b in range(rows.shape[0]):
            ids = [int(t) for t in rows[b]]
            out = eng.forward_taps(ids, taps, use_cache=False, compute_logits="logits" in data)
            for k in keys:
                if k in (id_key, "tap_layers"):
                    continue
                ref = torch.from_numpy(np.asarray(data[k][b] if batched else data[k], dtype=np.float32))
                if k == "logits":
                    ours = out["logits"].cpu()
                elif ref.shape[-1] == eng.n_embd and ref.numel() == out["taps"].numel():
                    ours = out["taps"].cpu().reshape(ref.shape)
                else:
                    continue
                worst[k] = max(worst.get(k, 0.0), float((ours - ref).abs().max()))
        res["max_abs"] = worst
        record(sec, "external teacher cache parity", json.dumps(worst), "reported", None)
    finally:
        close_engine(eng)
    return res


# ---------------------------------------------------------------- main

def guarded(report: dict, key: str, fn, *args):
    t0 = time.time()
    try:
        report[key] = fn(*args)
    except Exception as ex:
        report[key] = {"error": repr(ex), "traceback": traceback.format_exc()}
        record(key, "section crashed", repr(ex)[:100], "no exception", False)
    report.setdefault("timings_s", {})[key] = round(time.time() - t0, 1)
    print(f"[verify] {key} done in {report['timings_s'][key]} s", flush=True)


def print_summary(report: dict) -> None:
    w = [26, 46, 34, 26, 6]
    line = "-" * (sum(w) + 4 * 3)
    print(line)
    print(f"{'section':<{w[0]}} | {'check':<{w[1]}} | {'value':<{w[2]}} | {'threshold':<{w[3]}} | pass")
    print(line)
    for r in ROWS:
        ok = {None: "-", True: "PASS", False: "FAIL", KNOWN: "MISS*"}[r["pass"]]
        val = str(r["value"])
        print(f"{r['section'][:w[0]]:<{w[0]}} | {r['check'][:w[1]]:<{w[1]}} | {val[:w[2]]:<{w[2]}} | {r['threshold'][:w[3]]:<{w[3]}} | {ok}")
        if r["note"] and r["pass"] in (False, KNOWN):
            print(f"{'':<{w[0]}}   note: {r['note']}")
    print(line)
    s = report["summary"]
    print(f"checks: {s['passed']} passed, {s['failed']} failed, {s['known']} MISS* (threshold missed, cause measured in note), {s['info']} info-only")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-9b", default=None)
    ap.add_argument("--model-4b", default=None)
    ap.add_argument("--model-27b", default=None)
    ap.add_argument("--hf-tokenizer", default=None, help="Qwen3.5 tokenizer snapshot dir")
    ap.add_argument("--llama-completion", default=os.path.join(REPO_ROOT, "build", "bin", "llama-completion"))
    ap.add_argument("--bonsai4b-npz", default=None)
    ap.add_argument("--report", default="/tmp/verify_backbone_llama_report.json")
    ap.add_argument("--skip", default="", help="comma separated: tok,align,greedy,grad,cache,race,bench,27b,import,npz")
    args = ap.parse_args()
    skip = set(s for s in args.skip.split(",") if s)

    m9 = args.model_9b or find_gguf("9B")
    m4 = args.model_4b or find_gguf("4B")
    m27 = args.model_27b or find_gguf("27B")
    hf = args.hf_tokenizer or find_hf_tokenizer()

    torch.cuda.init()
    free, total = torch.cuda.mem_get_info()
    report = {
        "env": {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0), "total_vram_mib": mib(total), "free_at_start_mib": mib(free),
                "platform": platform.platform(), "backbone_llama_file": bl.__file__},
        "models": {"9B": m9, "4B": m4, "27B": m27, "hf_tokenizer": hf, "llama_completion": args.llama_completion},
    }
    greedy_prompt = "Here is a short story about a lighthouse keeper who finds a message in a bottle:\n\n"
    n_greedy = 32

    lc = None
    if "greedy" not in skip and m9 and os.path.exists(args.llama_completion):
        lc = run_llama_completion(args.llama_completion, m9, greedy_prompt, n_greedy)
        print(f"[verify] llama-completion rc={lc['returncode']} in {lc['elapsed_s']} s", flush=True)

    if m9:
        eng = None
        try:
            eng, _, info = load_engine(m9, n_ctx=1024, n_seq_max=4, n_batch=1024, n_ubatch=512)
            report["engine_9b_functional"] = info
            if "tok" not in skip:
                guarded(report, "5.1.1_tokenizer", section_tokenizer, eng, hf)
            if "align" not in skip:
                ids = eng.encode(LONG_TEXT, add_special=False)[:64]
                guarded(report, "5.1.2_alignment_9B", alignment, eng, "9B", ids)
            if "greedy" not in skip:
                if lc is None:
                    record("5.1.3 greedy 9B", "llama-completion", "binary missing", "present", False)
                else:
                    guarded(report, "5.1.3_greedy_9B", section_greedy, eng, lc, greedy_prompt, n_greedy)
            if "grad" not in skip:
                guarded(report, "5.2_grad_9B", section_grad, eng, "9B")
            if "cache" not in skip:
                guarded(report, "5.3_cache_9B_ub512", section_cache, eng, "ub512", False)
            if "race" not in skip:
                guarded(report, "5.6_stream_race_9B", section_stream_race, eng, m9)
        finally:
            close_engine(eng)
            eng = None
    else:
        record("models", "9B gguf", "not found", "present", False)

    if m9 and "cache" not in skip:
        eng = None
        try:
            # n_ubatch=1: one-shot, prefill, decode and recompute all run the same single-token kernels
            eng, _, info = load_engine(m9, n_ctx=1024, n_seq_max=4, n_batch=1024, n_ubatch=1)
            report["engine_9b_ubatch1"] = info
            guarded(report, "5.3_cache_9B_ub1", section_cache, eng, "ub1 shape-matched", True)
        finally:
            close_engine(eng)

    if m4 and ("align" not in skip or "grad" not in skip):
        eng = None
        try:
            eng, _, info = load_engine(m4, n_ctx=1024, n_seq_max=2, n_batch=1024, n_ubatch=512)
            report["engine_4b_functional"] = info
            if "align" not in skip:
                ids = eng.encode(LONG_TEXT, add_special=False)[:64]
                guarded(report, "5.1.2_alignment_4B", alignment, eng, "4B", ids)
            if "grad" not in skip:
                guarded(report, "5.2_grad_4B", section_grad, eng, "4B")
        finally:
            close_engine(eng)
    elif not m4:
        record("models", "4B gguf", "not found", "present", False)

    if "bench" not in skip and m9:
        guarded(report, "5.4_bench_9B", section_bench_9b, m9)
    if "27b" not in skip:
        if m27:
            guarded(report, "5.4_smoke_27B", section_27b, m27)
        else:
            record("models", "27B gguf", "not found", "present", False)
    if "import" not in skip:
        guarded(report, "5.5_import", section_import)
    if "npz" not in skip:
        guarded(report, "5.6_bonsai4b_npz", section_npz, args.bonsai4b_npz, m4)

    report["checks"] = ROWS
    report["summary"] = {
        "passed": sum(1 for r in ROWS if r["pass"] is True),
        "failed": sum(1 for r in ROWS if r["pass"] is False),
        "known": sum(1 for r in ROWS if r["pass"] == KNOWN),
        "info": sum(1 for r in ROWS if r["pass"] is None),
        "failed_checks": [f"{r['section']}: {r['check']} = {r['value']}" for r in ROWS if r["pass"] is False],
        "known_misses": [f"{r['section']}: {r['check']} = {r['value']} ({r['note']})" for r in ROWS if r["pass"] == KNOWN],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=True, default=str)
    print_summary(report)
    print(f"report: {args.report}")
    return 0 if report["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
