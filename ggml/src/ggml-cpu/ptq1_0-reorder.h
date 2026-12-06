#pragma once

// PTQ1_0 reordered block layout used by the multi-column matmul kernel.
//
// A stored block (see block_ptq1_0) packs five trits per byte in base 3, which costs about 46 integer ops to unpack per 128 weights. The reordered copy spends 34 bytes per block instead of 28 (+21% bytes) and unpacks in 7:
//
//   32 packed bytes: byte b holds the trits of elements {b, b+32, b+64, b+96}, slot s in bits [2s, 2s+1] is element b + 32*s
//    2 bytes:        the fp16 scale, unchanged
//
// Trit codes are 0,1,2 for -1,0,1. Slot s unpacks to a consecutive 32-element run, so it lines up with one Q8_0 sub-block and needs no cross-lane permute.
// The element order of the source block is the one dequantize_row_ptq1_0 produces.

#include <stdint.h>
#include <string.h>

#define GGML_PTQ1_0_REORDER_BLOCK_SIZE 34

// src: one 28-byte block_ptq1_0, dst: one 34-byte reordered block
static inline void ggml_ptq1_0_reorder_block(const uint8_t * src, uint8_t * dst) {
    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};

    uint8_t code[128];
    int o = 0;

    // qs[0..15]: five trits per byte, stage 16
    for (size_t n = 0; n < 5; ++n) {
        for (size_t m = 0; m < 16; ++m) {
            const uint8_t v = (uint8_t) (src[m] * pow3[n]);
            code[o++] = (uint8_t) (((uint16_t) v * 3) >> 8);
        }
    }
    // qs[16..23]: five trits per byte, stage 8
    for (size_t n = 0; n < 5; ++n) {
        for (size_t m = 0; m < 8; ++m) {
            const uint8_t v = (uint8_t) (src[16 + m] * pow3[n]);
            code[o++] = (uint8_t) (((uint16_t) v * 3) >> 8);
        }
    }
    // qh[0..1]: four trits per byte
    for (size_t n = 0; n < 4; ++n) {
        for (size_t h = 0; h < 2; ++h) {
            const uint8_t v = (uint8_t) (src[24 + h] * pow3[n]);
            code[o++] = (uint8_t) (((uint16_t) v * 3) >> 8);
        }
    }

    for (size_t b = 0; b < 32; ++b) {
        dst[b] = (uint8_t) (code[b] | (code[32 + b] << 2) | (code[64 + b] << 4) | (code[96 + b] << 6));
    }
    memcpy(dst + 32, src + 26, 2);
}
