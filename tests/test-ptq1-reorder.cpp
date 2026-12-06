// PTQ1_0 reordered layout: decode both layouts and compare the trits.
//
// The multi-column matmul kernel reads a 34-byte reordered copy of every 128-weight block.
// The copy is lossless, so this decodes the stored bytes and the reordered bytes with two
// independent traversals and checks that they produce the same trits.

#include "../ggml/src/ggml-cpu/ptq1_0-reorder.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

#define QK_PTQ1_0 128

// element order of dequantize_row_ptq1_0
static void decode_native(const uint8_t * blk, int8_t * q) {
    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};

    int o = 0;
    // qs[0..15]: five trits per byte, stage 16
    for (size_t n = 0; n < 5; ++n) {
        for (size_t m = 0; m < 16; ++m) {
            const uint8_t v = (uint8_t) (blk[m] * pow3[n]);
            q[o++] = (int8_t) ((((uint16_t) v * 3) >> 8) - 1);
        }
    }
    // qs[16..23]: five trits per byte, stage 8
    for (size_t n = 0; n < 5; ++n) {
        for (size_t m = 0; m < 8; ++m) {
            const uint8_t v = (uint8_t) (blk[16 + m] * pow3[n]);
            q[o++] = (int8_t) ((((uint16_t) v * 3) >> 8) - 1);
        }
    }
    // qh[0..1]: four trits per byte
    for (size_t n = 0; n < 4; ++n) {
        for (size_t h = 0; h < 2; ++h) {
            const uint8_t v = (uint8_t) (blk[24 + h] * pow3[n]);
            q[o++] = (int8_t) ((((uint16_t) v * 3) >> 8) - 1);
        }
    }
}

// byte b holds elements {b, b+32, b+64, b+96} in bit slots [0:1], [2:3], [4:5], [6:7]
static void decode_reordered(const uint8_t * blk, int8_t * q) {
    for (int b = 0; b < 32; ++b) {
        q[     b] = (int8_t) ( (blk[b]      ) & 3) - 1;
        q[32 + b] = (int8_t) ( (blk[b] >> 2) & 3) - 1;
        q[64 + b] = (int8_t) ( (blk[b] >> 4) & 3) - 1;
        q[96 + b] = (int8_t) ( (blk[b] >> 6) & 3) - 1;
    }
}

static uint64_t g_rng = 0x5eed2b17ULL;

static uint32_t rng_next(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t) (g_rng >> 32);
}

int main() {
    const int nblocks = 2560;

    int bad_trits = 0;
    int bad_scales = 0;

    for (int i = 0; i < nblocks; ++i) {
        uint8_t src[28];
        for (size_t j = 0; j < sizeof(src); ++j) {
            src[j] = (uint8_t) rng_next();
        }

        uint8_t dst[GGML_PTQ1_0_REORDER_BLOCK_SIZE];
        ggml_ptq1_0_reorder_block(src, dst);

        int8_t qn[QK_PTQ1_0];
        int8_t qr[QK_PTQ1_0];
        decode_native(src, qn);
        decode_reordered(dst, qr);

        for (int j = 0; j < QK_PTQ1_0; ++j) {
            if (qn[j] != qr[j]) {
                ++bad_trits;
            }
        }
        if (memcmp(src + 26, dst + 32, 2) != 0) {
            ++bad_scales;
        }
    }

    printf("  reorder: %d blocks decoded both ways, %d mismatching trits, %d mismatching scales\n",
           nblocks, bad_trits, bad_scales);
    printf("  %s\n", bad_trits == 0 && bad_scales == 0
           ? "PTQ1_0 reorder lossless PASS" : "PTQ1_0 reorder lossless FAIL");

    return bad_trits == 0 && bad_scales == 0 ? 0 : 1;
}
