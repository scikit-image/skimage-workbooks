// Latency of the loop-carried `score` chain alone, no stores.
// Each loop body is unrolled 4x; cycles per step at 3.49 GHz.
#include <stdio.h>
#include <time.h>
#include <stdint.h>
static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
#define N 100000000L
#define R4(x) x x x x

// What clang emitted for `if`: mask from sign bit fused into bic.
static int64_t chain_bic_shift(int64_t s, int64_t inc, int64_t neg2D) {
    int64_t n = N / 4, t;
    __asm__ volatile(
        "1:\n" R4("bic %[t], %[m], %[s], asr #63\n add %[s], %[s], %[i]\n add %[s], %[s], %[t]\n")
        "subs %[n], %[n], #1\n b.ne 1b\n"
        : [s] "+r"(s), [n] "+r"(n), [t] "=&r"(t) : [i] "r"(inc), [m] "r"(neg2D) : "cc");
    return s;
}
// Same, with the shift as its own instruction.
static int64_t chain_asr_bic(int64_t s, int64_t inc, int64_t neg2D) {
    int64_t n = N / 4, t;
    __asm__ volatile(
        "1:\n" R4("asr %[t], %[s], #63\n bic %[t], %[m], %[t]\n add %[s], %[s], %[i]\n add %[s], %[s], %[t]\n")
        "subs %[n], %[n], #1\n b.ne 1b\n"
        : [s] "+r"(s), [n] "+r"(n), [t] "=&r"(t) : [i] "r"(inc), [m] "r"(neg2D) : "cc");
    return s;
}
// A conditional select instead: cmp, csel, add.
static int64_t chain_csel(int64_t s, int64_t inc, int64_t neg2D) {
    int64_t n = N / 4, t;
    __asm__ volatile(
        "1:\n" R4("cmp %[s], #0\n csel %[t], %[m], xzr, ge\n add %[s], %[s], %[i]\n add %[s], %[s], %[t]\n")
        "subs %[n], %[n], #1\n b.ne 1b\n"
        : [s] "+r"(s), [n] "+r"(n), [t] "=&r"(t) : [i] "r"(inc), [m] "r"(neg2D) : "cc");
    return s;
}
// Lower bound: the chain is a single add.
static int64_t chain_add(int64_t s, int64_t inc, int64_t neg2D) {
    int64_t n = N / 4;
    __asm__ volatile(
        "1:\n" R4("add %[s], %[s], %[i]\n")
        "subs %[n], %[n], #1\n b.ne 1b\n"
        : [s] "+r"(s), [n] "+r"(n) : [i] "r"(inc), [m] "r"(neg2D) : "cc");
    return s;
}
int main(void) {
    const int64_t D = 100000, d = 41421;   // slope 0.4142
    int64_t (*fs[])(int64_t, int64_t, int64_t) = {chain_bic_shift, chain_asr_bic, chain_csel, chain_add};
    const char* names[] = {"bic with asr operand + add (clang's `if`)",
                           "asr; bic; add", "cmp; csel; add", "add only"};
    for (int j = 0; j < 4; ++j) {
        double best = 1e9; int64_t sink = 0;
        for (int r = 0; r < 7; ++r) {
            double t0 = now(); sink += fs[j](2 * d - D, 2 * d, -2 * D);
            double t = now() - t0; if (t < best) best = t;
        }
        printf("%-44s %.2f cycles/step  (sink %lld)\n", names[j], best / N * 3.49e9, (long long)(sink & 1));
    }
}
