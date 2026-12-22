// The C++ `walk_branch<2>` shape: a loop over axes with `if (i == major)
// continue;` around the same `if (score >= 0)` step.
#include <stddef.h>
typedef ptrdiff_t intp;
__attribute__((noinline)) void k_generic2(intp* out, intp n_steps, int major,
                                          const intp* start, const intp* delta,
                                          const intp* step) {
    intp at[2], score[2], inc[2];
    const intp n_out = n_steps + 1, two_major = 2 * n_steps;
    for (int i = 0; i < 2; ++i) {
        at[i] = start[i];
        score[i] = 2 * delta[i] - n_steps;
        inc[i] = 2 * delta[i];
    }
    for (intp k = 0; k < n_steps; ++k) {
        for (int i = 0; i < 2; ++i) {
            out[i * n_out + k] = at[i];
            if (i == major) continue;
            if (score[i] >= 0) {
                at[i] += step[i];
                score[i] -= two_major;
            }
            score[i] += inc[i];
        }
        at[major] += step[major];
    }
}
