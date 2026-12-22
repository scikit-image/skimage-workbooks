// The 2-D minor-axis walk from `_walk_branch_2d` in _bresenham_capi.pyx,
// in four code shapes. Identical output; only the control flow differs.
#include <stddef.h>
typedef ptrdiff_t intp;

#define KERNEL_HEAD(name)                                                    \
    __attribute__((noinline)) void name(intp* row_major, intp* row_minor,    \
                                        intp n_steps, intp at_major,         \
                                        intp at_minor, intp st_major,        \
                                        intp st_minor, intp d_minor) {       \
        intp score = 2 * d_minor - n_steps;                                  \
        const intp inc = 2 * d_minor, two_major = 2 * n_steps;               \
        for (intp k = 0; k < n_steps; ++k) {                                 \
            row_major[k] = at_major;                                         \
            row_minor[k] = at_minor;

#define KERNEL_TAIL                                                          \
            score += inc;                                                    \
            at_major += st_major;                                            \
        }                                                                    \
    }

// 1. `if`, as first written.
KERNEL_HEAD(k_if)
            if (score >= 0) {
                at_minor += st_minor;
                score -= two_major;
            }
KERNEL_TAIL

// 2. `while`, as in `_line`.
KERNEL_HEAD(k_while)
            while (score >= 0) {
                at_minor += st_minor;
                score -= two_major;
            }
KERNEL_TAIL

// 3. `if` with an empty asm statement in the body: the compiler cannot
//    speculate the body, so it must keep a real branch.
KERNEL_HEAD(k_if_barrier)
            if (score >= 0) {
                __asm__ volatile("");
                at_minor += st_minor;
                score -= two_major;
            }
KERNEL_TAIL

// 4. Explicit branchless arithmetic (the C++ "uniform" form).
KERNEL_HEAD(k_mask)
            const intp fire = score >= 0;
            at_minor += fire * st_minor;
            score -= fire * two_major;
KERNEL_TAIL
