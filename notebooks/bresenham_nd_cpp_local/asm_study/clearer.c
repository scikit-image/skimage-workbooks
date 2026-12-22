// Candidate spellings of "step the minor axis when score >= 0, as a branch".
#include <stddef.h>
typedef ptrdiff_t intp;

#define HEAD(name)                                                           \
    __attribute__((noinline)) void name(intp* row_major, intp* row_minor,    \
                                        intp n_steps, intp at_major,         \
                                        intp at_minor, intp st_major,        \
                                        intp st_minor, intp d_minor) {       \
        intp score = 2 * d_minor - n_steps;                                  \
        const intp inc = 2 * d_minor, two_major = 2 * n_steps;               \
        for (intp k = 0; k < n_steps; ++k) {                                 \
            row_major[k] = at_major;                                         \
            row_minor[k] = at_minor;
#define TAIL                                                                 \
            at_major += st_major;                                            \
        }                                                                    \
    }

// a. if / else, both arms explicit.
HEAD(c_if_else)
            if (score >= 0) {
                at_minor += st_minor;
                score += inc - two_major;
            } else {
                score += inc;
            }
TAIL

// b. __builtin_expect: claim the step is unlikely.
HEAD(c_expect0)
            if (__builtin_expect(score >= 0, 0)) {
                at_minor += st_minor;
                score -= two_major;
            }
            score += inc;
TAIL

// c. __builtin_expect_with_probability, honest 50%.
HEAD(c_expect50)
            if (__builtin_expect_with_probability(score >= 0, 1, 0.5)) {
                at_minor += st_minor;
                score -= two_major;
            }
            score += inc;
TAIL

// d. A named barrier: the empty asm, behind a name that says why.
#if defined(__GNUC__) || defined(__clang__)
#define KEEP_AS_BRANCH() __asm__ volatile("")
#else
#define KEEP_AS_BRANCH() ((void)0)
#endif
HEAD(c_keep_branch)
            if (score >= 0) {
                KEEP_AS_BRANCH();
                at_minor += st_minor;
                score -= two_major;
            }
            score += inc;
TAIL
