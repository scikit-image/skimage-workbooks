// e. C++20 [[likely]] / [[unlikely]].
#include <cstddef>
typedef std::ptrdiff_t intp;
extern "C" __attribute__((noinline)) void c_unlikely(
        intp* row_major, intp* row_minor, intp n_steps, intp at_major,
        intp at_minor, intp st_major, intp st_minor, intp d_minor) {
    intp score = 2 * d_minor - n_steps;
    const intp inc = 2 * d_minor, two_major = 2 * n_steps;
    for (intp k = 0; k < n_steps; ++k) {
        row_major[k] = at_major;
        row_minor[k] = at_minor;
        if (score >= 0) [[unlikely]] {
            at_minor += st_minor;
            score -= two_major;
        }
        score += inc;
        at_major += st_major;
    }
}
