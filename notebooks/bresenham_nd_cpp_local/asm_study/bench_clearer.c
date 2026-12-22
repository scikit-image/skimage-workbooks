// Time the four kernels in plain C: ns and cycles (M2 P-core, 3.49 GHz) per pixel.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stddef.h>
typedef ptrdiff_t intp;
typedef void (*kern)(intp*, intp*, intp, intp, intp, intp, intp, intp);
void c_if_else(intp*, intp*, intp, intp, intp, intp, intp, intp);
void c_expect0(intp*, intp*, intp, intp, intp, intp, intp, intp);
void c_keep_branch(intp*, intp*, intp, intp, intp, intp, intp, intp);
void c_unlikely(intp*, intp*, intp, intp, intp, intp, intp, intp);

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char** argv) {
    const intp L = argc > 1 ? atol(argv[1]) : 100000;
    intp* a = malloc(L * sizeof(intp));
    intp* b = malloc(L * sizeof(intp));
    intp* ref = malloc(L * sizeof(intp));
    kern ks[] = {c_if_else, c_expect0, c_keep_branch, c_unlikely};
    const char* names[] = {"if/else", "expect 0", "KEEP_AS_BRANCH", "[[unlikely]]"};
    struct { const char* name; double frac; } slopes[] = {
        {"0", 0.0}, {"1/7", 1.0 / 7}, {"3/7", 3.0 / 7}, {"0.4142..", 0.41421356},
        {"1/2", 0.5}, {"0.6180..", 0.61803399}, {"1", 1.0}};
    printf("L=%ld, ns per pixel (cycles at 3.49 GHz), best of 200\n", (long)L);
    printf("%10s", "slope");
    for (int j = 0; j < 4; ++j) printf("%18s", names[j]);
    printf("\n");
    for (size_t s = 0; s < sizeof slopes / sizeof slopes[0]; ++s) {
        const intp d = (intp)(slopes[s].frac * L);
        printf("%10s", slopes[s].name);
        for (int j = 0; j < 4; ++j) {
            double best = 1e9;
            for (int r = 0; r < 200; ++r) {
                double t0 = now();
                ks[j](a, b, L, 0, 0, 1, 1, d);
                double t = now() - t0;
                if (t < best) best = t;
            }
            if (j == 0) memcpy(ref, b, L * sizeof(intp));
            else if (memcmp(ref, b, L * sizeof(intp))) printf("MISMATCH");
            const double ns = best / L * 1e9;
            printf("%11.3f (%4.2f)", ns, ns * 3.49);
        }
        printf("\n");
    }
    return 0;
}
