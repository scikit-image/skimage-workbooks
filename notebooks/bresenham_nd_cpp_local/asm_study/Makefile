# Branch vs branchless inner-loop study; commands match README.md.
SHELL := bash

CC ?= clang
CXX ?= clang++

.PHONY: all clean

all: bench chain bench_clearer kernels.s kernels.ll x86.s

bench: bench.c kernels.c
	$(CC) -O3 -o $@ bench.c kernels.c

chain: chain.c
	$(CC) -O2 -o $@ $<

bench_clearer: bench_clearer.c clearer.c clearer_cpp.cpp
	$(CXX) -O3 -std=c++17 -o $@ bench_clearer.c clearer.c clearer_cpp.cpp

kernels.s: kernels.c
	$(CC) -O3 -S -o $@ $<

kernels.ll: kernels.c
	$(CC) -O3 -S -emit-llvm -o $@ $<

x86.s: kernels.c
	$(CC) -O3 -target x86_64-linux-gnu -march=x86-64-v3 -S -o $@ $<

clean:
	rm -f bench chain bench_clearer kernels.s kernels.ll x86.s *.o