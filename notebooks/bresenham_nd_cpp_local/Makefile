# Extension modules and asm_study timing binaries; see README.md.
SHELL := bash

PYTHON ?= python

.PHONY: all extensions asm_study clean

all: extensions

extensions:
	$(PYTHON) setup.py build_ext --inplace

asm_study:
	$(MAKE) -C asm_study

clean:
	rm -rf build
	rm -f *.so *.o _bresenham.c _bresenham_capi.c
	$(MAKE) -C asm_study clean