# Bresenham fixture binaries (not needed for `make html` at the repo root).
SHELL := bash

.PHONY: all clean

all: zingl_line3d itk_harness/itk_bresenham

zingl_line3d: zingl_line3d.c
	$(CC) -O2 -o $@ $<

itk_harness/itk_bresenham:
	$(MAKE) -C itk_harness

clean:
	rm -f zingl_line3d
	$(MAKE) -C itk_harness clean