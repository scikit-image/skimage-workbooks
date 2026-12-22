# ITK BresenhamLine driver for compare_itk.py; see README.md.
SHELL := bash

BIN = itk_bresenham

.PHONY: all clean

all: $(BIN)

$(BIN): driver.cxx $(wildcard *.h *.hxx)
	$(CXX) -std=c++17 -O2 -I. -o $@ $<

clean:
	rm -f $(BIN)