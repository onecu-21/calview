DPCPP ?= $(HOME)/opt/dpcpp-nightly-2026-12-12
CUDA  ?= /usr/local/cuda

CXXFLAGS = -std=c++20 -O3 -Wall -fsycl -fsycl-targets=nvptx64-nvidia-cuda --cuda-path=$(CUDA) \
           -Wno-unknown-cuda-version $(shell pkg-config --cflags sdl3)
LDFLAGS  = -Wl,-rpath,$(DPCPP)/lib
LDLIBS   = $(shell pkg-config --libs sdl3)

calview: src/main.cpp src/workloads.hpp src/tensorphys.hpp
	$(DPCPP)/bin/clang++ $(CXXFLAGS) $< -o $@ $(LDFLAGS) $(LDLIBS)

test: calview
	./calview --selftest

clean:
	rm -f calview

.PHONY: test clean
