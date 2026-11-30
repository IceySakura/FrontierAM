CXX ?= g++
CXXFLAGS ?= -O3 -march=x86-64-v2 -fno-math-errno
LDFLAGS ?= -llapacke -lopenblas

solver: native.cpp
	$(CXX) $(CXXFLAGS) -std=c++17 -o $@ $< $(LDFLAGS)

clean:
	rm -f solver
