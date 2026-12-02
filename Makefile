CXX        := g++
ARCH_FLAGS ?= -march=native
CXXFLAGS   := -std=c++20 -O3 $(ARCH_FLAGS) -fPIC -Wall -Wextra
TARGET     := src/libta_tsp_core.so
SRC        := src/ta_tsp_core.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -shared $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET)

