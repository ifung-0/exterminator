CXX := g++
CXXFLAGS := -O3 -march=native -flto -pthread -std=c++20

all: exterminator

exterminator: src/exterminator_v1.1.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

exterminator_v1.0: src/exterminator_v1.0.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

trainer: training/train_nnue_v11.cpp
	$(CXX) -O3 -march=native -std=c++20 $< -o train_nnue_v11

test: exterminator
	./exterminator perft_test

clean:
	rm -f exterminator exterminator_v1.0 train_nnue_v11
