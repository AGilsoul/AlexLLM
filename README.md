# AlexLLM

To build C++:
- cmake -S . -B build
- cmake --build build --config Release

To run C++ tests:
- ctest --test-dir build -C Release --output-on-failure