# Transformer From Scratch (LibTorch C++)

A minimal implementation of a **Transformer block built from scratch using LibTorch (PyTorch C++ API)**.

This project implements core Transformer components manually instead of relying on high-level PyTorch modules, helping understand how modern LLM architectures work internally.

---

## Features

* Multi-Head Self Attention
* Feed Forward Network (FFN)
* Residual Connections
* Layer Normalization
* Transformer Encoder Block
* Implemented fully in **C++ using LibTorch**

---

## Architecture

The Transformer block includes:

```
Input
  ↓
Multi-Head Attention
  ↓
Add & LayerNorm
  ↓
Feed Forward Network
  ↓
Add & LayerNorm
  ↓
Output
```

Tensor shape convention used:

```
[batch, seq_len, embed_dim]
```

---

## Requirements

* C++17 compatible compiler
* CMake ≥ 3.18
* LibTorch (PyTorch C++ distribution)

Tested with:

* GCC / Clang
* LibTorch CPU version

---

## Setup LibTorch

1. Download LibTorch from the official PyTorch website:

[https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

Choose:

* **LibTorch**
* C++
* CPU (or CUDA if GPU required)

---

## Project Structure

```
project-root/
│
├── src/
│   └── main.cpp
│
├── lib/
│   └── libtorch/        <-- place extracted LibTorch here
│
├── CMakeLists.txt
└── README.md
```

After downloading, extract LibTorch and place it inside:

```
lib/libtorch
```

---

## Build Instructions

### Create build directory

```bash
mkdir build
cd build
```

---

### Run CMake

```bash
cmake -DCMAKE_PREFIX_PATH=../lib/libtorch ..
```

This tells CMake where LibTorch is located.

---

### Compile

```bash
cmake --build . --config Release
```

or

```bash
make
```

(depending on your system)

---

## Run

After successful build:

```bash
./transformer
```

Expected output:

```
[batch, seq_len, embed_dim]
```

Example:

```
[2, 10, 64]
```

---

## Key Components Implemented

### MultiHeadAttention

* Q, K, V projections
* Head splitting
* Scaled dot-product attention
* Output projection

### FeedForward Network

* Linear → GELU → Linear

### Transformer Block

* Residual connections
* Layer normalization
* Attention + FFN stacking

---

## Learning Goals

This project demonstrates:

* How attention works internally
* Tensor reshaping for multi-head attention
* LibTorch module system (`Impl` + `TORCH_MODULE`)
* Building neural networks in pure C++

---

## Future Improvements

* Causal masking (GPT-style decoding)
* Positional embeddings / RoPE
* KV Cache for fast inference
* Full Transformer stack
* Training loop support

---

## References

* *Attention Is All You Need* (Vaswani et al.)
* PyTorch C++ API Documentation
* Transformer architecture research papers