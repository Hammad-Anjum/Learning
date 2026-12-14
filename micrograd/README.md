# Autograd from scratch (micrograd)

A scalar automatic-differentiation engine and a tiny neural network built on top of it, written while working through Andrej Karpathy's *"The spelled-out intro to neural networks and backpropagation: building micrograd"* lecture.

Notebook: `Autograd_from_scratch.ipynb`

The core idea: every number is a `Value` that remembers **which values produced it and how**. Calling `.backward()` walks that graph in reverse and applies the chain rule at every node, which is exactly what PyTorch's `loss.backward()` does, on scalars instead of tensors.

## Run it

Requirements: `numpy`, `matplotlib`, `graphviz` (the Python package **and** the Graphviz `dot` program, e.g. `brew install graphviz`, to draw the graphs), and `torch` for the PyTorch comparison cell.

Run the cells top to bottom. Several `Value` classes are defined along the way, each extending the last, and every cell uses whichever was defined most recently.

## What the notebook builds, in order

| Cells | Step | Key idea |
|---|---|---|
| 1–8 | **Derivatives by nudging** | slope ≈ (f(x+h) − f(x)) / h. For d = a·b + c, ∂d/∂a = b = −3 |
| 9–11 | **`Value` with a graph** | Each result stores its children (`_prev`) and the operation that made it (`_op`) |
| 12–13 | **Graph drawing** | `trace` + `graph` render the expression with Graphviz, showing data and gradient at each node |
| 14–19 | **Backprop by hand** | The chain rule worked out layer by layer for `d = (a·b + c)·e`, each gradient checked by nudging. One step of gradient ascent on `d` |
| 20–22 | **A neuron** | `o = tanh(x1·w1 + x2·w2 + b)`, with gradients by hand: ∂o/∂n = 1 − o² |
| 23–25 | **Automatic backward** | Each operation stores a `_backward` closure. A topological sort orders the nodes so each one's gradient is complete before it's passed further back |
| 26 | **Full `Value` class (own version)** | `+ * ** / exp tanh -`, the `backward()` method, `+=` accumulation |
| 27 | Karpathy's reference `Value` class, for comparison | Adds `__radd__`, `__rsub__`, `__neg__` and support for plain numbers on either side |
| 29 | **PyTorch check** | The same neuron in `torch` (float64) gives the same gradients |
| 30–31 | **`Neuron`, `Layer`, `MLP`** | Lists of `Value` weights with a `parameters()` method |
| 32–39 | **Training loop** | Forward → MSE loss → zero grads → backward → `p.data -= lr · p.grad` |

### Supported operations (own class, cell 26)

| Op | Forward | Local gradient used in `_backward` |
|---|---|---|
| `a + b` | a + b | 1 to each input |
| `a * b` | a · b | b to `a`, a to `b` |
| `a ** k` (k a number) | aᵏ | k · aᵏ⁻¹ |
| `a / b` | a · b⁻¹ | via `*` and `**` |
| `a - b` | a − b | +1 to `a`, −1 to `b` |
| `a.exp()` | eᵃ | eᵃ (the output itself) |
| `a.tanh()` | tanh(a) | 1 − tanh²(a) |

Every `_backward` uses `+=`, never `=`, so a value used in more than one place collects gradient from every path. For example, in `a·a + a` with a = 3, the gradient is 2a + 1 = **7**.

## Results

**Gradient check (own class, cell 26), measured 2026-11-25:**
`d = tanh(a·b + c)·a + b²/c + e^(a·c) − b` at a = 1.5, b = −2.0, c = 0.7:

| | ∂d/∂a | ∂d/∂b | ∂d/∂c |
|---|---|---|---|
| `backward()` | 0.902026 | −6.625611 | −3.817672 |
| Finite difference (h = 1e-6) | 0.902026 | −6.625611 | −3.817672 |

They match to 6 decimal places.

**PyTorch check (cell 29):** the neuron with x1 = 2, x2 = 0, w1 = −3, w2 = 1, b = 6.8814 gives o = 0.7071, with gradients x1 = −1.5, w1 = 1.0, x2 = 0.5 and w2 = 0.0, the same as micrograd's.

**Training (cells 31–39):** an MLP 3 → 4 → 4 → 1 (tanh), with **41 parameters** (3·4+4, 4·4+4 and 4·1+1), on 4 examples with targets ±1, MSE loss, lr 0.01, for 20 steps:

| Step | Loss |
|---|---|
| 0 | 4.85 |
| 10 | 0.83 |
| 19 | **0.26** |
