# Neural Network Visualizer

An interactive, dependency-free visualization of a multilayer perceptron learning from scratch. The project trains a small neural network in the browser and shows the network graph, decision boundary, loss curve, epoch, loss, and accuracy while training runs.

The idea is simple: a neural network is not magic. It is matrices, nonlinear functions, gradients, and repeated small corrections. This project makes those corrections visible.

## Features

- Multilayer perceptron implemented from scratch in JavaScript.
- Backpropagation with analytic gradients verified against finite differences in tests.
- Three two-dimensional datasets: XOR clusters, circle, and spiral.
- Adjustable architecture presets, hidden-unit count, activation function, and learning rate.
- Live network graph with pink positive weights and cyan negative weights.
- Live decision-boundary heatmap and training-point overlay.
- Loss curve, epoch counter, loss value, and accuracy readout.
- Node example that trains the same network code outside the browser.

## Project structure

```text
.
├── index.html
├── src/
│   ├── neural-network.js
│   ├── visualizer.js
│   └── styles.css
├── examples/
│   └── train-xor.mjs
├── tests/
│   └── neural-network.test.mjs
└── docs/
    └── RESEARCH.md
```

## Run the visualizer

Open `index.html` in a browser, or serve the folder with any static file server:

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000`.

## Run tests

```bash
node --test
```

## Run the XOR example

```bash
node examples/train-xor.mjs
```

Example output:

```text
epoch=1 loss=0.12233 accuracy=50.0%
epoch=150 loss=0.00012 accuracy=100.0%
epoch=300 loss=0.00006 accuracy=100.0%
epoch=450 loss=0.00004 accuracy=100.0%
epoch=600 loss=0.00003 accuracy=100.0%
epoch=750 loss=0.00002 accuracy=100.0%
epoch=900 loss=0.00002 accuracy=100.0%
predictions:
-0.75, -0.75 -> 0.005
-0.75, 0.75 -> 0.994
0.75, -0.75 -> 0.995
0.75, 0.75 -> 0.006
```

## How it works

The network receives two inputs, `x` and `y`. Each hidden unit computes a weighted sum, adds a bias, and applies a nonlinear activation. The output unit applies a sigmoid so the result can be read as a class probability.

During training, the code compares the output with the target label, computes gradients by backpropagation, and updates every weight and bias in the direction that reduces mean squared error. The visualizer redraws the graph after training steps so the changing weights and decision boundary can be inspected directly.

## Design decisions

- No runtime dependencies: the learning code stays readable and portable.
- Deterministic seeds: datasets and initial weights are reproducible in tests and examples.
- Shared core module: browser UI, Node example, and tests all import `src/neural-network.js`.
- Small scope: the project focuses on one-hidden-layer MLPs and two-dimensional classification so the mathematics remains visible.

## Limitations

- This is an educational visualizer, not a production machine-learning framework.
- Training uses full-batch evaluation after shuffled stochastic updates; it does not implement minibatch scheduling, momentum, Adam, regularization, or GPU acceleration.
- The decision-boundary view is limited to two input dimensions.

## References

See [`docs/RESEARCH.md`](docs/RESEARCH.md) for background and sources.
