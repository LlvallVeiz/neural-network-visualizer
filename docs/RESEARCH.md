# Research notes

## Background

A multilayer perceptron is a feed-forward neural network made from layers of units. Each unit computes a weighted sum of the previous layer's activations, adds a bias, and applies a nonlinear activation function. Training adjusts weights and biases so the network output moves closer to the target for each training example.

Backpropagation is the standard method for computing how each weight contributes to the final error. It applies the chain rule from calculus layer by layer, starting at the output and moving backward through the network. Gradient descent then updates parameters opposite the gradient of the loss.

This project visualizes three linked views of the same process:

1. The network graph shows parameters and activations.
2. The decision boundary shows the function currently represented by those parameters.
3. The loss curve shows whether optimization is reducing error over time.

## Why XOR, circle, and spiral datasets?

These datasets are small but instructive. XOR cannot be separated by one straight line, so it demonstrates why hidden units and nonlinear activations matter. The circle dataset requires a curved boundary. The spiral dataset is harder because the classes interleave, which makes optimization and capacity limits easier to see.

## Implementation notes

- The output layer uses a sigmoid activation for binary classification.
- The hidden layer can use sigmoid, tanh, or ReLU.
- The loss is one half of squared error for each sample.
- Analytic gradients are tested against finite-difference gradients.
- Dataset generation and weight initialization use deterministic seeds.

## References

- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536. https://www.nature.com/articles/323533a0
- Nielsen, M. A. (2015). *Neural Networks and Deep Learning*. Determination Press. http://neuralnetworksanddeeplearning.com/
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org/
- TensorFlow Playground. Interactive visualization of neural networks. https://playground.tensorflow.org/
