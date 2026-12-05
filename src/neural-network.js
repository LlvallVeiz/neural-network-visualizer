/**
 * Small multilayer perceptron implemented from scratch.
 *
 * The module is intentionally dependency-free so the same code can run in the
 * browser visualizer, in Node examples, and in tests.
 */

export function mulberry32(seed = 1) {
  let state = seed >>> 0;
  return function next() {
    state += 0x6d2b79f5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const ACTIVATIONS = {
  sigmoid: {
    apply: (z) => 1 / (1 + Math.exp(-z)),
    derivativeFromZ: (z) => {
      const s = 1 / (1 + Math.exp(-z));
      return s * (1 - s);
    },
  },
  tanh: {
    apply: (z) => Math.tanh(z),
    derivativeFromZ: (z) => 1 - Math.tanh(z) ** 2,
  },
  relu: {
    apply: (z) => Math.max(0, z),
    derivativeFromZ: (z) => (z > 0 ? 1 : 0),
  },
};

function assertPositiveInteger(value, name) {
  if (!Number.isInteger(value) || value <= 0) {
    throw new TypeError(`${name} must be a positive integer`);
  }
}

export class NeuralNetwork {
  constructor(layerSizes, options = {}) {
    if (!Array.isArray(layerSizes) || layerSizes.length < 2) {
      throw new TypeError('layerSizes must contain at least input and output sizes');
    }
    layerSizes.forEach((size, index) => assertPositiveInteger(size, `layerSizes[${index}]`));

    this.layerSizes = [...layerSizes];
    this.activationName = options.activation ?? 'tanh';
    if (!ACTIVATIONS[this.activationName]) {
      throw new TypeError(`Unknown activation: ${this.activationName}`);
    }
    this.activation = ACTIVATIONS[this.activationName];
    this.outputActivation = ACTIVATIONS.sigmoid;
    this.rng = mulberry32(options.seed ?? 42);

    this.weights = [];
    this.biases = [];
    for (let layer = 0; layer < layerSizes.length - 1; layer += 1) {
      const from = layerSizes[layer];
      const to = layerSizes[layer + 1];
      const scale = Math.sqrt(2 / Math.max(1, from + to));
      const matrix = [];
      for (let i = 0; i < from; i += 1) {
        const row = [];
        for (let j = 0; j < to; j += 1) row.push((this.rng() * 2 - 1) * scale * 2);
        matrix.push(row);
      }
      this.weights.push(matrix);
      this.biases.push(Array.from({ length: to }, () => (this.rng() * 2 - 1) * 0.1));
    }
  }

  forward(input) {
    if (!Array.isArray(input) || input.length !== this.layerSizes[0]) {
      throw new TypeError(`input must have length ${this.layerSizes[0]}`);
    }
    const activations = [ [...input] ];
    const zs = [];
    let current = input;
    for (let layer = 0; layer < this.weights.length; layer += 1) {
      const isOutput = layer === this.weights.length - 1;
      const z = [];
      const next = [];
      for (let j = 0; j < this.layerSizes[layer + 1]; j += 1) {
        let sum = this.biases[layer][j];
        for (let i = 0; i < current.length; i += 1) sum += current[i] * this.weights[layer][i][j];
        z.push(sum);
        next.push((isOutput ? this.outputActivation : this.activation).apply(sum));
      }
      zs.push(z);
      activations.push(next);
      current = next;
    }
    return { activations, zs, output: current };
  }

  predict(input) {
    return this.forward(input).output;
  }

  lossForSample(input, target) {
    const output = this.predict(input);
    if (!Array.isArray(target) || target.length !== output.length) {
      throw new TypeError(`target must have length ${output.length}`);
    }
    return output.reduce((sum, value, index) => sum + 0.5 * (value - target[index]) ** 2, 0);
  }

  gradients(input, target) {
    const { activations, zs, output } = this.forward(input);
    if (!Array.isArray(target) || target.length !== output.length) {
      throw new TypeError(`target must have length ${output.length}`);
    }

    const gradWeights = this.weights.map((matrix) => matrix.map((row) => row.map(() => 0)));
    const gradBiases = this.biases.map((bias) => bias.map(() => 0));
    let delta = output.map((value, index) => (value - target[index]) * this.outputActivation.derivativeFromZ(zs.at(-1)[index]));

    for (let layer = this.weights.length - 1; layer >= 0; layer -= 1) {
      for (let j = 0; j < delta.length; j += 1) {
        gradBiases[layer][j] = delta[j];
        for (let i = 0; i < activations[layer].length; i += 1) {
          gradWeights[layer][i][j] = activations[layer][i] * delta[j];
        }
      }
      if (layer > 0) {
        const previousDelta = [];
        for (let i = 0; i < this.layerSizes[layer]; i += 1) {
          let sum = 0;
          for (let j = 0; j < delta.length; j += 1) sum += this.weights[layer][i][j] * delta[j];
          previousDelta.push(sum * this.activation.derivativeFromZ(zs[layer - 1][i]));
        }
        delta = previousDelta;
      }
    }
    return { gradWeights, gradBiases };
  }

  trainSample(input, target, learningRate = 0.1) {
    const lossBefore = this.lossForSample(input, target);
    const { gradWeights, gradBiases } = this.gradients(input, target);
    for (let layer = 0; layer < this.weights.length; layer += 1) {
      for (let i = 0; i < this.weights[layer].length; i += 1) {
        for (let j = 0; j < this.weights[layer][i].length; j += 1) {
          this.weights[layer][i][j] -= learningRate * gradWeights[layer][i][j];
        }
      }
      for (let j = 0; j < this.biases[layer].length; j += 1) {
        this.biases[layer][j] -= learningRate * gradBiases[layer][j];
      }
    }
    return lossBefore;
  }

  evaluate(dataset) {
    if (!Array.isArray(dataset) || dataset.length === 0) throw new TypeError('dataset must be a non-empty array');
    let totalLoss = 0;
    let correct = 0;
    for (const sample of dataset) {
      totalLoss += this.lossForSample(sample.input, sample.target);
      const predicted = this.predict(sample.input)[0] >= 0.5 ? 1 : 0;
      if (predicted === sample.label) correct += 1;
    }
    return { loss: totalLoss / dataset.length, accuracy: correct / dataset.length };
  }

  trainEpoch(dataset, learningRate = 0.1) {
    if (!Array.isArray(dataset) || dataset.length === 0) throw new TypeError('dataset must be a non-empty array');
    const order = dataset.map((_, index) => index);
    for (let i = order.length - 1; i > 0; i -= 1) {
      const j = Math.floor(this.rng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    for (const index of order) this.trainSample(dataset[index].input, dataset[index].target, learningRate);
    return this.evaluate(dataset);
  }
}

function sample(x, y, label) {
  return { input: [x, y], target: [label], label };
}

export function makeXorDataset(pointsPerCorner = 12, seed = 7) {
  const rng = mulberry32(seed);
  const corners = [
    { x: -0.75, y: -0.75, label: 0 },
    { x: -0.75, y: 0.75, label: 1 },
    { x: 0.75, y: -0.75, label: 1 },
    { x: 0.75, y: 0.75, label: 0 },
  ];
  const data = [];
  for (const corner of corners) {
    for (let i = 0; i < pointsPerCorner; i += 1) {
      data.push(sample(corner.x + (rng() - 0.5) * 0.28, corner.y + (rng() - 0.5) * 0.28, corner.label));
    }
  }
  return data;
}

export function makeCircleDataset(count = 160, seed = 11) {
  const rng = mulberry32(seed);
  const data = [];
  for (let i = 0; i < count; i += 1) {
    const x = rng() * 2 - 1;
    const y = rng() * 2 - 1;
    data.push(sample(x, y, x * x + y * y < 0.32 ? 1 : 0));
  }
  return data;
}

export function makeSpiralDataset(count = 180, seed = 13) {
  const rng = mulberry32(seed);
  const data = [];
  for (let i = 0; i < count; i += 1) {
    const label = i % 2;
    const t = (i / count) * Math.PI * 3.2 + label * Math.PI;
    const radius = 0.12 + (i / count) * 0.78;
    data.push(sample(Math.cos(t) * radius + (rng() - 0.5) * 0.05, Math.sin(t) * radius + (rng() - 0.5) * 0.05, label));
  }
  return data;
}

export const DATASETS = {
  xor: makeXorDataset,
  circle: makeCircleDataset,
  spiral: makeSpiralDataset,
};
