import assert from 'node:assert/strict';
import test from 'node:test';
import { DATASETS, NeuralNetwork, makeXorDataset } from '../src/neural-network.js';

test('forward pass returns one activation vector per layer', () => {
  const network = new NeuralNetwork([2, 5, 1], { seed: 3 });
  const result = network.forward([0.25, -0.5]);
  assert.deepEqual(result.activations.map((layer) => layer.length), [2, 5, 1]);
  assert.equal(result.output.length, 1);
  assert.ok(result.output[0] > 0 && result.output[0] < 1);
});

test('analytic gradient matches finite-difference gradient', () => {
  const network = new NeuralNetwork([2, 3, 1], { seed: 5, activation: 'tanh' });
  const input = [0.4, -0.2];
  const target = [1];
  const analytic = network.gradients(input, target).gradWeights[0][1][2];
  const epsilon = 1e-5;
  const original = network.weights[0][1][2];
  network.weights[0][1][2] = original + epsilon;
  const plus = network.lossForSample(input, target);
  network.weights[0][1][2] = original - epsilon;
  const minus = network.lossForSample(input, target);
  network.weights[0][1][2] = original;
  const numeric = (plus - minus) / (2 * epsilon);
  assert.ok(Math.abs(analytic - numeric) < 1e-4, `analytic=${analytic}, numeric=${numeric}`);
});

test('network learns XOR clusters', () => {
  const dataset = makeXorDataset(10, 7);
  const network = new NeuralNetwork([2, 8, 1], { seed: 42, activation: 'tanh' });
  let metrics;
  for (let epoch = 0; epoch < 900; epoch += 1) metrics = network.trainEpoch(dataset, 0.35);
  assert.ok(metrics.accuracy >= 0.95, `accuracy=${metrics.accuracy}`);
  assert.ok(metrics.loss < 0.08, `loss=${metrics.loss}`);
});

test('all bundled datasets are deterministic and binary-labelled', () => {
  for (const makeDataset of Object.values(DATASETS)) {
    const first = makeDataset();
    const second = makeDataset();
    assert.deepEqual(first, second);
    assert.ok(first.length > 20);
    assert.ok(first.every((point) => point.input.length === 2 && [0, 1].includes(point.label)));
  }
});

test('invalid layer sizes are rejected', () => {
  assert.throws(() => new NeuralNetwork([2, 0, 1]), /positive integer/);
});
