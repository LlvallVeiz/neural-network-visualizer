import { NeuralNetwork, makeXorDataset } from '../src/neural-network.js';

const dataset = makeXorDataset(12, 7);
const network = new NeuralNetwork([2, 8, 1], { seed: 42, activation: 'tanh' });

for (let epoch = 1; epoch <= 900; epoch += 1) {
  const metrics = network.trainEpoch(dataset, 0.35);
  if (epoch === 1 || epoch % 150 === 0) {
    console.log(`epoch=${epoch} loss=${metrics.loss.toFixed(5)} accuracy=${(metrics.accuracy * 100).toFixed(1)}%`);
  }
}

console.log('predictions:');
for (const point of [[-0.75, -0.75], [-0.75, 0.75], [0.75, -0.75], [0.75, 0.75]]) {
  console.log(`${point.join(', ')} -> ${network.predict(point)[0].toFixed(3)}`);
}
