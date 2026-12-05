import { DATASETS, NeuralNetwork } from './neural-network.js';

const elements = {
  dataset: document.querySelector('#dataset'),
  architecture: document.querySelector('#architecture'),
  hiddenUnits: document.querySelector('#hiddenUnits'),
  activation: document.querySelector('#activation'),
  learningRate: document.querySelector('#learningRate'),
  trainButton: document.querySelector('#trainButton'),
  stepButton: document.querySelector('#stepButton'),
  resetButton: document.querySelector('#resetButton'),
  epoch: document.querySelector('#epoch'),
  loss: document.querySelector('#loss'),
  accuracy: document.querySelector('#accuracy'),
  networkCanvas: document.querySelector('#networkCanvas'),
  boundaryCanvas: document.querySelector('#boundaryCanvas'),
  lossCanvas: document.querySelector('#lossCanvas'),
};

let network;
let dataset;
let epoch = 0;
let running = false;
let losses = [];
let animationFrame;

function layerSizesForArchitecture() {
  const hidden = Math.max(2, Math.min(24, Number(elements.hiddenUnits.value) || 8));
  if (elements.architecture.value === 'deep') return [2, 16, 16, 16, 16, 1];
  if (elements.architecture.value === 'wide') return [2, 24, 24, 1];
  return [2, hidden, 1];
}

function reset() {
  const params = new URLSearchParams(window.location.search);
  if (params.has('arch')) elements.architecture.value = params.get('arch');
  if (params.has('dataset')) elements.dataset.value = params.get('dataset');
  network = new NeuralNetwork(layerSizesForArchitecture(), { seed: 42, activation: elements.activation.value });
  dataset = DATASETS[elements.dataset.value]();
  epoch = 0;
  losses = [];
  running = false;
  elements.trainButton.textContent = 'Train';
  const initialEpochs = Math.max(0, Math.min(600, Number(params.get('epochs')) || 0));
  for (let i = 0; i < initialEpochs; i += 1) {
    const metrics = network.trainEpoch(dataset, Number(elements.learningRate.value) || 0.35);
    epoch += 1;
    losses.push(metrics.loss);
  }
  update();
}

function trainStep() {
  const metrics = network.trainEpoch(dataset, Number(elements.learningRate.value) || 0.35);
  epoch += 1;
  losses.push(metrics.loss);
  if (losses.length > 240) losses.shift();
  update(metrics);
}

function loop() {
  if (!running) return;
  for (let i = 0; i < 4; i += 1) trainStep();
  animationFrame = requestAnimationFrame(loop);
}

function update(metrics = network.evaluate(dataset)) {
  elements.epoch.textContent = String(epoch);
  elements.loss.textContent = metrics.loss.toFixed(4);
  elements.accuracy.textContent = `${(metrics.accuracy * 100).toFixed(1)}%`;
  drawNetwork();
  drawBoundary();
  drawLoss();
}

function nodePositions(canvas) {
  const paddingX = 90;
  const paddingY = 54;
  return network.layerSizes.map((size, layer) => {
    const x = paddingX + (layer * (canvas.width - paddingX * 2)) / (network.layerSizes.length - 1);
    return Array.from({ length: size }, (_, index) => ({
      x,
      y: size === 1 ? canvas.height / 2 : paddingY + (index * (canvas.height - paddingY * 2)) / (size - 1),
    }));
  });
}

function drawNetwork() {
  const canvas = elements.networkCanvas;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const positions = nodePositions(canvas);
  const probe = network.forward([0.35, -0.2]);

  for (let layer = 0; layer < network.weights.length; layer += 1) {
    for (let i = 0; i < network.weights[layer].length; i += 1) {
      for (let j = 0; j < network.weights[layer][i].length; j += 1) {
        const weight = network.weights[layer][i][j];
        const strength = Math.min(1, Math.abs(weight) / 2.4);
        const from = positions[layer][i];
        const to = positions[layer + 1][j];
        const midX = (from.x + to.x) / 2;
        const bend = (to.y - from.y) * 0.18;
        ctx.beginPath();
        ctx.moveTo(from.x, from.y);
        ctx.quadraticCurveTo(midX, (from.y + to.y) / 2 + bend, to.x, to.y);
        ctx.strokeStyle = weight >= 0 ? `rgba(255,79,163,${0.05 + strength * 0.5})` : `rgba(57,213,232,${0.05 + strength * 0.5})`;
        ctx.lineWidth = 0.45 + strength * 2.2;
        ctx.stroke();
      }
    }
  }

  positions.forEach((layerPositions, layer) => {
    layerPositions.forEach((position, index) => {
      const activation = probe.activations[layer][index];
      const normalized = layer === 0 ? (activation + 1) / 2 : Math.max(0, Math.min(1, activation));
      ctx.beginPath();
      ctx.arc(position.x, position.y, Math.max(...network.layerSizes) > 12 ? 6 : 11, 0, Math.PI * 2);
      ctx.fillStyle = normalized > 0.55 ? '#ff4fa3' : '#39d5e8';
      ctx.globalAlpha = 0.35 + normalized * 0.65;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.strokeStyle = '#dbeafe';
      ctx.lineWidth = 1.4;
      ctx.stroke();
    });
  });
}

function drawBoundary() {
  const canvas = elements.boundaryCanvas;
  const ctx = canvas.getContext('2d');
  const cells = 52;
  const cell = canvas.width / cells;
  for (let row = 0; row < cells; row += 1) {
    for (let col = 0; col < cells; col += 1) {
      const x = (col / (cells - 1)) * 2 - 1;
      const y = 1 - (row / (cells - 1)) * 2;
      const probability = network.predict([x, y])[0];
      ctx.fillStyle = probability >= 0.5 ? `rgba(255,79,163,${0.16 + probability * 0.5})` : `rgba(57,213,232,${0.16 + (1 - probability) * 0.5})`;
      ctx.fillRect(col * cell, row * cell, cell + 1, cell + 1);
    }
  }
  for (const point of dataset) {
    const x = ((point.input[0] + 1) / 2) * canvas.width;
    const y = ((1 - point.input[1]) / 2) * canvas.height;
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fillStyle = point.label ? '#ff4fa3' : '#39d5e8';
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  }
}

function drawLoss() {
  const canvas = elements.lossCanvas;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (losses.length < 2) return;
  const max = Math.max(...losses, 0.01);
  ctx.beginPath();
  losses.forEach((loss, index) => {
    const x = (index / (losses.length - 1)) * (canvas.width - 24) + 12;
    const y = canvas.height - 16 - (loss / max) * (canvas.height - 32);
    if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = '#39d5e8';
  ctx.lineWidth = 2.4;
  ctx.stroke();
}

elements.trainButton.addEventListener('click', () => {
  running = !running;
  elements.trainButton.textContent = running ? 'Pause' : 'Train';
  if (running) loop(); else cancelAnimationFrame(animationFrame);
});
elements.stepButton.addEventListener('click', trainStep);
elements.resetButton.addEventListener('click', reset);
for (const element of [elements.dataset, elements.architecture, elements.hiddenUnits, elements.activation]) element.addEventListener('change', reset);

reset();
