import fs from 'fs';

// 1. Math implementation of our LSTM (Simulating simple_brain.ts)
class SimpleBrain {
  constructor(weightsData, scalerData) {
    this.weights = weightsData.weights;
    this.scaler = scalerData;
  }
  sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
  tanh(x) { return Math.tanh(x); }
  dot(a, b) { return a.reduce((sum, val, i) => sum + val * b[i], 0); }
  matrix_dot_vector(W, x) { return W.map(row => this.dot(row, x)); }
  vector_add(a, b) { return a.map((val, i) => val + b[i]); }
  transpose(matrix) { return matrix[0].map((_, colIndex) => matrix.map(row => row[colIndex])); }

  lstm_step(x, h_prev, c_prev, W_x, W_h, b) {
    const units = h_prev.length;
    const gates = new Array(4 * units).fill(0);
    for (let u = 0; u < 4 * units; u++) {
      let val = b[u];
      for (let i = 0; i < x.length; i++) val += x[i] * W_x[i][u];
      for (let h = 0; h < units; h++) val += h_prev[h] * W_h[h][u];
      gates[u] = val;
    }
    const i_gate = gates.slice(0, units).map(v => this.sigmoid(v));
    const f_gate = gates.slice(units, 2 * units).map(v => this.sigmoid(v));
    const g_gate = gates.slice(2 * units, 3 * units).map(v => this.tanh(v));
    const o_gate = gates.slice(3 * units, 4 * units).map(v => this.sigmoid(v));

    const c_next = c_prev.map((c, idx) => f_gate[idx] * c + i_gate[idx] * g_gate[idx]);
    const h_next = c_next.map((c, idx) => o_gate[idx] * this.tanh(c));
    return [h_next, c_next];
  }

  predict(sequence) {
    const scaled_seq = sequence.map(row => 
      row.map((val, idx) => (val - this.scaler.x_min[idx]) / (this.scaler.x_max[idx] - this.scaler.x_min[idx]))
    );
    let h1_prev = new Array(128).fill(0), c1_prev = new Array(128).fill(0);
    const layer1_out = [];
    for (const x_t of scaled_seq) {
      const [h_next, c_next] = this.lstm_step(x_t, h1_prev, c1_prev, this.weights[0], this.weights[1], this.weights[2]);
      h1_prev = h_next; c1_prev = c_next; layer1_out.push(h_next);
    }
    let h2_prev = new Array(64).fill(0), c2_prev = new Array(64).fill(0), h2_final = [];
    for (const x_t of layer1_out) {
      const [h_next, c_next] = this.lstm_step(x_t, h2_prev, c2_prev, this.weights[3], this.weights[4], this.weights[5]);
      h2_prev = h_next; c2_prev = c_next; h2_final = h_next;
    }
    const dense1_out = this.vector_add(this.matrix_dot_vector(this.transpose(this.weights[6]), h2_final), this.weights[7]).map(v => this.tanh(v));
    const final_val = this.dot(this.transpose(this.weights[8])[0], dense1_out) + this.weights[9][0];
    return final_val * (this.scaler.y_max[0] - this.scaler.y_min[0]) + this.scaler.y_min[0];
  }
}

// 2. Load everything
const weights = JSON.parse(fs.readFileSync('./public/model/weights.json', 'utf8'));
const scaler = JSON.parse(fs.readFileSync('./public/model/scaler.json', 'utf8'));
const brain = new SimpleBrain(weights, scaler);

const csvRows = fs.readFileSync('data.csv', 'utf8').trim().split('\n');
const headers = csvRows[0].split(',');
const tempIdx = headers.indexOf('Temperature');
const humIdx = headers.indexOf('Humidity');
const ammoIdx = headers.indexOf('Ammonia'); // Mapping air_quality
const targetIdx = headers.indexOf('Total_egg_production');

// Parse data
const data_x = [];
const data_y = [];
for (let i = 1; i < csvRows.length; i++) {
  const cols = csvRows[i].split(',');
  if (cols.length < targetIdx) continue;
  data_x.push([parseFloat(cols[tempIdx]), parseFloat(cols[humIdx]), parseFloat(cols[ammoIdx])]);
  data_y.push(parseFloat(cols[targetIdx]));
}

// Recreate exactly how `train_model.py` structured it (30 day sequences)
const X = [];
const y = [];
const TIME_STEPS = 30;
for (let i = 0; i < data_x.length - TIME_STEPS; i++) {
  X.push(data_x.slice(i, i + TIME_STEPS));
  y.push(data_y[i + TIME_STEPS]);
}

// Perform identical 80/20 Test Split as Original Model
const split = Math.floor(0.8 * X.length);
const X_test = X.slice(split);
const y_test = y.slice(split);

// 3. Evaluate using Math
console.log("Evaluating Test Data on the Local Neural Engine... Please wait.");
let abs_error_sum = 0;
let sq_error_sum = 0;

let sum_y = 0;
for(let val of y_test) sum_y += val;
const mean_y = sum_y / y_test.length;

let ss_tot = 0;

for (let i = 0; i < X_test.length; i++) {
  const actual = y_test[i];
  const predicted = brain.predict(X_test[i]);
  
  const err = Math.abs(actual - predicted);
  abs_error_sum += err;
  sq_error_sum += (err * err);
  
  ss_tot += Math.pow(actual - mean_y, 2);
}

const MAE = abs_error_sum / X_test.length;
const MSE = sq_error_sum / X_test.length;
const RMSE = Math.sqrt(MSE);
const R2 = 1 - (sq_error_sum / ss_tot);

console.log("\n----- MODEL ACCURACY REPORT -----");
console.log(`MAE (Mean Absolute Error): ${MAE.toFixed(4)} eggs`);
console.log(`RMSE (Root Mean Squared Error): ${RMSE.toFixed(4)} eggs`);
console.log(`R² Score (Accuracy Context): ${(R2 * 100).toFixed(2)}%`);
console.log("---------------------------------");
