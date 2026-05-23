/**
 * SIMPLE BRAIN - Lightweight AI Engine
 * A math-only implementation of LSTM and Dense layers for egg prediction.
 * No external libraries required.
 */

interface Weights {
  weights: number[][][]; // Layer -> Matrix
}

export class SimpleBrain {
  private weights: any[];
  private scaler: any;

  constructor(weightsData: any, scalerData: any) {
    this.weights = weightsData.weights;
    this.scaler = scalerData;
  }

  private sigmoid(x: number): number {
    return 1 / (1 + Math.exp(-x));
  }

  private tanh(x: number): number {
    return Math.tanh(x);
  }

  private dot(a: number[], b: number[]): number {
    return a.reduce((sum, val, i) => sum + val * b[i], 0);
  }

  private matrix_dot_vector(W: number[][], x: number[]): number[] {
    return W.map(row => this.dot(row, x));
  }

  private vector_add(a: number[], b: number[]): number[] {
    return a.map((val, i) => val + b[i]);
  }

  /**
   * LSTM Forward Step
   * Standard Keras LSTM structure: [i, f, c, o]
   */
  private lstm_step(x: number[], h_prev: number[], c_prev: number[], W_x: number[][], W_h: number[][], b: number[]): [number[], number[]] {
    const units = h_prev.length;
    
    // Combine inputs and hidden states
    // In many implementations, W_x is (input_dim, 4*units) and W_h is (units, 4*units)
    // We compute gates = xW_x + h_prevW_h + b
    
    const gates: number[] = new Array(4 * units).fill(0);
    
    // x * W_x (Wait, usually weights are stored as [units*4, input_dim] in some frameworks, or [input_dim, units*4])
    // Let's assume Keras standard: [input_dim, units*4]
    for (let u = 0; u < 4 * units; u++) {
      let val = b[u];
      for (let i = 0; i < x.length; i++) {
        val += x[i] * W_x[i][u];
      }
      for (let h = 0; h < units; h++) {
        val += h_prev[h] * W_h[h][u];
      }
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

  public predict(sequence: number[][]): number {
    // 1. Scale Input
    const scaled_seq = sequence.map(row => 
      row.map((val, idx) => (val - this.scaler.x_min[idx]) / (this.scaler.x_max[idx] - this.scaler.x_min[idx]))
    );

    // 2. First LSTM Layer (128 units, return sequences)
    let h1_prev = new Array(128).fill(0);
    let c1_prev = new Array(128).fill(0);
    const layer1_out: number[][] = [];

    for (const x_t of scaled_seq) {
      const [h_next, c_next] = this.lstm_step(x_t, h1_prev, c1_prev, this.weights[0], this.weights[1], this.weights[2]);
      h1_prev = h_next;
      c1_prev = c_next;
      layer1_out.push([...h_next]);
    }

    // 3. Second LSTM Layer (64 units, no return sequences)
    let h2_prev = new Array(64).fill(0);
    let c2_prev = new Array(64).fill(0);
    let h2_final: number[] = [];

    for (const x_t of layer1_out) {
      const [h_next, c_next] = this.lstm_step(x_t, h2_prev, c2_prev, this.weights[3], this.weights[4], this.weights[5]);
      h2_prev = h_next;
      c2_prev = c_next;
      h2_final = h_next;
    }

    // 4. Dense Layer 1 (32 units)
    const dense1_out = this.vector_add(this.matrix_dot_vector(this.transpose(this.weights[6]), h2_final), this.weights[7]).map(v => this.tanh(v));

    // 5. Dense Layer 2 (1 unit)
    const final_val = this.dot(this.transpose(this.weights[8])[0], dense1_out) + this.weights[9][0];

    // 6. Inverse Scaling
    const eggs = final_val * (this.scaler.y_max[0] - this.scaler.y_min[0]) + this.scaler.y_min[0];
    
    return Math.max(0, Math.round(eggs));
  }

  private transpose(matrix: number[][]): number[][] {
    return matrix[0].map((_, colIndex) => matrix.map(row => row[colIndex]));
  }
}
