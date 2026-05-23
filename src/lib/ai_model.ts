import { SimpleBrain } from './simple_brain';

let brain: SimpleBrain | null = null;
let modelLoading = false;

export async function initAI() {
  if (brain || modelLoading) return true;
  modelLoading = true;

  try {
    console.log('🧠 Initializing local AI engine...');
    
    // Load weights and scalers from local assets
    const [weightsRes, scalerRes] = await Promise.all([
      fetch('/model/weights.json'),
      fetch('/model/scaler.json')
    ]);

    if (!weightsRes.ok || !scalerRes.ok) {
      throw new Error('Could not find AI model files');
    }

    const weightsData = await weightsRes.json();
    const scalerData = await scalerRes.json();

    brain = new SimpleBrain(weightsData, scalerData);
    console.log('✅ Local AI Brain ready');
    return true;
  } catch (error) {
    console.error('❌ AI Initialization failed:', error);
    return false;
  } finally {
    modelLoading = false;
  }
}

export async function predictProduction(history7Days: any[]) {
  if (!brain) {
    await initAI();
    if (!brain) return null;
  }

  try {
    // 1. Prepare input data
    // Features: ['Temperature', 'Humidity', 'Ammonia']
    const inputMatrix = history7Days.map(d => [
      d.temperature,
      d.humidity,
      d.air_quality // Assuming air_quality maps to ammonia
    ]);

    // Ensure we have exactly 7 days
    if (inputMatrix.length < 7) {
        // Pad if necessary for the demo
        while(inputMatrix.length < 7) {
           inputMatrix.push([...inputMatrix[inputMatrix.length - 1]]);
        }
    }

    // Currently, our SimpleBrain predict takes the sequence. 
    // It assumes a 24-step sequence in my previous simple_brain logic, 
    // but the python exported logic says timesteps: 7, features: 3.
    // The sequence is 7 elements.
    const prediction = brain.predict(inputMatrix);
    
    return prediction;
  } catch (err) {
    console.error('Prediction error:', err);
    return null;
  }
}
