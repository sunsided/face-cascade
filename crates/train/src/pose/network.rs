//! A small multilayer perceptron with Adam, just enough to fit the pose estimator.

use facecascade::pose::{FEATURES, Layer, OUTPUTS, PoseEstimator};
use rayon::prelude::*;

/// Widths of the two hidden layers.
const HIDDEN: [usize; 2] = [80, 48];

/// Examples per update.
const BATCH: usize = 256;

/// Examples per parallel work item.
const CHUNK: usize = 32;

/// Learning rate at the start; it falls to zero along a cosine.
const LEARNING_RATE: f32 = 2e-3;

/// Weight decay per unit of learning rate.
const DECAY: f32 = 0.01;

/// Typical spread of every output; errors are measured in these units.
///
/// Angles are in degrees, the box correction and the landmarks in box sides.
const SPREAD: [f32; OUTPUTS] = [
    30.0, 14.0, 12.0, 0.05, 0.05, 0.08, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1,
];

/// Errors beyond this many [`SPREAD`] units count linearly, which tames wrong labels.
const ROBUST_LIMIT: f32 = 1.5;

/// One training example.
#[derive(Debug, Clone)]
pub struct Example {
    /// The patch's [`facecascade::pose::features`].
    pub input: Vec<f32>,
    /// Wanted outputs, ordered as described at [`OUTPUTS`].
    pub target: [f32; OUTPUTS],
}

/// Gradient, or a moment of it, for every layer; shaped like the layers themselves.
type Gradient = Vec<Layer>;

/// Training state of the network.
pub struct Trainer {
    /// The network on normalized inputs and outputs.
    layers: Vec<Layer>,
    /// Running mean of the gradient.
    first: Gradient,
    /// Running mean of the squared gradient.
    second: Gradient,
    /// Number of updates so far.
    updates: i32,
    /// Mean of every input over the training data.
    mean: Vec<f32>,
    /// Reciprocal standard deviation of every input over the training data.
    scale: Vec<f32>,
    /// Source of initial weights and shuffles.
    rng: fastrand::Rng,
}

impl Trainer {
    /// Starts from small random weights, with input normalization measured on `examples`.
    pub fn new(examples: &[Example]) -> Self {
        let mut rng = fastrand::Rng::with_seed(1);
        let widths = [FEATURES, HIDDEN[0], HIDDEN[1], OUTPUTS];
        let layers: Vec<Layer> = widths
            .windows(2)
            .map(|pair| random_layer(pair[0], pair[1], &mut rng))
            .collect();
        let (mean, scale) = input_statistics(examples);

        Self {
            first: zeros_like(&layers),
            second: zeros_like(&layers),
            layers,
            updates: 0,
            mean,
            scale,
            rng,
        }
    }

    /// Runs one pass over `examples`; `progress` in `0..1` sets the learning rate.
    pub fn epoch(&mut self, examples: &[Example], progress: f32) {
        let rate = LEARNING_RATE * 0.5 * (1.0 + (core::f32::consts::PI * progress).cos());
        let mut order: Vec<usize> = (0..examples.len()).collect();
        self.rng.shuffle(&mut order);

        for batch in order.chunks(BATCH) {
            let gradient = self.batch_gradient(examples, batch);
            self.update(&gradient, rate);
        }
    }

    /// The trained estimator, with the normalization folded into the first and last layer.
    pub fn finish(mut self) -> PoseEstimator {
        let first = &mut self.layers[0];

        for (row, bias) in first
            .weights
            .as_chunks_mut::<FEATURES>()
            .0
            .iter_mut()
            .zip(&mut first.bias)
        {
            for ((weight, mean), scale) in row.iter_mut().zip(&self.mean).zip(&self.scale) {
                *weight *= scale;
                *bias -= *weight * mean;
            }
        }

        let last = self.layers.last_mut().expect("the network has layers");
        let inputs = last.weights.len() / OUTPUTS;

        for (output, spread) in SPREAD.iter().enumerate() {
            last.bias[output] *= spread;

            for weight in &mut last.weights[output * inputs..(output + 1) * inputs] {
                *weight *= spread;
            }
        }

        PoseEstimator::new(self.layers).expect("layer sizes chain by construction")
    }

    /// Mean gradient of the loss over the examples picked by `batch`.
    fn batch_gradient(&self, examples: &[Example], batch: &[usize]) -> Gradient {
        let partial: Vec<Gradient> = batch
            .par_chunks(CHUNK)
            .map(|indices| {
                let mut sum = zeros_like(&self.layers);

                for &index in indices {
                    self.backpropagate(&examples[index], &mut sum);
                }

                sum
            })
            .collect();
        let mut total = zeros_like(&self.layers);

        for part in &partial {
            for (into, from) in values_mut(&mut total).zip(values(part)) {
                *into += from / batch.len() as f32;
            }
        }

        total
    }

    /// Adds the gradient of one example to `sum`.
    fn backpropagate(&self, example: &Example, sum: &mut Gradient) {
        let activations = self.activations(&example.input);
        let output = activations.last().expect("the input is always present");
        let mut error: Vec<f32> = output
            .iter()
            .zip(example.target)
            .zip(SPREAD)
            .map(|((out, target), spread)| {
                (out - target / spread).clamp(-ROBUST_LIMIT, ROBUST_LIMIT)
            })
            .collect();

        for (index, layer) in self.layers.iter().enumerate().rev() {
            let input = &activations[index];
            let mut upstream = vec![0.0; input.len()];
            let rows = layer.weights.chunks_exact(input.len());
            let gradient_rows = sum[index].weights.chunks_exact_mut(input.len());

            for ((row, gradient_row), e) in rows.zip(gradient_rows).zip(&error) {
                for i in 0..input.len() {
                    gradient_row[i] += e * input[i];
                    upstream[i] += e * row[i];
                }
            }

            for (gradient, e) in sum[index].bias.iter_mut().zip(&error) {
                *gradient += e;
            }

            // The rectifier passes the error on only where it was open.
            for (up, value) in upstream.iter_mut().zip(input) {
                *up = if *value > 0.0 { *up } else { 0.0 };
            }

            error = upstream;
        }
    }

    /// Normalized input followed by the output of every layer.
    fn activations(&self, input: &[f32]) -> Vec<Vec<f32>> {
        let normalized = input
            .iter()
            .zip(&self.mean)
            .zip(&self.scale)
            .map(|((value, mean), scale)| (value - mean) * scale)
            .collect();
        let mut activations: Vec<Vec<f32>> = vec![normalized];

        for (index, layer) in self.layers.iter().enumerate() {
            let mut output = layer.apply(&activations[index]);

            if index + 1 < self.layers.len() {
                for value in &mut output {
                    *value = value.max(0.0);
                }
            }

            activations.push(output);
        }

        activations
    }

    /// Applies one Adam step with decoupled weight decay.
    fn update(&mut self, gradient: &Gradient, rate: f32) {
        self.updates += 1;
        let first_bias = 1.0 - 0.9f32.powi(self.updates);
        let second_bias = 1.0 - 0.999f32.powi(self.updates);
        let moments = values_mut(&mut self.first).zip(values_mut(&mut self.second));

        for ((weight, g), (m, v)) in values_mut(&mut self.layers)
            .zip(values(gradient))
            .zip(moments)
        {
            *m = 0.9 * *m + 0.1 * g;
            *v = 0.999 * *v + 0.001 * g * g;
            let step = (*m / first_bias) / ((*v / second_bias).sqrt() + 1e-8);
            *weight -= rate * (step + DECAY * *weight);
        }
    }
}

/// A layer with uniform random weights scaled to keep activations at unit size.
fn random_layer(inputs: usize, outputs: usize, rng: &mut fastrand::Rng) -> Layer {
    let range = (3.0 / inputs as f32).sqrt();

    Layer {
        weights: (0..inputs * outputs)
            .map(|_| (rng.f32() * 2.0 - 1.0) * range)
            .collect(),
        bias: vec![0.0; outputs],
    }
}

/// Mean and reciprocal standard deviation of every input.
fn input_statistics(examples: &[Example]) -> (Vec<f32>, Vec<f32>) {
    let count = examples.len().max(1) as f32;
    let mut mean = vec![0.0; FEATURES];
    let mut variance = vec![0.0; FEATURES];

    for example in examples {
        for (sum, value) in mean.iter_mut().zip(&example.input) {
            *sum += value / count;
        }
    }

    for example in examples {
        for ((sum, value), mean) in variance.iter_mut().zip(&example.input).zip(&mean) {
            *sum += (value - mean).powi(2) / count;
        }
    }

    let scale = variance.iter().map(|v| 1.0 / (v.sqrt() + 1e-3)).collect();

    (mean, scale)
}

/// Layers of the same shape filled with zeros.
fn zeros_like(layers: &[Layer]) -> Gradient {
    layers
        .iter()
        .map(|layer| Layer {
            weights: vec![0.0; layer.weights.len()],
            bias: vec![0.0; layer.bias.len()],
        })
        .collect()
}

/// All weights and biases, layer by layer.
fn values(layers: &[Layer]) -> impl Iterator<Item = &f32> {
    layers
        .iter()
        .flat_map(|layer| layer.weights.iter().chain(&layer.bias))
}

/// All weights and biases, layer by layer, for modification; same order as [`values`].
fn values_mut(layers: &mut [Layer]) -> impl Iterator<Item = &mut f32> {
    layers
        .iter_mut()
        .flat_map(|layer| layer.weights.iter_mut().chain(&mut layer.bias))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The network learns a simple linear relation, and folding in the normalization keeps it.
    #[test]
    fn learns_linear_relation() {
        let mut rng = fastrand::Rng::with_seed(5);
        let examples: Vec<Example> = (0..1000)
            .map(|_| {
                // Few inputs vary, so that few examples suffice.
                let mut input = vec![0.0; FEATURES];
                input[..8].fill_with(|| rng.f32());
                let mut target = [0.0; OUTPUTS];
                target[0] = 40.0 * (input[0] - 0.5);
                Example { input, target }
            })
            .collect();
        let mut trainer = Trainer::new(&examples);

        for epoch in 0..30 {
            trainer.epoch(&examples, epoch as f32 / 30.0);
        }

        let estimator = trainer.finish();
        let error = examples
            .iter()
            .map(|e| (estimator.run(&e.input)[0] - e.target[0]).abs())
            .sum::<f32>()
            / examples.len() as f32;
        assert!(error < 4.0, "mean error {error}");
    }
}
