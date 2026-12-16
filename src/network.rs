use crate::rng::Rng;

/// Hvordan gradienten omsættes til et skridt for vægtene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Optimizer {
    /// w <- w - eta * g
    Sgd,
    /// Skridtet skaleres pr. vægt efter dens nylige gradienter (Kingma & Ba, 2015).
    Adam,
}

/// Lille fuldt forbundet netværk (MLP): `ReLU` i de skjulte lag, lineært
/// output-lag (Q-værdier skal kunne være alle reelle tal).
///
/// Regner i f32 (32-bit kommatal) som næsten alle ML-biblioteker: CPU'en kan
/// regne dobbelt så mange f32 som f64 pr. instruktion, og præcisionen (~7
/// cifre) er rigeligt til vægte der alligevel justeres i små skridt.
///
/// Træning kører en hel batch gennem hvert lag på én gang (`forward_batch` og
/// `backward_batch`). Data for en batch ligger søjlevis: `x[i * batch + b]` er
/// værdi i for eksempel b. Så regner den inderste løkke alle eksempler side om
/// side, uafhængigt af hinanden, i stedet for én lang kæde af additioner der
/// hver venter på den forrige. Hvert eksempels summer lægges stadig sammen i
/// samme rækkefølge, så resultatet er præcis det samme som ét ad gangen.
#[derive(Clone)]
pub struct NeuralNetwork {
    pub levels: Vec<Level>,
    /// Antal Adam-skridt taget, til bias-korrektionen.
    adam_steps: i32,
}

impl NeuralNetwork {
    pub fn new(neuron_counts: &[usize], rng: &mut Rng) -> Self {
        let last = neuron_counts.len() - 2;
        let levels = neuron_counts
            .windows(2)
            .enumerate()
            .map(|(i, pair)| Level::new(pair[0], pair[1], i < last, rng))
            .collect();
        Self { levels, adam_steps: 0 }
    }

    /// Kør input gennem hele netværket, lag for lag. Returnerer Q-værdierne
    /// (én pr. handling), lånt fra sidste lag.
    pub fn forward(&mut self, inputs: &[f32]) -> &[f32] {
        let (first, rest) = self.levels.split_first_mut().expect("mindst ét lag");
        first.forward(inputs);
        let mut previous = &*first;
        for level in rest {
            level.forward(&previous.outputs);
            previous = level;
        }
        &previous.outputs
    }

    /// Kør en hel batch gennem netværket. `inputs[i * batch + b]` er input i
    /// for eksempel b. Returnerer outputtet i samme form, lånt fra sidste lag.
    /// Gemmer det `backward_batch()` skal bruge.
    pub fn forward_batch(&mut self, inputs: &[f32], batch: usize) -> &[f32] {
        let (first, rest) = self.levels.split_first_mut().expect("mindst ét lag");
        first.forward_batch(inputs, batch);
        let mut previous = &*first;
        for level in rest {
            level.forward_batch(&previous.batch_outputs, batch);
            previous = level;
        }
        &previous.batch_outputs
    }

    /// Kør gradienten baglæns gennem hele netværket for den batch der sidst blev
    /// kørt med `forward_batch()`. `output_gradient[j * batch + b]` er dL/da for
    /// output j i eksempel b (typisk 0 undtagen for den valgte handling).
    pub fn backward_batch(&mut self, output_gradient: &[f32], batch: usize) {
        let last = self.levels.len() - 1;
        // Første lag behøver ikke sende gradienten videre: der er intet lag før.
        self.levels[last].backward_batch(output_gradient, batch, last > 0);
        for i in (0..last).rev() {
            let (before, after) = self.levels.split_at_mut(i + 1);
            before[i].backward_batch(&after[0].batch_input_gradient, batch, i > 0);
        }
    }

    pub fn zero_gradients(&mut self) {
        for level in &mut self.levels {
            level.weight_gradients.fill(0.0);
            level.bias_gradients.fill(0.0);
        }
    }

    /// Lægger `other`s opsamlede gradienter til dette netværks (samme form).
    /// Bruges til at samle trådenes dele af en batch.
    pub fn add_gradients(&mut self, other: &NeuralNetwork) {
        for (dst, src) in self.levels.iter_mut().zip(&other.levels) {
            for (g, o) in dst.weight_gradients.iter_mut().zip(&src.weight_gradients) {
                *g += o;
            }
            for (g, o) in dst.bias_gradients.iter_mut().zip(&src.bias_gradients) {
                *g += o;
            }
        }
    }

    /// Opdaterer vægtene med gennemsnitsgradienten over batchen. Er dens længde
    /// over `max_norm`, skaleres den ned til `max_norm`, så ét skridt aldrig
    /// kan flytte vægtene ubegrænset langt.
    pub fn apply_gradients(&mut self, learning_rate: f32, batch_size: usize, max_norm: Option<f32>, optimizer: Optimizer) {
        let batch = batch_size as f32;
        let mut factor = 1.0;
        if let Some(max_norm) = max_norm {
            let squared: f32 = self.levels.iter()
                .flat_map(|l| l.weight_gradients.iter().chain(&l.bias_gradients))
                .map(|g| (g / batch) * (g / batch))
                .sum();
            let norm = squared.sqrt();
            if norm > max_norm {
                factor = max_norm / norm;
            }
        }
        if optimizer == Optimizer::Adam {
            self.adam_steps += 1;
        }
        for level in &mut self.levels {
            level.apply_gradients(learning_rate, batch, factor, optimizer, self.adam_steps);
        }
    }

    /// Længden (2-normen) af hvert lags parametre, vægte og bias samlet.
    /// Med `other` givet: længden af forskellen til `other`s parametre i
    /// samme lag, altså hvor langt laget har flyttet sig. Til rapporterne.
    #[must_use]
    pub fn layer_norms(&self, other: Option<&NeuralNetwork>) -> Vec<f64> {
        self.levels
            .iter()
            .enumerate()
            .map(|(l, level)| {
                let own = level.weights.iter().chain(&level.biases);
                let squared: f64 = match other {
                    Some(other) => {
                        let theirs = other.levels[l].weights.iter().chain(&other.levels[l].biases);
                        own.zip(theirs).map(|(a, b)| f64::from(a - b).powi(2)).sum()
                    }
                    None => own.map(|a| f64::from(*a).powi(2)).sum(),
                };
                squared.sqrt()
            })
            .collect()
    }

    /// Hard update: kopier vægtene fra `source` (target-sync).
    pub fn copy_from(&mut self, source: &NeuralNetwork) {
        for (dst, src) in self.levels.iter_mut().zip(&source.levels) {
            dst.weights.copy_from_slice(&src.weights);
            dst.biases.copy_from_slice(&src.biases);
        }
    }
}

#[derive(Clone)]
pub struct Level {
    pub input_count: usize,
    pub output_count: usize,
    /// `ReLU` for skjulte lag, lineær for output-laget.
    pub relu: bool,
    /// `weights[j * input_count + i]` = vægten fra input i til output-neuron j.
    /// Én række pr. output-neuron, så den inderste løkke læser sammenhængende.
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,

    /// Output fra seneste `forward()` (ét eksempel), bl.a. til visningen.
    pub outputs: Vec<f32>,

    // Fra seneste forward_batch(), skal bruges i backward_batch(). Søjlevis
    // (`[j * batch + b]`), undtagen inputs der er rækkevis (`[b * input_count + i]`),
    // så vægt-gradienten kan læse ét eksempels inputs sammenhængende.
    batch_inputs: Vec<f32>,
    batch_z: Vec<f32>,
    batch_outputs: Vec<f32>,
    /// dL/dx for hele batchen fra seneste `backward_batch()`, søjlevis.
    batch_input_gradient: Vec<f32>,

    // Gradienter samlet over en hel batch (nulstilles med zero_gradients()).
    weight_gradients: Vec<f32>,
    bias_gradients: Vec<f32>,
    // Adams løbende gennemsnit af gradienten (m) og gradienten i anden (v).
    adam_m: Vec<f32>,
    adam_v: Vec<f32>,
    /// Ét eksempels dL/dx under `backward_batch()`.
    input_gradient: Vec<f32>,
}

impl Level {
    fn new(input_count: usize, output_count: usize, relu: bool, rng: &mut Rng) -> Self {
        // He-initialisering: skaleret efter antal inputs, så variansen af z
        // holdes fornuftig gennem laget, uanset netværkets bredde. Vigtigt for
        // ReLU-netværk: undgår at outputs "dør" (bliver 0) eller eksploderer i
        // de første mange træningsskridt.
        let scale = (2.0 / input_count as f32).sqrt();
        let mut weights = vec![0.0; input_count * output_count];
        for i in 0..input_count {
            for j in 0..output_count {
                weights[j * input_count + i] = (rng.next_f64() * 2.0 - 1.0) as f32 * scale;
            }
        }

        Self {
            input_count,
            output_count,
            relu,
            weights,
            // Bias starter på 0. Modsat vægte er der ingen grund til at starte
            // bias tilfældigt; det lærer sig selv hen mod den rigtige værdi.
            biases: vec![0.0; output_count],
            outputs: vec![0.0; output_count],
            batch_inputs: Vec::new(),
            batch_z: Vec::new(),
            batch_outputs: Vec::new(),
            batch_input_gradient: Vec::new(),
            weight_gradients: vec![0.0; input_count * output_count],
            bias_gradients: vec![0.0; output_count],
            adam_m: vec![0.0; (input_count + 1) * output_count],
            adam_v: vec![0.0; (input_count + 1) * output_count],
            input_gradient: vec![0.0; input_count],
        }
    }

    /// Forward pass for ét eksempel: z = W·x + b, a = f(z).
    fn forward(&mut self, inputs: &[f32]) {
        for j in 0..self.output_count {
            let row = &self.weights[j * self.input_count..(j + 1) * self.input_count];
            let mut sum = self.biases[j];
            for (x, w) in inputs.iter().zip(row) {
                sum += x * w;
            }
            self.outputs[j] = if self.relu && sum <= 0.0 { 0.0 } else { sum };
        }
    }

    /// Forward pass for en hel batch (søjlevis inputs). Samme regning som
    /// `forward()`, men den inderste løkke går over eksemplerne.
    fn forward_batch(&mut self, inputs: &[f32], batch: usize) {
        let (n_in, n_out) = (self.input_count, self.output_count);
        self.batch_z.resize(n_out * batch, 0.0);
        self.batch_outputs.resize(n_out * batch, 0.0);
        self.batch_inputs.resize(n_in * batch, 0.0);

        // Rækkevis kopi af inputs til backward_batch().
        for b in 0..batch {
            for i in 0..n_in {
                self.batch_inputs[b * n_in + i] = inputs[i * batch + b];
            }
        }

        // LANES eksempler ad gangen holder deres summer i CPU-registre gennem
        // hele summen, i stedet for at gemme og hente dem for hvert input.
        // Eksempler der ikke fylder en hel blok regnes én ad gangen.
        const LANES: usize = 16;
        for j in 0..n_out {
            let row = &self.weights[j * n_in..(j + 1) * n_in];
            let mut start = 0;
            while start + LANES <= batch {
                let mut sums = [self.biases[j]; LANES];
                for (i, &w) in row.iter().enumerate() {
                    let x: &[f32; LANES] = inputs[i * batch + start..][..LANES].try_into().unwrap();
                    for k in 0..LANES {
                        sums[k] += x[k] * w;
                    }
                }
                self.batch_z[j * batch + start..][..LANES].copy_from_slice(&sums);
                start += LANES;
            }
            for b in start..batch {
                let mut sum = self.biases[j];
                for (i, &w) in row.iter().enumerate() {
                    sum += inputs[i * batch + b] * w;
                }
                self.batch_z[j * batch + b] = sum;
            }
        }

        for (a, &z) in self.batch_outputs.iter_mut().zip(&self.batch_z) {
            *a = if self.relu && z <= 0.0 { 0.0 } else { z }; // lineær i output-laget
        }
    }

    /// Backward pass, kædereglen for ét lag, for hele batchen. Gradienterne
    /// LÆGGES TIL (nulstilles ikke her) i samme rækkefølge som hvis eksemplerne
    /// blev kørt ét ad gangen. Kald `zero_gradients()` før hver batch og
    /// `apply_gradients()` til sidst.
    fn backward_batch(&mut self, output_gradient: &[f32], batch: usize, with_input_gradient: bool) {
        let (n_in, n_out) = (self.input_count, self.output_count);
        if with_input_gradient {
            self.batch_input_gradient.resize(n_in * batch, 0.0);
        }

        for b in 0..batch {
            let x = &self.batch_inputs[b * n_in..(b + 1) * n_in];
            self.input_gradient.fill(0.0);

            for j in 0..n_out {
                // Led 1+2: dL/da_j * da_j/dz_j (ReLU' er 1 hvis z > 0, ellers 0)
                let da_dz = if self.relu { if self.batch_z[j * batch + b] > 0.0 { 1.0 } else { 0.0 } } else { 1.0 };
                let dl_dz = output_gradient[j * batch + b] * da_dz;
                if dl_dz == 0.0 {
                    continue; // bidrager ikke med noget: spring over
                }

                // dL/db_j = dL/dz_j (bias' "input" er altid 1)
                self.bias_gradients[j] += dl_dz;

                let row = j * n_in..(j + 1) * n_in;
                // Led 3: dL/dw_ij = dL/dz_j * x_i
                for (g, x) in self.weight_gradients[row.clone()].iter_mut().zip(x) {
                    *g += dl_dz * x;
                }
                if with_input_gradient {
                    // Videre baglæns: dL/dx_i = sum over j af dL/dz_j * w_ij
                    for (g, w) in self.input_gradient.iter_mut().zip(&self.weights[row]) {
                        *g += dl_dz * w;
                    }
                }
            }

            if with_input_gradient {
                for (i, g) in self.input_gradient.iter().enumerate() {
                    self.batch_input_gradient[i * batch + b] = *g;
                }
            }
        }
    }

    /// Ét skridt for lagets vægte og bias. `factor` er gradient-klipningen.
    fn apply_gradients(&mut self, learning_rate: f32, batch_size: f32, factor: f32, optimizer: Optimizer, step: i32) {
        // Vægte og bias opdateres i hver sin løkke over et sammenhængende
        // stykke hukommelse, så compileren kan regne flere tal pr. instruktion.
        let (m_weights, m_biases) = self.adam_m.split_at_mut(self.weights.len());
        let (v_weights, v_biases) = self.adam_v.split_at_mut(self.weights.len());
        let parts = [
            (&mut self.weights[..], &self.weight_gradients[..], m_weights, v_weights),
            (&mut self.biases[..], &self.bias_gradients[..], m_biases, v_biases),
        ];
        for (params, grads, m, v) in parts {
            match optimizer {
                // Gradient descent: w <- w - eta * gennemsnitlig gradient.
                Optimizer::Sgd => {
                    for (w, g) in params.iter_mut().zip(grads) {
                        *w -= learning_rate * (g / batch_size * factor);
                    }
                }
                Optimizer::Adam => {
                    const BETA1: f32 = 0.9;
                    const BETA2: f32 = 0.999;
                    const EPSILON: f32 = 1e-8;
                    let (c1, c2) = (1.0 - BETA1.powi(step), 1.0 - BETA2.powi(step));
                    for (((w, g), m), v) in params.iter_mut().zip(grads).zip(m.iter_mut()).zip(v.iter_mut()) {
                        let g = g / batch_size * factor;
                        *m = BETA1 * *m + (1.0 - BETA1) * g;
                        *v = BETA2 * *v + (1.0 - BETA2) * g * g;
                        *w -= learning_rate * (*m / c1) / ((*v / c2).sqrt() + EPSILON);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tabet testen bruger: halvdelen af den kvadrerede fejl, lagt sammen over
    /// alle outputs og eksempler. Så er dL/da = a - y.
    fn loss(network: &mut NeuralNetwork, inputs: &[f32], targets: &[f32], batch: usize) -> f64 {
        let outputs = network.forward_batch(inputs, batch);
        outputs.iter().zip(targets).map(|(a, y)| 0.5 * f64::from(a - y).powi(2)).sum()
    }

    /// Fortegnet på hver skjult neurons z for hvert eksempel, efter seneste forward.
    fn relu_pattern(network: &NeuralNetwork) -> Vec<bool> {
        network.levels.iter().filter(|l| l.relu).flat_map(|l| l.batch_z.iter().map(|&z| z > 0.0)).collect()
    }

    /// Parameter nummer `index` i et lag: først vægtene, så bias.
    fn parameter(network: &mut NeuralNetwork, level: usize, index: usize) -> &mut f32 {
        let level = &mut network.levels[level];
        let weights = level.weights.len();
        if index < weights { &mut level.weights[index] } else { &mut level.biases[index - weights] }
    }

    /// Gradient-tjek: backpropagation skal give den samme gradient som man
    /// måler ved at skubbe hver vægt en lille smule op og ned og se hvor meget
    /// tabet ændrer sig, dL/dw ≈ (L(w + h) - L(w - h)) / 2h. Den målte gradient
    /// bruger kun forward pass, så de to er uafhængige: passer de, er
    /// kædereglen i `backward_batch()` udledt og programmeret rigtigt.
    #[test]
    fn backpropagation_matches_measured_gradient() {
        const H: f32 = 1e-3;
        // 20 eksempler, så både blokken på 16 og resten i forward_batch() er med.
        let batch = 20;
        let sizes = [5, 8, 6, 3];
        let mut rng = Rng::new(42);
        let mut network = NeuralNetwork::new(&sizes, &mut rng);
        let mut random = |n: usize| -> Vec<f32> { (0..n).map(|_| (rng.next_f64() * 2.0 - 1.0) as f32).collect() };
        let inputs = random(sizes[0] * batch);
        let targets = random(sizes[3] * batch);
        for level in &mut network.levels {
            level.biases = random(level.output_count); // bias er ellers 0 fra start
        }

        // Backpropagation.
        let outputs = network.forward_batch(&inputs, batch).to_vec();
        let pattern = relu_pattern(&network);
        let output_gradient: Vec<f32> = outputs.iter().zip(&targets).map(|(a, y)| a - y).collect();
        network.zero_gradients();
        network.backward_batch(&output_gradient, batch);

        let (mut checked, mut skipped) = (0, 0);
        for l in 0..network.levels.len() {
            let weights = network.levels[l].weights.len();
            for p in 0..weights + network.levels[l].biases.len() {
                let original = *parameter(&mut network, l, p);
                let mut measure = |value: f32| {
                    *parameter(&mut network, l, p) = value;
                    let l = loss(&mut network, &inputs, &targets, batch);
                    (l, relu_pattern(&network))
                };
                let (up, pattern_up) = measure(original + H);
                let (down, pattern_down) = measure(original - H);
                measure(original);

                // Skifter en neuron mellem tændt og slukket undervejs, har tabet
                // et knæk dér, og en målt hældning hen over et knæk er ikke gradienten.
                if pattern_up != pattern || pattern_down != pattern {
                    skipped += 1;
                    continue;
                }
                let measured = (up - down) / f64::from(2.0 * H);
                let level = &network.levels[l];
                let backprop = f64::from(if p < weights { level.weight_gradients[p] } else { level.bias_gradients[p - weights] });
                let tolerance = 2e-3 + 2e-3 * measured.abs();
                assert!(
                    (backprop - measured).abs() <= tolerance,
                    "lag {l}, parameter {p}: backpropagation {backprop:.5}, målt {measured:.5}"
                );
                checked += 1;
            }
        }
        assert!(checked > 100 && skipped < checked / 4, "tjekkede {checked}, sprang {skipped} over");
    }
}
