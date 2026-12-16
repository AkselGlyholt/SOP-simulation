use crate::car::Controls;
use crate::network::{NeuralNetwork, Optimizer};
use crate::replay_buffer::{ReplayBuffer, Transition};
use crate::rng::Rng;
use crate::workers::WorkerPool;

/// Det diskrete action-space ud fra de 4 styresignaler, minus de fysisk
/// meningsløse kombinationer (speede og bakke samtidig, dreje begge veje
/// samtidig): 9 gyldige ud af 16.
#[must_use]
pub fn build_action_space() -> Vec<Controls> {
    (0..16u8)
        .map(|mask| Controls {
            forward: mask & 1 != 0,
            left: mask & 2 != 0,
            right: mask & 4 != 0,
            reverse: mask & 8 != 0,
        })
        .filter(|c| !(c.forward && c.reverse) && !(c.left && c.right))
        .collect()
}

#[derive(Clone)]
pub struct DqnConfig {
    /// Neuroner i hvert skjult lag, fx [64, 64] for to lag med 64.
    pub hidden_layers: Vec<usize>,
    /// Pr. beslutning (= `ACTION_REPEAT` frames): ~25 beslutninger frem.
    pub gamma: f32,
    /// Antal beslutninger hvis rewards lægges sammen, før resten af fremtiden
    /// skønnes med netværket (n-step returns). Med 1 når et crash kun staten
    /// lige før, og vognbaneskiftet der skulle have undgået det ligger flere
    /// beslutninger tidligere: bilen overlevede 69 % af testepisoderne med 1
    /// og 86 % med 5.
    pub n_step: usize,
    /// Adams skridtlængde ved start. 0.0001 er Stable-Baselines3s standard for DQN.
    pub learning_rate: f32,
    /// Skridtlængden falder lineært hertil over `lr_decay_steps` træningsskridt
    /// og bliver der. Med fast skridtlængde svingede sene checkpoints mellem
    /// 32 % og 100 % overlevelse og parkerede indimellem. Sæt lig `lr` for fast.
    pub lr_end: f32,
    pub lr_decay_steps: u64,
    pub epsilon_start: f64,
    pub epsilon_min: f64,
    /// Pr. TRÆNINGSSKRIDT; epsilon er under 0.1 efter ~100k skridt.
    pub epsilon_decay: f64,
    /// 10k glemte de sjældne nærved-situationer for hurtigt.
    pub buffer_capacity: usize,
    pub batch_size: usize,
    /// Antal træningsskridt mellem hver hard update af target-netværket.
    pub target_sync_every: u64,
    /// Batchen deles mellem så mange CPU-kerner pr. træningsskridt (se workers.rs).
    pub threads: usize,
    pub optimizer: Optimizer,
    /// Huber-tab: fejl større end delta tæller lineært i stedet for i anden, så
    /// én overraskende transition ikke kan kaste vægtene langt væk.
    pub huber_delta: Option<f32>,
    /// Gradientens længde klippes til højst dette pr. skridt.
    pub max_grad_norm: Option<f32>,
    /// Double DQN: hovednetværket vælger næste handling, target-netværket
    /// vurderer den. Max over støjende skøn er ellers systematisk for højt.
    pub double_dqn: bool,
    /// Rewards ganges med dette før de gemmes, så Q-værdierne ligger omkring 1
    /// i stedet for 100. Ellers er et crash en fejl på ~95, som Huber-tabet
    /// tæller som 1, og bilen lærer næsten ikke at crash er dårligt.
    /// (Den oprindelige DQN klippede rewards til [-1, 1] af samme grund.)
    pub reward_scale: f32,
    /// Målestøj på sensoren under både træning og måling (se `SensorFaults`).
    /// Det er en egenskab ved bilen, ikke ved agenten, men står her så den kan
    /// ændres pr. variant ligesom resten.
    pub sensor_noise: f64,
    /// Andelen af trænings-episoder hvor én tilfældig stråle er død hele
    /// episoden, så netværket kan lære ikke at stole på en enkelt stråle.
    /// Målingen af døde stråler til sidst laves uanset denne.
    pub sensor_failure_rate: f64,
}

impl Default for DqnConfig {
    fn default() -> Self {
        Self {
            hidden_layers: vec![64, 64],
            gamma: 0.96,
            n_step: 5,
            learning_rate: 0.0001,
            lr_end: 0.00001,
            lr_decay_steps: 2_400_000,
            epsilon_start: 1.0,
            epsilon_min: 0.05,
            epsilon_decay: 0.00003,
            buffer_capacity: 100_000,
            batch_size: 32,
            target_sync_every: 1000,
            threads: 2,
            // Uden de fire nedenfor eksploderede vægtene til NaN i 2x64-netværket
            // på alle testede seeds inden 1.2M skridt.
            optimizer: Optimizer::Adam,
            huber_delta: Some(1.0),
            max_grad_norm: Some(10.0),
            double_dqn: true,
            reward_scale: 0.01,
            sensor_noise: 0.0,
            sensor_failure_rate: 0.0,
        }
    }
}

impl DqnConfig {
    /// Skridtlængden efter `train_steps` træningsskridt: lineært fra `lr` til
    /// `lr_end` over `lr_decay_steps`, derefter `lr_end`.
    #[must_use]
    pub fn learning_rate_at(&self, train_steps: u64) -> f32 {
        let progress = (train_steps as f32 / self.lr_decay_steps.max(1) as f32).min(1.0);
        self.learning_rate + (self.lr_end - self.learning_rate) * progress
    }

    /// Navne og værdier for alle indstillinger, til rapporter. Navnene er dem
    /// `set()` forstår.
    #[must_use]
    pub fn entries(&self) -> Vec<(&'static str, String)> {
        let optional = |v: Option<f32>| v.map_or("none".to_string(), |v| v.to_string());
        vec![
            ("hidden", self.hidden_layers.iter().map(ToString::to_string).collect::<Vec<_>>().join("x")),
            ("gamma", self.gamma.to_string()),
            ("n_step", self.n_step.to_string()),
            ("lr", self.learning_rate.to_string()),
            ("lr_end", self.lr_end.to_string()),
            ("lr_decay_steps", self.lr_decay_steps.to_string()),
            ("optimizer", match self.optimizer { Optimizer::Adam => "adam", Optimizer::Sgd => "sgd" }.to_string()),
            ("huber", optional(self.huber_delta)),
            ("clip", optional(self.max_grad_norm)),
            ("double", self.double_dqn.to_string()),
            ("reward_scale", self.reward_scale.to_string()),
            ("batch", self.batch_size.to_string()),
            ("buffer", self.buffer_capacity.to_string()),
            ("target_sync", self.target_sync_every.to_string()),
            ("epsilon_start", self.epsilon_start.to_string()),
            ("epsilon_min", self.epsilon_min.to_string()),
            ("epsilon_decay", self.epsilon_decay.to_string()),
            ("threads", self.threads.to_string()),
            ("sensor_noise", self.sensor_noise.to_string()),
            ("sensor_failure_rate", self.sensor_failure_rate.to_string()),
        ]
    }

    /// Ændrer én indstilling ud fra navn og tekst, fx `set("hidden", "64x64")`
    /// eller `set("huber", "none")`. Navnene er dem `entries()` viser.
    ///
    /// # Errors
    /// Hvis navnet er ukendt eller værdien ikke kan læses.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        fn parse<T: std::str::FromStr>(key: &str, value: &str) -> Result<T, String> {
            value.parse().map_err(|_| format!("{key}: kan ikke læse '{value}'"))
        }
        let optional = |value: &str| -> Result<Option<f32>, String> {
            if value == "none" { Ok(None) } else { parse(key, value).map(Some) }
        };
        match key {
            "hidden" => {
                self.hidden_layers = value.split('x').map(|n| parse(key, n)).collect::<Result<_, _>>()?;
            }
            "gamma" => self.gamma = parse(key, value)?,
            "n_step" => {
                self.n_step = parse(key, value)?;
                if self.n_step == 0 {
                    return Err("n_step skal være mindst 1".to_string());
                }
            }
            "lr" => self.learning_rate = parse(key, value)?,
            "lr_end" => self.lr_end = parse(key, value)?,
            "lr_decay_steps" => self.lr_decay_steps = parse(key, value)?,
            "optimizer" => {
                self.optimizer = match value {
                    "adam" => Optimizer::Adam,
                    "sgd" => Optimizer::Sgd,
                    _ => return Err(format!("optimizer: '{value}' er hverken adam eller sgd")),
                };
            }
            "huber" => self.huber_delta = optional(value)?,
            "clip" => self.max_grad_norm = optional(value)?,
            "double" => self.double_dqn = parse(key, value)?,
            "reward_scale" => self.reward_scale = parse(key, value)?,
            "batch" => self.batch_size = parse(key, value)?,
            "buffer" => self.buffer_capacity = parse(key, value)?,
            "target_sync" => self.target_sync_every = parse(key, value)?,
            "epsilon_start" => self.epsilon_start = parse(key, value)?,
            "epsilon_min" => self.epsilon_min = parse(key, value)?,
            "epsilon_decay" => self.epsilon_decay = parse(key, value)?,
            "threads" => self.threads = parse(key, value)?,
            "sensor_noise" => self.sensor_noise = parse(key, value)?,
            "sensor_failure_rate" => self.sensor_failure_rate = parse(key, value)?,
            _ => {
                let known: Vec<_> = self.entries().into_iter().map(|(k, _)| k).collect();
                return Err(format!("ukendt indstilling '{key}' (kendte: {})", known.join(", ")));
            }
        }
        Ok(())
    }
}

/// Deep Q-learning: et hovednetværk der trænes, et target-netværk der giver
/// stabile mål, og en replay buffer at sample erfaringer fra.
pub struct DqnAgent {
    pub actions: Vec<Controls>,
    pub config: DqnConfig,
    /// Vægtene der trænes. Gradienterne fra trådene samles her.
    pub main_network: NeuralNetwork,
    replay_buffer: ReplayBuffer,
    /// Regner forward og backward for batchen fordelt på flere kerner.
    pool: WorkerPool,
    pub epsilon: f64,
    pub train_step_count: u64,
    /// Al tilfældighed i agenten (init, udforskning, sampling): seeded, så en
    /// træning kan genskabes.
    pub rng: Rng,
    batch_indices: Vec<usize>,
}

impl DqnAgent {
    #[must_use]
    pub fn new(state_size: usize, config: DqnConfig, mut rng: Rng) -> Self {
        let actions = build_action_space();
        let layers: Vec<usize> = std::iter::once(state_size)
            .chain(config.hidden_layers.iter().copied())
            .chain(std::iter::once(actions.len()))
            .collect();
        let main_network = NeuralNetwork::new(&layers, &mut rng);
        Self {
            pool: WorkerPool::new(config.threads, &main_network, &config, actions.len()),
            main_network,
            replay_buffer: ReplayBuffer::new(config.buffer_capacity),
            epsilon: config.epsilon_start,
            train_step_count: 0,
            batch_indices: Vec::with_capacity(config.batch_size),
            actions,
            config,
            rng,
        }
    }

    /// Epsilon-greedy: tilfældig handling med sandsynlighed epsilon, ellers den
    /// med højest Q-værdi. `greedy` springer udforskning over, så man ser hvad
    /// agenten faktisk har lært.
    pub fn choose_action(&mut self, state: &[f32], greedy: bool) -> usize {
        if !greedy && self.rng.next_f64() < self.epsilon {
            return self.rng.below(self.actions.len());
        }
        argmax(self.main_network.forward(state))
    }

    pub fn remember(&mut self, transition: Transition) {
        self.replay_buffer.add(transition);
    }

    /// Sampler én batch og tager ét gradient descent-skridt. Returnerer
    /// gennemsnitlig loss, eller None før bufferen har en hel batch.
    pub fn train(&mut self) -> Option<f32> {
        let batch_size = self.config.batch_size;
        if self.replay_buffer.len() < batch_size {
            return None;
        }

        self.batch_indices.clear();
        for _ in 0..batch_size {
            self.batch_indices.push(self.replay_buffer.sample_index(&mut self.rng));
        }
        // Batchen deles mellem kernerne, og gradienterne lægges sammen i fast
        // rækkefølge bagefter (se workers.rs).
        let chunk = batch_size.div_ceil(self.pool.workers.len());
        for (k, worker) in self.pool.workers.iter().enumerate() {
            let indices = self.batch_indices.get(k * chunk..((k + 1) * chunk).min(batch_size)).unwrap_or(&[]);
            let transitions: Vec<&Transition> = indices.iter().map(|&i| self.replay_buffer.get(i)).collect();
            worker.lock().unwrap().load(&self.main_network, &transitions);
        }
        self.pool.run();

        self.main_network.zero_gradients();
        let mut total_loss = 0.0;
        for worker in &self.pool.workers {
            let worker = worker.lock().unwrap();
            total_loss += worker.loss;
            self.main_network.add_gradients(&worker.main);
        }

        let c = &self.config;
        let learning_rate = c.learning_rate_at(self.train_step_count);
        self.main_network.apply_gradients(learning_rate, batch_size, c.max_grad_norm, c.optimizer);
        self.train_step_count += 1;

        // Eksponentielt aftagende epsilon, én gang pr. træningsskridt.
        self.epsilon = c.epsilon_min
            + (1.0 - c.epsilon_min) * (-c.epsilon_decay * self.train_step_count as f64).exp();

        if self.train_step_count.is_multiple_of(c.target_sync_every) {
            for worker in &self.pool.workers {
                worker.lock().unwrap().target.copy_from(&self.main_network);
            }
        }

        Some(total_loss / batch_size as f32)
    }
}

/// Indekset for den største værdi (første ved lighed): den greedy handling.
#[must_use]
pub fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..values.len() {
        if values[i] > values[best] {
            best = i;
        }
    }
    best
}
