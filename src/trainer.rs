use std::collections::VecDeque;

use crate::agent::{DqnAgent, DqnConfig};
use crate::replay_buffer::Transition;
use crate::rng::Rng;
use crate::sensor::SensorFaults;
use crate::world::{ACTION_REPEAT, MAX_FRAMES_PER_EPISODE, Outcome, TRAFFIC_SEED, World};

/// Standard-seed for vinduet. Et seed styrer agentens tilfældighed (vægt-init,
/// udforskning, sampling) og trænings-trafikken, så to seeds er to helt
/// uafhængige kørsler.
pub const DEFAULT_SEED: u32 = 7;

/// Det der vises i stats-panelet.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub episode: u64,
    pub train_steps: u64,
    pub steps_per_second: f64,
    pub epsilon: f64,
    pub last_reward: f64,
    pub last_distance: f64,
    pub last_frames: u32,
    /// None indtil bufferen har en hel batch.
    pub loss: Option<f64>,
}

/// Én trænings-episode, som den gemmes i episodes.csv.
#[derive(Clone, Debug)]
pub struct EpisodeRecord {
    pub episode: u64,
    /// Træningsskridt taget da episoden sluttede.
    pub train_steps: u64,
    /// Summen af (uskalerede) rewards.
    pub reward: f64,
    pub distance: f64,
    pub frames: u32,
    pub outcome: Outcome,
    pub epsilon: f64,
    /// Gennemsnitligt tab over episodens træningsskridt (None under opvarmning).
    pub mean_loss: Option<f64>,
}

/// Træningsløkken: én agent i én verden, én beslutning ad gangen.
pub struct Trainer {
    pub world: World,
    pub agent: DqnAgent,
    pub stats: Stats,
    state: Vec<f32>,
    frame_in_episode: u32,
    episode_reward: f64,
    loss_sum: f64,
    loss_count: u32,
    /// De seneste beslutninger (state, handling, skaleret reward), som endnu
    /// mangler rewards for at have alle `n_step`.
    pending: VecDeque<(Vec<f32>, usize, f32)>,
}

impl Trainer {
    #[must_use]
    pub fn new(config: DqnConfig, seed: u32) -> Self {
        let mut world = World::new(TRAFFIC_SEED.wrapping_add(seed));
        world.set_sensor_faults(SensorFaults { noise: config.sensor_noise, dead_ray: None });
        let state = world.reset();
        let agent = DqnAgent::new(state.len(), config, Rng::new(seed));
        let mut trainer = Self {
            world,
            agent,
            stats: Stats::default(),
            state,
            frame_in_episode: 0,
            episode_reward: 0.0,
            loss_sum: 0.0,
            loss_count: 0,
            pending: VecDeque::new(),
        };
        trainer.pick_dead_ray();
        trainer
    }

    /// Vælger om en stråle er død i den episode der starter nu, og hvilken
    /// (se `DqnConfig::sensor_failure_rate`). Uden sensorfejl trækkes ingen
    /// tilfældige tal, så en kørsel uden fejl er uændret.
    fn pick_dead_ray(&mut self) {
        let config = &self.agent.config;
        if config.sensor_failure_rate <= 0.0 {
            return;
        }
        let ray_count = self.world.car.sensor.as_ref().map_or(0, |s| s.ray_count);
        let fails = self.agent.rng.next_f64() < config.sensor_failure_rate;
        let dead_ray = fails.then(|| self.agent.rng.below(ray_count));
        self.world.set_sensor_faults(SensorFaults { noise: config.sensor_noise, dead_ray });
    }

    /// Én beslutning: vælg handling, hold den i `ACTION_REPEAT` frames, gem
    /// de transitions der nu har alle deres rewards og tag ét træningsskridt. Returnerer episoden hvis den
    /// sluttede med denne beslutning.
    pub fn step(&mut self) -> Option<EpisodeRecord> {
        let action = self.agent.choose_action(&self.state, false);
        self.world.car.controls = self.agent.actions[action];

        let mut reward = 0.0;
        for _ in 0..ACTION_REPEAT {
            if self.world.car.crashed {
                break;
            }
            self.world.frame();
            reward += self.world.car.reward();
            self.frame_in_episode += 1;
        }

        let crashed = self.world.car.crashed;
        let next_state = self.world.car.state();
        let episode_over = crashed || self.frame_in_episode >= MAX_FRAMES_PER_EPISODE;
        let (gamma, n_step) = (self.agent.config.gamma, self.agent.config.n_step);
        let state = std::mem::replace(&mut self.state, next_state.clone());
        self.pending.push_back((state, action, reward as f32 * self.agent.config.reward_scale));
        // Den ældste ventende beslutning gemmes når den har n rewards. Slutter
        // episoden, gemmes resten med de rewards de nåede at få.
        // Kun crash er terminal. Timeout er bare et afbrudt forløb: bilen kunne
        // have kørt videre, så Q-værdien skal stadig bootstrappes derfra.
        while self.pending.len() >= n_step || (episode_over && !self.pending.is_empty()) {
            let steps = self.pending.len();
            let n_step_reward = self.pending.iter().rev().fold(0.0, |later, step| step.2 + gamma * later);
            let (state, action, _) = self.pending.pop_front().expect("ikke tom");
            self.agent.remember(Transition {
                state,
                action,
                reward: n_step_reward,
                next_state: next_state.clone(),
                done: crashed,
                discount: gamma.powi(steps as i32),
            });
        }
        if let Some(loss) = self.agent.train() {
            self.stats.loss = Some(f64::from(loss));
            self.loss_sum += f64::from(loss);
            self.loss_count += 1;
        }
        self.episode_reward += reward;
        self.stats.train_steps = self.agent.train_step_count;
        self.stats.epsilon = self.agent.epsilon;

        if !episode_over {
            return None;
        }

        let car = &self.world.car;
        let record = EpisodeRecord {
            episode: self.stats.episode + 1,
            train_steps: self.agent.train_step_count,
            reward: self.episode_reward,
            distance: car.start.y - car.y,
            frames: self.frame_in_episode,
            outcome: self.world.outcome(),
            epsilon: self.agent.epsilon,
            mean_loss: (self.loss_count > 0).then(|| self.loss_sum / f64::from(self.loss_count)),
        };
        self.stats.episode = record.episode;
        self.stats.last_reward = record.reward;
        self.stats.last_distance = record.distance;
        self.stats.last_frames = record.frames;
        self.episode_reward = 0.0;
        self.frame_in_episode = 0;
        self.loss_sum = 0.0;
        self.loss_count = 0;
        self.pick_dead_ray();
        self.state = self.world.reset();
        Some(record)
    }

    #[must_use]
    pub fn state(&self) -> &[f32] {
        &self.state
    }
}
