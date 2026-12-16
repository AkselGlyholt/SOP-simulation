use crate::rng::Rng;

/// Én oplevelse: state, valgt handling, og hvad der skete de næste n
/// beslutninger (n-step, se `DqnConfig::n_step`).
#[derive(Clone)]
pub struct Transition {
    pub state: Vec<f32>,
    pub action: usize,
    /// Summen af de n rewards, hver ganget med gamma pr. beslutning den ligger ude.
    pub reward: f32,
    /// Staten efter de n beslutninger.
    pub next_state: Vec<f32>,
    /// Kun crash er terminal (timeout er bare et afbrudt forløb).
    pub done: bool,
    /// gamma^n: hvor meget Q-værdien af `next_state` tæller i targetet. n er
    /// kortere end `n_step` for de sidste beslutninger i en episode.
    pub discount: f32,
}

/// Cirkulær kø af transitions. Når den er fuld, overskrives den ældste.
pub struct ReplayBuffer {
    capacity: usize,
    buffer: Vec<Transition>,
    /// Hvor i bufferen den NÆSTE overskrivning skal ske.
    position: usize,
}

impl ReplayBuffer {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self { capacity, buffer: Vec::with_capacity(capacity), position: 0 }
    }

    pub fn add(&mut self, transition: Transition) {
        if self.buffer.len() < self.capacity {
            self.buffer.push(transition);
        } else {
            self.buffer[self.position] = transition;
            self.position = (self.position + 1) % self.capacity;
        }
    }

    /// Tilfældigt indeks MED tilbagelægning: simplere, og gør intet reelt fra
    /// eller til når bufferen er stor ift. batchen.
    pub fn sample_index(&self, rng: &mut Rng) -> usize {
        rng.below(self.buffer.len())
    }

    #[must_use]
    pub fn get(&self, index: usize) -> &Transition {
        &self.buffer[index]
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }
}
