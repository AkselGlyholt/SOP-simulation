//! Deler hvert træningsskridt mellem flere CPU-kerner.
//!
//! Batchen deles i lige store dele. Hver worker regner forward og backward for
//! sin del med sin egen kopi af netværkene, og agenten lægger gradienterne
//! sammen i fast rækkefølge bagefter, så en kørsel kan genskabes uanset
//! trådenes timing.
//!
//! Et træningsskridt tager kun ~60 µs. Tråde der sover mellem skridtene bruger
//! længere tid på at vågne end på at regne, så de ekstra tråde venter aktivt
//! (spinner) i stedet. Det holder hver ekstra kerne på 100 % mens der trænes.

use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crate::agent::DqnConfig;
use crate::network::NeuralNetwork;
use crate::replay_buffer::Transition;

/// Én kernes andel af et træningsskridt: egne kopier af netværkene og egne
/// buffere, så kernerne aldrig skriver til det samme.
pub struct Worker {
    pub main: NeuralNetwork,
    pub target: NeuralNetwork,
    config: DqnConfig,
    action_count: usize,
    /// Summen af tabet over workerens del af batchen, efter `compute()`.
    pub loss: f32,

    // Workerens del af batchen, søjlevis: states[i * n + b] er værdi i i
    // eksempel b (se NeuralNetwork).
    n: usize,
    states: Vec<f32>,
    next_states: Vec<f32>,
    rewards: Vec<f32>,
    actions: Vec<usize>,
    done: Vec<bool>,
    discounts: Vec<f32>,

    targets: Vec<f32>,
    best_next: Vec<usize>,
    output_gradient: Vec<f32>,
}

impl Worker {
    fn new(network: &NeuralNetwork, config: &DqnConfig, action_count: usize) -> Self {
        Self {
            main: network.clone(),
            target: network.clone(),
            config: config.clone(),
            action_count,
            loss: 0.0,
            n: 0,
            states: Vec::new(),
            next_states: Vec::new(),
            rewards: Vec::new(),
            actions: Vec::new(),
            done: Vec::new(),
            discounts: Vec::new(),
            targets: Vec::new(),
            best_next: Vec::new(),
            output_gradient: Vec::new(),
        }
    }

    /// Giver workeren de nyeste vægte og dens del af batchen.
    pub fn load(&mut self, main: &NeuralNetwork, transitions: &[&Transition]) {
        self.main.copy_from(main);
        let n = transitions.len();
        self.n = n;
        let state_size = transitions.first().map_or(0, |t| t.state.len());
        self.states.resize(state_size * n, 0.0);
        self.next_states.resize(state_size * n, 0.0);
        self.rewards.clear();
        self.actions.clear();
        self.done.clear();
        self.discounts.clear();
        for (b, t) in transitions.iter().enumerate() {
            for i in 0..state_size {
                self.states[i * n + b] = t.state[i];
                self.next_states[i * n + b] = t.next_state[i];
            }
            self.rewards.push(t.reward);
            self.actions.push(t.action);
            self.done.push(t.done);
            self.discounts.push(t.discount);
        }
    }

    /// Forward og backward for workerens del af batchen. Gradienterne ender i
    /// `self.main`, summen af tabet i `self.loss`.
    fn compute(&mut self) {
        let (n, actions) = (self.n, self.action_count);
        self.main.zero_gradients();
        self.loss = 0.0;
        if n == 0 {
            return;
        }

        // Double DQN: hovednetværket vælger a* for hver næste state ...
        if self.config.double_dqn {
            let main_next = self.main.forward_batch(&self.next_states, n);
            self.best_next.clear();
            self.best_next.extend((0..n).map(|b| {
                let mut best = 0;
                for j in 1..actions {
                    if main_next[j * n + b] > main_next[best * n + b] {
                        best = j;
                    }
                }
                best
            }));
        }

        // ... og target-netværket vurderer den.
        // Bellman-target: y = r hvis episoden er slut, ellers r + gamma^n * Q(s', a*),
        // hvor r er de n rewards lagt sammen og s' staten efter dem.
        let next_q = self.target.forward_batch(&self.next_states, n);
        self.targets.clear();
        for b in 0..n {
            let mut target = self.rewards[b];
            if !self.done[b] {
                let next_value = if self.config.double_dqn {
                    next_q[self.best_next[b] * n + b]
                } else {
                    (1..actions).fold(next_q[b], |m, j| if next_q[j * n + b] > m { next_q[j * n + b] } else { m })
                };
                target += self.discounts[b] * next_value;
            }
            self.targets.push(target);
        }

        // Forward på hovednetværket SIDST, så det backward_batch() bruger hører
        // til batchens states.
        let q = self.main.forward_batch(&self.states, n);
        self.output_gradient.clear();
        self.output_gradient.resize(actions * n, 0.0);
        let mut loss = 0.0;
        for b in 0..n {
            let action = self.actions[b];
            let error = self.targets[b] - q[action * n + b]; // (y - Q(s,a))

            // dL/dQ er kun forskellig fra 0 for den valgte handling: de andre
            // Q-værdier havde ingen target denne gang.
            self.output_gradient[action * n + b] = match self.config.huber_delta {
                // Kvadreret fejl: L = e^2, dL/dQ = -2e
                None => {
                    loss += error * error;
                    -2.0 * error
                }
                // Huber: L = e^2/2 for |e| <= delta, ellers delta(|e| - delta/2), dL/dQ = -clamp(e)
                Some(delta) => {
                    loss += if error.abs() <= delta { 0.5 * error * error } else { delta * (error.abs() - 0.5 * delta) };
                    -error.clamp(-delta, delta)
                }
            };
        }
        self.main.backward_batch(&self.output_gradient, n);
        self.loss = loss;
    }
}

/// Signalet mellem agenten og de ekstra tråde.
struct Signal {
    /// Tælles op for hvert skridt. En tråd regner, når den ser et nyt tal.
    generation: AtomicU64,
    /// Antal ekstra tråde der endnu ikke er færdige med skridtet.
    pending: AtomicUsize,
    shutdown: AtomicBool,
}

/// `workers[0]` regnes på den kaldende tråd, resten på hver sin ekstra tråd.
pub struct WorkerPool {
    pub workers: Vec<Arc<Mutex<Worker>>>,
    signal: Arc<Signal>,
    threads: Vec<JoinHandle<()>>,
}

impl WorkerPool {
    #[must_use]
    pub fn new(count: usize, network: &NeuralNetwork, config: &DqnConfig, action_count: usize) -> Self {
        let workers: Vec<_> = (0..count.max(1))
            .map(|_| Arc::new(Mutex::new(Worker::new(network, config, action_count))))
            .collect();
        let signal = Arc::new(Signal {
            generation: AtomicU64::new(0),
            pending: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
        });
        let threads = workers[1..]
            .iter()
            .map(|worker| {
                let (worker, signal) = (Arc::clone(worker), Arc::clone(&signal));
                thread::spawn(move || {
                    let mut seen = 0;
                    loop {
                        let generation = signal.generation.load(Ordering::Acquire);
                        if generation == seen {
                            if signal.shutdown.load(Ordering::Relaxed) {
                                return;
                            }
                            spin_loop();
                            continue;
                        }
                        seen = generation;
                        worker.lock().unwrap().compute();
                        signal.pending.fetch_sub(1, Ordering::Release);
                    }
                })
            })
            .collect();
        Self { workers, signal, threads }
    }

    /// Kører `compute()` på alle workers samtidig og venter til de er færdige.
    pub fn run(&self) {
        self.signal.pending.store(self.workers.len() - 1, Ordering::Release);
        self.signal.generation.fetch_add(1, Ordering::Release);
        self.workers[0].lock().unwrap().compute();
        while self.signal.pending.load(Ordering::Acquire) != 0 {
            spin_loop();
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.signal.shutdown.store(true, Ordering::Relaxed);
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}
