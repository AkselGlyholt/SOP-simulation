//! Træner kørsler fra kommandolinjen og gemmer data undervejs (se report.rs).
//!
//! Ét eksperiment er flere varianter (ændrede indstillinger) x flere seeds. Alle
//! kørslerne er uafhængige og køres parallelt på hver sin CPU-kerne.

use std::io;
use std::path::PathBuf;
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

use crate::agent::DqnConfig;
use crate::evaluation::{Evaluation, ReturnCheck, TEST_SEED, VALIDATION_SEED, evaluate, ray_failure_test};
use crate::network::NeuralNetwork;
use crate::reference;
use crate::report::{RunRecorder, RunResult, RunSettings, VariantResult, fresh_dir, write_experiment_summary};
use crate::trainer::Trainer;

/// En variant: et navn og de indstillinger der ændres for den.
#[derive(Clone, Debug)]
pub struct Variant {
    pub name: String,
    pub changes: Vec<(String, String)>,
}

impl Variant {
    /// Læser "navn" eller "navn:nøgle=værdi,nøgle=værdi".
    ///
    /// # Errors
    /// Hvis en ændring ikke har formen nøgle=værdi.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let (name, changes) = spec.split_once(':').unwrap_or((spec, ""));
        let changes = changes
            .split(',')
            .filter(|c| !c.is_empty())
            .map(|c| c.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())).ok_or(format!("'{c}' er ikke nøgle=værdi")))
            .collect::<Result<_, _>>()?;
        Ok(Self { name: name.to_string(), changes })
    }

    /// # Errors
    /// Hvis en ændring er ukendt eller ugyldig.
    pub fn apply(&self, config: &mut DqnConfig) -> Result<(), String> {
        self.changes.iter().try_for_each(|(k, v)| config.set(k, v))
    }
}

/// Det bedste netværk indtil videre, valgt på valideringstrafikken.
#[derive(Clone)]
pub struct BestCheckpoint {
    pub network: NeuralNetwork,
    pub validation: Evaluation,
}

impl BestCheckpoint {
    /// Gemmer en kopi af netværket, hvis valideringen slår den bedste hidtil:
    /// længst gennemsnitlig distance, ved lighed flest overlevede. Returnerer
    /// true hvis det blev det nye bedste.
    pub fn offer(best: &mut Option<BestCheckpoint>, network: &NeuralNetwork, validation: &Evaluation) -> bool {
        let better = best.as_ref().is_none_or(|b| {
            (validation.mean_distance, validation.survival_rate()) > (b.validation.mean_distance, b.validation.survival_rate())
        });
        if better {
            *best = Some(BestCheckpoint { network: network.clone(), validation: validation.clone() });
        }
        better
    }
}

/// Det endelige resultat af en kørsel: det bedste og det sidste netværk, begge
/// målt på testtrafikken. `train_steps` i hver er checkpointet netværket er fra.
#[derive(Clone, Debug)]
pub struct FinalTest {
    pub best: Evaluation,
    pub last: Evaluation,
}

/// Træner én kørsel til `settings.steps`, validerer ved hvert checkpoint, og
/// tester til sidst både det bedste og det sidste netværk på testtrafikken.
/// Alt optages i `recorder`. `on_checkpoint` kaldes efter hver validering.
///
/// # Errors
/// Hvis data ikke kan skrives.
pub fn train_run(
    config: DqnConfig,
    settings: &RunSettings,
    recorder: &mut RunRecorder,
    mut on_checkpoint: impl FnMut(&Evaluation),
) -> io::Result<FinalTest> {
    let mut trainer = Trainer::new(config, settings.seed);
    let mut best = None;
    recorder.network(&trainer)?;
    recorder.save_weights("initial", &trainer.agent.main_network)?;
    while trainer.agent.train_step_count < settings.steps {
        let before = trainer.agent.train_step_count;
        if let Some(record) = trainer.step() {
            recorder.episode(&record)?;
        }
        let steps = trainer.agent.train_step_count;
        if steps != before && steps.is_multiple_of(settings.eval_every) {
            let validation = checkpoint(&mut trainer, settings);
            BestCheckpoint::offer(&mut best, &trainer.agent.main_network, &validation);
            on_checkpoint(&validation);
            recorder.network(&trainer)?;
            recorder.evaluation(validation)?;
        }
    }

    let actions = trainer.agent.actions.clone();
    let noise = trainer.agent.config.sensor_noise;
    let returns = return_check(&trainer.agent.config);
    let test = |network: &mut NeuralNetwork, train_steps: u64, train_episodes: u64| {
        let mut evaluation = evaluate(network, &actions, TEST_SEED, noise, returns, settings.test_episodes, settings.wall_episodes);
        evaluation.train_steps = train_steps;
        evaluation.train_episodes = train_episodes;
        if settings.failure_episodes > 0 {
            evaluation.ray_failures = Some(ray_failure_test(network, &actions, TEST_SEED, noise, settings.failure_episodes));
        }
        evaluation
    };
    let last = test(&mut trainer.agent.main_network, trainer.agent.train_step_count, trainer.stats.episode);
    recorder.save_weights("last", &trainer.agent.main_network)?;
    let best = match best {
        Some(mut b) => {
            recorder.save_weights("best", &b.network)?;
            test(&mut b.network, b.validation.train_steps, b.validation.train_episodes)
        }
        None => last.clone(),
    };
    let result = FinalTest { best, last };
    recorder.final_test(&result)?;
    Ok(result)
}

/// Validerer agentens nuværende netværk (greedy, ændrer intet).
pub fn checkpoint(trainer: &mut Trainer, settings: &RunSettings) -> Evaluation {
    let agent = &mut trainer.agent;
    let noise = agent.config.sensor_noise;
    let returns = return_check(&agent.config);
    let mut evaluation = evaluate(
        &mut agent.main_network,
        &agent.actions,
        VALIDATION_SEED,
        noise,
        returns,
        settings.eval_episodes,
        settings.wall_episodes,
    );
    evaluation.train_steps = agent.train_step_count;
    evaluation.train_episodes = trainer.stats.episode;
    evaluation
}

/// Q-sammenligningen skal diskontere og skalere ligesom træningen.
fn return_check(config: &DqnConfig) -> ReturnCheck {
    ReturnCheck { gamma: config.gamma, reward_scale: config.reward_scale }
}

/// Kører alle varianter x seeds parallelt og skriver eksperimentets samlede
/// rapport. Hver kørsel bruger én kerne (`threads=1`), medmindre en variant
/// selv sætter `threads`.
///
/// # Errors
/// Hvis en variant er ugyldig, eller data ikke kan skrives.
pub fn run_experiment(
    name: &str,
    base: &DqnConfig,
    variants: &[Variant],
    seeds: &[u32],
    settings: &RunSettings,
) -> Result<PathBuf, String> {
    let dir = fresh_dir(name).map_err(|e| e.to_string())?;
    let mut base = base.clone();
    base.threads = 1;

    // Tjek alle varianter før der trænes, så en tastefejl ikke opdages efter en time.
    let configs: Vec<DqnConfig> = variants
        .iter()
        .map(|v| {
            let mut config = base.clone();
            v.apply(&mut config).map(|()| config).map_err(|e| format!("variant {}: {e}", v.name))
        })
        .collect::<Result<_, _>>()?;

    let jobs: Vec<(usize, u32)> = (0..variants.len()).flat_map(|v| seeds.iter().map(move |&s| (v, s))).collect();
    let total = jobs.len();
    let queue = Mutex::new(jobs);
    let results: Mutex<Vec<(usize, RunResult)>> = Mutex::new(Vec::new());
    let started = Instant::now();
    let workers = thread::available_parallelism().map_or(4, |n| n.get()).min(total).max(1);
    println!("{total} kørsler på {workers} kerner, resultater i {}", dir.display());

    // Sammenligningspunkterne regnes på de kerner træningen ikke bruger.
    let spare_threads = thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(workers).max(2);
    let references = thread::scope(|scope| {
        let references = scope.spawn(|| reference::measure(VALIDATION_SEED, settings.eval_episodes, spare_threads));
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    // Låsen slippes med det samme. I `while let` ville den være
                    // holdt hele kørslen, så kørslerne kom til at køre én ad gangen.
                    let job = queue.lock().unwrap().pop();
                    let Some((v, seed)) = job else { break };
                    let variant = &variants[v];
                    let run_settings = RunSettings { seed, ..settings.clone() };
                    let run_dir = dir.join(&variant.name).join(format!("seed-{seed}"));
                    let title = format!("{name}: {} (seed {seed})", variant.name);
                    let result = RunRecorder::create(run_dir, &title, configs[v].entries(), run_settings.clone())
                        .and_then(|mut recorder| {
                            let final_test = train_run(configs[v].clone(), &run_settings, &mut recorder, |_| {})?;
                            Ok((recorder.evaluations().to_vec(), final_test))
                        });
                    match result {
                        Ok((evaluations, final_test)) => {
                            let mut results = results.lock().unwrap();
                            println!(
                                "[{}/{total}] {} seed {seed}: test bedste (fra {}) overlevede {:.0} %, sidste {:.0} % ({:.0} s)",
                                results.len() + 1,
                                variant.name,
                                final_test.best.train_steps,
                                final_test.best.survival_rate() * 100.0,
                                final_test.last.survival_rate() * 100.0,
                                started.elapsed().as_secs_f64()
                            );
                            results.push((v, RunResult { seed, evaluations, final_test }));
                        }
                        Err(e) => eprintln!("{} seed {seed} fejlede: {e}", variant.name),
                    }
                }
            });
        }
        references.join().expect("sammenligningspunkterne gik ned")
    });

    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|(v, run)| (*v, run.seed));
    let variant_results: Vec<VariantResult> = variants
        .iter()
        .enumerate()
        .map(|(i, v)| VariantResult {
            name: v.name.clone(),
            changes: v.changes.clone(),
            runs: results.iter().filter(|(vi, _)| *vi == i).map(|(_, run)| run.clone()).collect(),
        })
        .collect();
    write_experiment_summary(&dir, name, &base.entries(), settings, seeds, &variant_results, &references).map_err(|e| e.to_string())?;
    Ok(dir)
}

/// Til `train`: én kørsel i sin egen mappe med status på skærmen.
///
/// # Errors
/// Hvis data ikke kan skrives.
pub fn run_single(name: &str, config: DqnConfig, settings: &RunSettings) -> io::Result<PathBuf> {
    let dir = fresh_dir(name)?;
    let mut recorder = RunRecorder::create(dir.clone(), name, config.entries(), settings.clone())?;
    let started = Instant::now();
    println!("Træner {} skridt, resultater i {}", settings.steps, dir.display());
    let final_test = train_run(config, settings, &mut recorder, |e| {
        println!(
            "{:>9} skridt | distance {:>5.0} | overlevede {:>3.0} % | stod stille {:>3.0} % | vægtest {:>3.0} % | {:.0} s",
            e.train_steps,
            e.mean_distance,
            e.survival_rate() * 100.0,
            e.stood_still_rate() * 100.0,
            e.wall_survival_rate() * 100.0,
            started.elapsed().as_secs_f64()
        );
    })?;
    for (label, e) in [("bedste", &final_test.best), ("sidste", &final_test.last)] {
        println!(
            "Test, {label} checkpoint ({} skridt): distance {:.0} | overlevede {:.0} % | stod stille {:.0} % | vægtest {:.0} %",
            e.train_steps,
            e.mean_distance,
            e.survival_rate() * 100.0,
            e.stood_still_rate() * 100.0,
            e.wall_survival_rate() * 100.0
        );
    }
    Ok(dir)
}
