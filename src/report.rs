//! Gemmer data og fund fra træningen i `results/` (ignoreres af git).
//!
//! Én kørsel (`RunRecorder`) giver:
//! - `episodes.csv`: én række pr. trænings-episode
//! - `evaluations.csv`: én række pr. checkpoint, målt på valideringstrafik
//! - `final-test.csv`: det bedste og det sidste netværk målt på testtrafik
//! - `network.csv`: læringsrate, epsilon og hvert lags vægte ved hvert checkpoint
//! - `weights-<initial|best|last>.csv`: alle vægte og bias i netværket
//! - `summary.md`: opsætning, resultater, forløb og automatiske observationer
//! - `charts/*.svg`: diagrammer til rapporten
//!
//! Et eksperiment (flere varianter x seeds) får desuden en samlet `summary.md`,
//! `summary.csv` med alle checkpoints fra alle kørsler, og sammenlignende
//! diagrammer (`write_experiment_summary`).

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::chart::{Format, LineChart, ReferenceLine, Series, format_value};
use crate::evaluation::{Evaluation, RayFailures, STOOD_STILL_DISTANCE, WALL_PASSED_DISTANCE};
use crate::experiment::FinalTest;
use crate::network::NeuralNetwork;
use crate::reference::Reference;
use crate::trainer::{EpisodeRecord, Trainer};
use crate::world::Outcome;

/// Hvor længe og hvordan én kørsel trænes og måles.
#[derive(Clone, Debug)]
pub struct RunSettings {
    pub steps: u64,
    pub seed: u32,
    /// Validér hvert så mange træningsskridt.
    pub eval_every: u64,
    /// Valideringsepisoder pr. checkpoint.
    pub eval_episodes: usize,
    /// Episoder i den endelige test på testtrafikken.
    pub test_episodes: usize,
    pub wall_episodes: usize,
    /// Episoder pr. stråle i den endelige test af døde stråler (0 = spring over).
    pub failure_episodes: usize,
}

impl Default for RunSettings {
    fn default() -> Self {
        Self {
            steps: 2_400_000,
            seed: crate::trainer::DEFAULT_SEED,
            eval_every: 100_000,
            eval_episodes: 50,
            test_episodes: 100,
            wall_episodes: 30,
            failure_episodes: 30,
        }
    }
}

/// Mappen alle resultater gemmes i: `results/` i projektet.
#[must_use]
pub fn results_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("results")
}

/// En ny mappe under `results/` med navnet, eller navnet med -2, -3 ... hvis
/// den allerede findes. Eksisterende resultater overskrives aldrig.
///
/// # Errors
/// Hvis mappen ikke kan oprettes.
pub fn fresh_dir(name: &str) -> io::Result<PathBuf> {
    let base = results_dir();
    let mut dir = base.join(name);
    let mut n = 2;
    while dir.exists() {
        dir = base.join(format!("{name}-{n}"));
        n += 1;
    }
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Optager én kørsel løbende, så data ikke går tabt hvis den stoppes undervejs:
/// CSV-filerne skrives række for række, og summary.md og diagrammerne skrives
/// forfra ved hvert checkpoint.
pub struct RunRecorder {
    pub dir: PathBuf,
    title: String,
    config: Vec<(&'static str, String)>,
    settings: RunSettings,
    started: String,
    commit: String,
    episodes_csv: BufWriter<File>,
    evaluations_csv: BufWriter<File>,
    evaluations: Vec<Evaluation>,
    final_test: Option<FinalTest>,
    /// (træningsskridt, distance) for hver episode, til træningsdiagrammet.
    episode_distances: Vec<(f64, f64)>,
    /// (træningsskridt, tab) for hver episode med træning.
    episode_losses: Vec<(f64, f64)>,
    /// (træningsskridt, epsilon) for hver episode.
    episode_epsilons: Vec<(f64, f64)>,
    network_csv: BufWriter<File>,
    /// Netværket ved sidste `network()`, til at måle hvor langt vægtene flytter sig.
    previous_network: Option<NeuralNetwork>,
    network_points: Vec<NetworkPoint>,
}

/// Netværkets tilstand ved et checkpoint (en række i network.csv).
struct NetworkPoint {
    train_steps: u64,
    /// Længden af hvert lags parametre.
    norms: Vec<f64>,
    /// Hvor langt hvert lag har flyttet sig siden forrige checkpoint (tom ved det første).
    changes: Vec<f64>,
}

impl RunRecorder {
    /// # Errors
    /// Hvis filerne ikke kan oprettes.
    pub fn create(dir: PathBuf, title: &str, config: Vec<(&'static str, String)>, settings: RunSettings) -> io::Result<Self> {
        fs::create_dir_all(dir.join("charts"))?;
        let mut episodes_csv = BufWriter::new(File::create(dir.join("episodes.csv"))?);
        writeln!(episodes_csv, "episode,train_steps,reward,distance,frames,outcome,epsilon,mean_loss")?;
        let mut evaluations_csv = BufWriter::new(File::create(dir.join("evaluations.csv"))?);
        writeln!(evaluations_csv, "{}", EVALUATION_HEADER)?;
        let network_csv = BufWriter::new(File::create(dir.join("network.csv"))?);
        Ok(Self {
            dir,
            title: title.to_string(),
            config,
            settings,
            started: timestamp(),
            commit: git_commit(),
            episodes_csv,
            evaluations_csv,
            evaluations: Vec::new(),
            final_test: None,
            episode_distances: Vec::new(),
            episode_losses: Vec::new(),
            episode_epsilons: Vec::new(),
            network_csv,
            previous_network: None,
            network_points: Vec::new(),
        })
    }

    /// # Errors
    /// Hvis filen ikke kan skrives.
    pub fn episode(&mut self, record: &EpisodeRecord) -> io::Result<()> {
        writeln!(
            self.episodes_csv,
            "{},{},{:.3},{:.1},{},{},{:.5},{}",
            record.episode,
            record.train_steps,
            record.reward,
            record.distance,
            record.frames,
            record.outcome.name(),
            record.epsilon,
            record.mean_loss.map_or(String::new(), |l| format!("{l:.6}")),
        )?;
        let steps = record.train_steps as f64;
        self.episode_distances.push((steps, record.distance));
        self.episode_epsilons.push((steps, record.epsilon));
        if let Some(loss) = record.mean_loss {
            self.episode_losses.push((steps, loss));
        }
        Ok(())
    }

    /// Gemmer læringsrate, epsilon og hvert lags vægte, som de er nu. Kaldes
    /// før træningen (skridt 0) og ved hvert checkpoint, før `evaluation()`.
    ///
    /// # Errors
    /// Hvis filen ikke kan skrives.
    pub fn network(&mut self, trainer: &Trainer) -> io::Result<()> {
        let agent = &trainer.agent;
        let network = &agent.main_network;
        let layers = network.levels.len();
        if self.previous_network.is_none() {
            let columns = |kind: &str| (1..=layers).map(|l| format!("layer{l}_{kind}")).collect::<Vec<_>>().join(",");
            writeln!(self.network_csv, "train_steps,learning_rate,epsilon,{},{}", columns("norm"), columns("change"))?;
        }
        let point = NetworkPoint {
            train_steps: agent.train_step_count,
            norms: network.layer_norms(None),
            changes: self.previous_network.as_ref().map_or(Vec::new(), |previous| network.layer_norms(Some(previous))),
        };
        let cells = |values: &[f64]| (0..layers).map(|l| values.get(l).map_or(String::new(), |v| format!("{v:.5}"))).collect::<Vec<_>>().join(",");
        writeln!(
            self.network_csv,
            "{},{:.8},{:.5},{},{}",
            point.train_steps,
            agent.config.learning_rate_at(agent.train_step_count),
            agent.epsilon,
            cells(&point.norms),
            cells(&point.changes)
        )?;
        self.network_csv.flush()?;
        self.network_points.push(point);
        self.previous_network = Some(network.clone());
        Ok(())
    }

    /// Skriver alle netværkets vægte og bias til `weights-<label>.csv`: én
    /// række pr. parameter. `input` er neuronen i laget før, eller "bias".
    ///
    /// # Errors
    /// Hvis filen ikke kan skrives.
    pub fn save_weights(&self, label: &str, network: &NeuralNetwork) -> io::Result<()> {
        let mut csv = BufWriter::new(File::create(self.dir.join(format!("weights-{label}.csv")))?);
        writeln!(csv, "layer,neuron,input,value")?;
        for (l, level) in network.levels.iter().enumerate() {
            for j in 0..level.output_count {
                for i in 0..level.input_count {
                    writeln!(csv, "{},{j},{i},{}", l + 1, level.weights[j * level.input_count + i])?;
                }
                writeln!(csv, "{},{j},bias,{}", l + 1, level.biases[j])?;
            }
        }
        csv.flush()
    }

    /// Gemmer et checkpoint og skriver summary.md og diagrammerne forfra.
    ///
    /// # Errors
    /// Hvis filerne ikke kan skrives.
    pub fn evaluation(&mut self, evaluation: Evaluation) -> io::Result<()> {
        writeln!(self.evaluations_csv, "{}", evaluation_row(&evaluation))?;
        self.evaluations.push(evaluation);
        self.episodes_csv.flush()?;
        self.evaluations_csv.flush()?;
        self.write_summary()?;
        self.write_charts()
    }

    /// Gemmer den endelige test og skriver summary.md forfra.
    ///
    /// # Errors
    /// Hvis filerne ikke kan skrives.
    pub fn final_test(&mut self, result: &FinalTest) -> io::Result<()> {
        let mut csv = BufWriter::new(File::create(self.dir.join("final-test.csv"))?);
        writeln!(csv, "checkpoint,{EVALUATION_HEADER}")?;
        writeln!(csv, "best,{}", evaluation_row(&result.best))?;
        writeln!(csv, "last,{}", evaluation_row(&result.last))?;
        csv.flush()?;
        self.final_test = Some(result.clone());
        self.write_summary()
    }

    #[must_use]
    pub fn evaluations(&self) -> &[Evaluation] {
        &self.evaluations
    }

    fn write_charts(&self) -> io::Result<()> {
        let at = |f: fn(&Evaluation) -> f64| self.evaluations.iter().map(|e| (e.train_steps as f64, f(e))).collect();
        let named = |series: Vec<(&str, Vec<(f64, f64)>)>| -> Vec<Series> {
            series.into_iter().map(|(name, points)| Series { name: name.to_string(), points, band: Vec::new() }).collect()
        };
        let charts = self.dir.join("charts");
        let write = |file: &str, chart: LineChart| fs::write(charts.join(format!("{file}.svg")), chart.to_svg());

        write(
            "validation-distance",
            chart(RUN_CHARTS[0].1, Format::Number, None, &named(vec![("Gns. distance", at(|e| e.mean_distance))])),
        )?;
        write("validation-outcomes", chart(RUN_CHARTS[1].1, Format::Percent, Some((0.0, 1.0)), &outcome_series(&self.evaluations)))?;
        let q = named(vec![("Netværkets skøn (max Q)", at(|e| e.mean_q)), ("Faktisk belønning", at(|e| e.mean_return))]);
        let ceiling = q_ceiling(self.evaluations.last());
        write("q-values", LineChart { references: &ceiling, ..chart(RUN_CHARTS[2].1, Format::Number, Some(zoomed_range(&q, &ceiling)), &q) })?;
        write(
            "cars-passed",
            chart(RUN_CHARTS[3].1, Format::Number, None, &named(vec![("Overhalede biler", at(|e| e.mean_cars_passed))])),
        )?;
        write(
            "wall-test",
            chart(
                RUN_CHARTS[4].1,
                Format::Percent,
                Some((0.0, 1.0)),
                &named(vec![("Overlevede", at(Evaluation::wall_survival_rate)), ("Fulgte efter og kom forbi", at(Evaluation::wall_passed_rate))]),
            ),
        )?;
        write(
            "training-distance",
            chart(RUN_CHARTS[5].1, Format::Number, None, &named(vec![("Distance", rolling_mean(&self.episode_distances, 100))])),
        )?;
        write("training-loss", chart(RUN_CHARTS[6].1, Format::Number, None, &named(vec![("Tab", rolling_mean(&self.episode_losses, 100))])))?;
        write(
            "epsilon",
            chart(RUN_CHARTS[7].1, Format::Number, Some((0.0, 1.0)), &named(vec![("Epsilon", rolling_mean(&self.episode_epsilons, 1))])),
        )?;

        // Vægtene: ét lag pr. serie, navngivet efter lagets form.
        if let Some(network) = &self.previous_network {
            let layer_names: Vec<String> =
                network.levels.iter().enumerate().map(|(l, level)| format!("Lag {} ({}→{})", l + 1, level.input_count, level.output_count)).collect();
            let per_layer = |value: &dyn Fn(&NetworkPoint, usize) -> Option<f64>| -> Vec<Series> {
                layer_names
                    .iter()
                    .enumerate()
                    .map(|(l, name)| Series {
                        name: name.clone(),
                        points: self.network_points.iter().filter_map(|p| value(p, l).map(|v| (p.train_steps as f64, v))).collect(),
                        band: Vec::new(),
                    })
                    .collect()
            };
            // Ændringen siden forrige checkpoint i forhold til lagets størrelse dengang.
            let change = per_layer(&|p, l| {
                let i = self.network_points.iter().position(|q| q.train_steps == p.train_steps)?;
                let previous = self.network_points.get(i.checked_sub(1)?)?;
                Some(p.changes.get(l)? / previous.norms[l].max(f64::EPSILON))
            });
            write("weight-change", chart(RUN_CHARTS[8].1, Format::Percent, None, &change))?;
            write("weight-norm", chart(RUN_CHARTS[9].1, Format::Number, None, &per_layer(&|p, l| p.norms.get(l).copied())))?;
        }
        Ok(())
    }

    fn write_summary(&self) -> io::Result<()> {
        let s = &self.settings;
        let mut md = String::new();
        let _ = writeln!(md, "# {}\n", self.title);
        let _ = writeln!(
            md,
            "Startet {}, commit `{}`. Seed {}, {}, validering hvert {}. skridt med {} episoder og {} i vægtesten.\n",
            self.started,
            self.commit,
            s.seed,
            if s.steps == u64::MAX { "ingen grænse for antal træningsskridt".to_string() } else { format!("{} træningsskridt planlagt", format_value(s.steps as f64, Format::Number)) },
            format_value(s.eval_every as f64, Format::Number),
            s.eval_episodes,
            s.wall_episodes
        );

        let _ = writeln!(md, "## Indstillinger\n\n| Indstilling | Værdi |\n|---|---|");
        for (key, value) in &self.config {
            let _ = writeln!(md, "| `{key}` | {value} |");
        }

        if let Some(result) = &self.final_test {
            let _ = writeln!(md, "\n## Endeligt resultat på testtrafik\n");
            let _ = writeln!(
                md,
                "Det bedste checkpoint er valgt på valideringen og derefter, ligesom det sidste, kørt på {} nye episoder testtrafik, som hverken træning eller validering har brugt. Så er tallene ikke pyntet af valget.\n",
                result.best.episodes
            );
            md.push_str(&final_test_table(&[("Bedste checkpoint", &result.best), ("Sidste checkpoint", &result.last)]));
            if let (Some(best), Some(last)) = (&result.best.ray_failures, &result.last.ray_failures) {
                let _ = writeln!(md, "\n### Én død stråle\n");
                let _ = writeln!(md, "{}\n", ray_failure_intro(best.episodes));
                let _ = writeln!(md, "| Død stråle | Bedste checkpoint | Sidste checkpoint |\n|---|---:|---:|");
                md.push_str(&ray_failure_rows(&[best, last]));
            }
        }

        if let Some(last) = self.evaluations.last() {
            let _ = writeln!(md, "\n## Validering ved sidste checkpoint ({} skridt)\n", format_value(last.train_steps as f64, Format::Number));
            let n = last.episodes;
            let _ = writeln!(md, "- Gennemsnitlig distance: {}", format_value(last.mean_distance, Format::Number));
            let _ = writeln!(md, "- Overlevede: {}/{n} ({})", last.count(Outcome::Timeout), format_value(last.survival_rate(), Format::Percent));
            let _ = writeln!(md, "- Stod stille: {}/{n}", last.stood_still);
            let _ = writeln!(
                md,
                "- Crash: {} i kanten, {} forfra, {} fra siden, {} bagfra",
                last.count(Outcome::Border),
                last.count(Outcome::Front),
                last.count(Outcome::Side),
                last.count(Outcome::Rear)
            );
            let _ = writeln!(md, "- Overhalede biler pr. episode: {}", format_value(last.mean_cars_passed, Format::Number));
            let _ = writeln!(md, "- Gennemsnitsfart: {} (max 3)", format_value(last.mean_speed, Format::Number));
            let _ = writeln!(
                md,
                "- Vægtesten: overlevede {}/{w}, fulgte efter og kom forbi {}/{w}",
                last.wall_survived,
                last.wall_passed,
                w = last.wall_episodes
            );
        }

        let _ = writeln!(md, "\n## Forløb (validering)\n");
        let _ = writeln!(md, "| Skridt | Episoder | Gns. distance | Overlevede | Stod stille | Kant | Forfra | Side | Bagfra | Vægtest |");
        let _ = writeln!(md, "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        for e in &self.evaluations {
            let _ = writeln!(
                md,
                "| {} | {} | {} | {}/{} | {} | {} | {} | {} | {} | {}/{} |",
                format_value(e.train_steps as f64, Format::Number),
                format_value(e.train_episodes as f64, Format::Number),
                format_value(e.mean_distance, Format::Number),
                e.count(Outcome::Timeout),
                e.episodes,
                e.stood_still,
                e.count(Outcome::Border),
                e.count(Outcome::Front),
                e.count(Outcome::Side),
                e.count(Outcome::Rear),
                e.wall_survived,
                e.wall_episodes
            );
        }

        let observations = run_observations(&self.evaluations);
        if !observations.is_empty() {
            let _ = writeln!(md, "\n## Observationer\n");
            for line in observations {
                let _ = writeln!(md, "- {line}");
            }
        }

        let _ = writeln!(md, "\n## Diagrammer\n");
        for (file, caption) in RUN_CHARTS {
            let _ = writeln!(md, "![{caption}](charts/{file}.svg)\n");
        }
        md.push_str(&raw_data_notes(true));
        fs::write(self.dir.join("summary.md"), md)
    }
}

/// Diagrammerne for én kørsel: filnavn (uden .svg) og titel, i rapportens rækkefølge.
const RUN_CHARTS: [(&str, &str); 10] = [
    ("validation-distance", "Gennemsnitlig distance i valideringen"),
    ("validation-outcomes", "Udfald i valideringen"),
    ("q-values", "Q-skøn og faktisk diskonteret belønning i valideringen"),
    ("cars-passed", "Overhalede biler pr. valideringsepisode"),
    ("wall-test", "Vægtesten: tre biler side om side"),
    ("training-distance", "Distance under træning (gennemsnit af 100 episoder)"),
    ("training-loss", "Tab under træning (gennemsnit af 100 episoder)"),
    ("epsilon", "Epsilon: sandsynlighed for en tilfældig handling"),
    ("weight-change", "Vægtændring pr. lag siden forrige checkpoint"),
    ("weight-norm", "Vægtenes samlede størrelse pr. lag"),
];

/// Den stiplede linje i Q-diagrammerne: den største mulige diskonterede belønning.
fn q_ceiling(evaluation: Option<&Evaluation>) -> Vec<ReferenceLine> {
    evaluation.map_or(Vec::new(), |e| vec![ReferenceLine { name: "Fuld fart hele tiden (teoretisk maksimum)".to_string(), y: e.return_ceiling }])
}

/// Et y-område der kun dækker data og sammenligningslinjer, afrundet til
/// tiendedele, så små forskelle kan ses. Til diagrammer hvor 0 ikke er interessant.
fn zoomed_range(series: &[Series], references: &[ReferenceLine]) -> (f64, f64) {
    let values = series
        .iter()
        .flat_map(|s| s.points.iter().map(|p| p.1).chain(s.band.iter().flat_map(|b| [b.1, b.2])))
        .chain(references.iter().map(|r| r.y))
        .filter(|v| v.is_finite());
    let (low, high) = values.fold((f64::MAX, f64::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
    if low > high {
        return (0.0, 1.0);
    }
    ((low * 10.0).floor() / 10.0, ((high * 10.0).ceil() / 10.0).max((low * 10.0).floor() / 10.0 + 0.1))
}

/// De fem udfald, der tilsammen er 100 % af episoderne, som serier over checkpoints.
fn outcome_series(evaluations: &[Evaluation]) -> Vec<Series> {
    let at = |f: fn(&Evaluation) -> f64| evaluations.iter().map(|e| (e.train_steps as f64, f(e))).collect();
    [
        ("Overlevede", at(Evaluation::survival_rate)),
        ("Crash forfra", at(|e| e.rate(Outcome::Front))),
        ("Crash fra siden", at(|e| e.rate(Outcome::Side))),
        ("Crash bagfra", at(|e| e.rate(Outcome::Rear))),
        ("Crash i kanten", at(|e| e.rate(Outcome::Border))),
    ]
    .into_iter()
    .map(|(name, points)| Series { name: name.to_string(), points, band: Vec::new() })
    .collect()
}

/// Én kørsel i et eksperiment.
#[derive(Clone)]
pub struct RunResult {
    pub seed: u32,
    /// Validering ved hvert checkpoint.
    pub evaluations: Vec<Evaluation>,
    pub final_test: FinalTest,
}

/// Én variant i et eksperiment: navn, ændringer i forhold til fælles
/// indstillinger, og én kørsel pr. seed.
pub struct VariantResult {
    pub name: String,
    pub changes: Vec<(String, String)>,
    pub runs: Vec<RunResult>,
}

/// Skriver eksperimentets samlede summary.md, summary.csv og diagrammer.
/// Den første variant regnes som udgangspunktet de andre sammenlignes med.
///
/// # Errors
/// Hvis filerne ikke kan skrives.
pub fn write_experiment_summary(
    dir: &Path,
    name: &str,
    base_config: &[(&'static str, String)],
    settings: &RunSettings,
    seeds: &[u32],
    variants: &[VariantResult],
    references: &[Reference],
) -> io::Result<()> {
    // Alle checkpoints fra alle kørsler i én fil (langt format), nem at lave
    // diagrammer af i fx Excel.
    let mut csv = BufWriter::new(File::create(dir.join("summary.csv"))?);
    writeln!(csv, "variant,seed,{EVALUATION_HEADER}")?;
    for variant in variants {
        for run in &variant.runs {
            for e in &run.evaluations {
                writeln!(csv, "{},{},{}", variant.name, run.seed, evaluation_row(e))?;
            }
        }
    }
    csv.flush()?;

    let mut csv = BufWriter::new(File::create(dir.join("final-test.csv"))?);
    writeln!(csv, "variant,seed,checkpoint,{EVALUATION_HEADER}")?;
    for variant in variants {
        for run in &variant.runs {
            writeln!(csv, "{},{},best,{}", variant.name, run.seed, evaluation_row(&run.final_test.best))?;
            writeln!(csv, "{},{},last,{}", variant.name, run.seed, evaluation_row(&run.final_test.last))?;
        }
    }
    csv.flush()?;

    let mut csv = BufWriter::new(File::create(dir.join("ray-failures.csv"))?);
    writeln!(csv, "variant,seed,checkpoint,dead_ray,angle_degrees,episodes,survived,survival_rate")?;
    for variant in variants {
        for run in &variant.runs {
            for (checkpoint, test) in [("best", &run.final_test.best), ("last", &run.final_test.last)] {
                let Some(f) = &test.ray_failures else { continue };
                let prefix = format!("{},{},{checkpoint}", variant.name, run.seed);
                writeln!(csv, "{prefix},none,,{},{},{:.4}", f.episodes, f.healthy_survived, f.healthy_rate())?;
                for (i, (angle, survived)) in f.rays.iter().enumerate() {
                    writeln!(csv, "{prefix},{i},{angle:.1},{},{survived},{:.4}", f.episodes, f.rate(i))?;
                }
            }
        }
    }
    csv.flush()?;

    let mut csv = BufWriter::new(File::create(dir.join("references.csv"))?);
    writeln!(csv, "driver,episodes,survival_rate,mean_distance")?;
    for r in references {
        writeln!(csv, "{},{},{:.4},{:.1}", r.name, settings.eval_episodes, r.survival_rate, r.mean_distance)?;
    }
    csv.flush()?;

    let mut md = String::new();
    let _ = writeln!(md, "# Eksperiment: {name}\n");
    let _ = writeln!(
        md,
        "Kørt {}, commit `{}`. {} varianter x {} seeds ({}), {} træningsskridt pr. kørsel, validering hvert {}. skridt med {} episoder og {} i vægtesten. Det bedste checkpoint vælges på valideringen, og til sidst køres både det bedste og det sidste netværk på {} episoder testtrafik, som hverken træning eller validering har brugt. Alle kørsler valideres og testes på den samme trafik.\n",
        timestamp(),
        git_commit(),
        variants.len(),
        seeds.len(),
        seeds.iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
        format_value(settings.steps as f64, Format::Number),
        format_value(settings.eval_every as f64, Format::Number),
        settings.eval_episodes,
        settings.wall_episodes,
        settings.test_episodes
    );

    let _ = writeln!(md, "## Varianter\n\n| Variant | Ændringer i forhold til fælles indstillinger |\n|---|---|");
    for variant in variants {
        let changes = if variant.changes.is_empty() {
            "ingen (udgangspunkt)".to_string()
        } else {
            variant.changes.iter().map(|(k, v)| format!("`{k}={v}`")).collect::<Vec<_>>().join(", ")
        };
        let _ = writeln!(md, "| {} | {changes} |", variant.name);
    }

    for (heading, pick) in [
        ("Endeligt resultat: bedste checkpoint på testtrafik", (|r: &RunResult| &r.final_test.best) as fn(&RunResult) -> &Evaluation),
        ("Endeligt resultat: sidste checkpoint på testtrafik", |r: &RunResult| &r.final_test.last),
    ] {
        let _ = writeln!(md, "\n## {heading}\n");
        let _ = writeln!(md, "Gennemsnit over seeds ± standardafvigelse, med laveste og højeste seed i parentes.\n");
        let _ = writeln!(md, "| Variant | Gns. distance | Overlevede | Stod stille | Crash forfra | Crash fra siden | Crash bagfra | Crash i kanten | Vægtest overlevede | Én død stråle (gns.) |");
        let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        for variant in variants {
            let tests: Vec<&Evaluation> = variant.runs.iter().map(pick).collect();
            let cell = |f: &dyn Fn(&Evaluation) -> f64, format: Format| spread_cell(&tests.iter().map(|e| f(e)).collect::<Vec<_>>(), format);
            let dead_ray: Vec<f64> = tests.iter().filter_map(|e| e.ray_failures.as_ref()).map(RayFailures::mean_rate).collect();
            let _ = writeln!(
                md,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                variant.name,
                cell(&|e| e.mean_distance, Format::Number),
                cell(&Evaluation::survival_rate, Format::Percent),
                cell(&Evaluation::stood_still_rate, Format::Percent),
                cell(&|e| e.rate(Outcome::Front), Format::Percent),
                cell(&|e| e.rate(Outcome::Side), Format::Percent),
                cell(&|e| e.rate(Outcome::Rear), Format::Percent),
                cell(&|e| e.rate(Outcome::Border), Format::Percent),
                cell(&Evaluation::wall_survival_rate, Format::Percent),
                spread_cell(&dead_ray, Format::Percent),
            );
        }
    }

    fs::create_dir_all(dir.join("charts"))?;
    md.push_str(&ray_failure_section(dir, variants)?);

    if !references.is_empty() {
        let _ = writeln!(md, "\n## Sammenligningspunkter\n");
        let _ = writeln!(
            md,
            "To bilister der ikke lærer noget, kørt på de samme {} valideringsepisoder som netværket måles på undervejs. Den blinde bil viser hvor langt man kommer uden at reagere på noget. Planlæggeren kender alle bilers præcise position og fart og prøver sine handlinger af i en kopi af simulationen, så den viser hvad der er muligt i trafikken. De er tegnet som stiplede linjer i diagrammerne over distance og overlevelse.\n",
            settings.eval_episodes
        );
        let _ = writeln!(md, "| Bilist | Gns. distance | Overlevede |\n|---|---:|---:|");
        for r in references {
            let _ = writeln!(md, "| {} | {} | {} |", r.name, format_value(r.mean_distance, Format::Number), format_value(r.survival_rate, Format::Percent));
        }
    }

    let _ = writeln!(md, "\n## Overlevede på testtrafik pr. seed (bedste / sidste checkpoint)\n");
    let _ = writeln!(md, "| Variant | {} |", seeds.iter().map(|s| format!("Seed {s}")).collect::<Vec<_>>().join(" | "));
    let _ = writeln!(md, "|---|{}", "---:|".repeat(seeds.len()));
    for variant in variants {
        let cells: Vec<String> = seeds
            .iter()
            .map(|seed| {
                variant.runs.iter().find(|r| r.seed == *seed).map_or("-".to_string(), |r| {
                    format!(
                        "{} / {}",
                        format_value(r.final_test.best.survival_rate(), Format::Percent),
                        format_value(r.final_test.last.survival_rate(), Format::Percent)
                    )
                })
            })
            .collect();
        let _ = writeln!(md, "| {} | {} |", variant.name, cells.join(" | "));
    }

    let observations = experiment_observations(variants);
    if !observations.is_empty() {
        let _ = writeln!(md, "\n## Observationer\n");
        for line in observations {
            let _ = writeln!(md, "- {line}");
        }
    }

    let _ = writeln!(md, "\n## Fælles indstillinger\n\n| Indstilling | Værdi |\n|---|---|");
    for (key, value) in base_config {
        let _ = writeln!(md, "| `{key}` | {value} |");
    }

    let _ = writeln!(md, "\n## Diagrammer (validering undervejs)\n\nLinjen er gennemsnittet over seeds, det lyse bånd går fra laveste til højeste seed.\n");
    let metrics: [ExperimentChart; 6] = [
        ("validation-distance", "Gennemsnitlig distance i valideringen", Format::Number, None, |e| e.mean_distance, Some(|r| r.mean_distance)),
        ("validation-survival", "Andel valideringsepisoder uden crash", Format::Percent, Some((0.0, 1.0)), Evaluation::survival_rate, Some(|r| r.survival_rate)),
        ("validation-stood-still", "Andel valideringsepisoder hvor bilen stod stille", Format::Percent, Some((0.0, 1.0)), Evaluation::stood_still_rate, None),
        ("validation-front-crash", "Andel valideringsepisoder med crash forfra", Format::Percent, Some((0.0, 1.0)), |e| e.rate(Outcome::Front), None),
        ("wall-survival", "Vægtesten: andel overlevede", Format::Percent, Some((0.0, 1.0)), Evaluation::wall_survival_rate, None),
        ("validation-cars-passed", "Overhalede biler pr. valideringsepisode", Format::Number, None, |e| e.mean_cars_passed, None),
    ];
    for (file, title, format, range, metric, reference) in metrics {
        let series: Vec<Series> = variants.iter().map(|v| across_seeds(v, metric)).collect();
        let lines: Vec<ReferenceLine> =
            reference.map_or(Vec::new(), |value| references.iter().map(|r| ReferenceLine { name: r.name.to_string(), y: value(r) }).collect());
        let svg = LineChart { references: &lines, ..chart(title, format, range, &series) }.to_svg();
        fs::write(dir.join("charts").join(format!("{file}.svg")), svg)?;
        let _ = writeln!(md, "![{title}](charts/{file}.svg)\n");
    }

    // Pr. variant: alle fem udfald og Q-skønnet mod den faktiske belønning,
    // hver som gennemsnit over seeds med bånd fra laveste til højeste seed.
    for variant in variants {
        let renamed = |name: &str, metric: fn(&Evaluation) -> f64| Series { name: name.to_string(), ..across_seeds(variant, metric) };
        // Kun overlevelsen får bånd: fem overlappende bånd kan ikke læses.
        let without_band = |series: Series| Series { band: Vec::new(), ..series };
        let outcomes = [
            renamed("Overlevede", Evaluation::survival_rate),
            without_band(renamed("Crash forfra", |e| e.rate(Outcome::Front))),
            without_band(renamed("Crash fra siden", |e| e.rate(Outcome::Side))),
            without_band(renamed("Crash bagfra", |e| e.rate(Outcome::Rear))),
            without_band(renamed("Crash i kanten", |e| e.rate(Outcome::Border))),
        ];
        let q = [renamed("Netværkets skøn (max Q)", |e| e.mean_q), renamed("Faktisk belønning", |e| e.mean_return)];
        let ceiling = q_ceiling(variant.runs.first().and_then(|r| r.evaluations.last()));
        for (file, title, format, range, series, references) in [
            (format!("outcomes-{}", variant.name), format!("Udfald i valideringen: {}", variant.name), Format::Percent, (0.0, 1.0), &outcomes[..], &[][..]),
            (format!("q-values-{}", variant.name), format!("Q-skøn og faktisk belønning: {}", variant.name), Format::Number, zoomed_range(&q, &ceiling), &q[..], &ceiling[..]),
        ] {
            let svg = LineChart { references, ..chart(&title, format, Some(range), series) }.to_svg();
            fs::write(dir.join("charts").join(format!("{file}.svg")), svg)?;
            let _ = writeln!(md, "![{title}](charts/{file}.svg)\n");
        }
    }
    md.push_str(&raw_data_notes(false));
    fs::write(dir.join("summary.md"), md)
}

/// Et sammenlignende diagram: filnavn, titel, akseformat, fast y-område, målet,
/// og hvad sammenligningspunkterne (hvis de skal med) har af samme mål.
type ExperimentChart = (&'static str, &'static str, Format, Option<(f64, f64)>, fn(&Evaluation) -> f64, Option<fn(&Reference) -> f64>);

/// Afsnittet om døde stråler i eksperimentets rapport, og dets diagram. Tom
/// hvis ingen kørsler har målt det.
fn ray_failure_section(dir: &Path, variants: &[VariantResult]) -> io::Result<String> {
    // Bedste checkpoint fra hver kørsel, pr. variant.
    let measured: Vec<(&str, Vec<&RayFailures>)> = variants
        .iter()
        .map(|v| (v.name.as_str(), v.runs.iter().filter_map(|r| r.final_test.best.ray_failures.as_ref()).collect::<Vec<_>>()))
        .filter(|(_, runs)| !runs.is_empty())
        .collect();
    let Some(first) = measured.first().and_then(|(_, runs)| runs.first()) else { return Ok(String::new()) };

    let mut md = String::new();
    let _ = writeln!(md, "\n## Sensorfejl: én død stråle\n");
    let _ = writeln!(md, "{} Bedste checkpoint, gennemsnit over seeds.\n", ray_failure_intro(first.episodes));
    let _ = writeln!(md, "| Død stråle | {} |", measured.iter().map(|(name, _)| *name).collect::<Vec<_>>().join(" | "));
    let _ = writeln!(md, "|---|{}", "---:|".repeat(measured.len()));
    let row = |label: &str, value: &dyn Fn(&RayFailures) -> f64| {
        let cells: Vec<String> =
            measured.iter().map(|(_, runs)| format_value(mean(&runs.iter().map(|f| value(f)).collect::<Vec<_>>()), Format::Percent)).collect();
        format!("| {label} | {} |\n", cells.join(" | "))
    };
    md.push_str(&row("Ingen død (samme episoder)", &RayFailures::healthy_rate));
    for (i, (angle, _)) in first.rays.iter().enumerate() {
        md.push_str(&row(&ray_label(*angle), &|f| f.rate(i)));
    }
    md.push_str(&row("Gennemsnit over stråler", &RayFailures::mean_rate));

    // Én linje pr. variant hen over strålernes retning, med min-max over seeds som bånd.
    let series: Vec<Series> = measured
        .iter()
        .map(|(name, runs)| {
            let mut points = Vec::new();
            let mut band = Vec::new();
            for (i, (angle, _)) in first.rays.iter().enumerate() {
                let rates: Vec<f64> = runs.iter().map(|f| f.rate(i)).collect();
                points.push((*angle, mean(&rates)));
                band.push((*angle, rates.iter().copied().fold(f64::MAX, f64::min), rates.iter().copied().fold(f64::MIN, f64::max)));
            }
            Series { name: (*name).to_string(), points, band: if runs.len() > 1 { band } else { Vec::new() } }
        })
        .collect();
    let title = "Overlevelse på testtrafik med én død stråle";
    let svg = LineChart {
        x_label: "Den døde stråles retning i grader (0 = lige frem, negativ = venstre for bilen)",
        ..chart(title, Format::Percent, Some((0.0, 1.0)), &series)
    }
    .to_svg();
    fs::write(dir.join("charts").join("ray-failure.svg"), svg)?;
    let _ = writeln!(md, "\n![{title}](charts/ray-failure.svg)");
    Ok(md)
}

const EVALUATION_HEADER: &str = "train_steps,train_episodes,episodes,mean_distance,survival_rate,stood_still_rate,border,front,side,rear,mean_cars_passed,mean_speed,mean_q,mean_return,wall_episodes,wall_survival_rate,wall_passed_rate,one_dead_ray_survival_rate";

fn evaluation_row(e: &Evaluation) -> String {
    format!(
        "{},{},{},{:.1},{:.4},{:.4},{},{},{},{},{:.3},{:.4},{:.4},{:.4},{},{:.4},{:.4},{}",
        e.train_steps,
        e.train_episodes,
        e.episodes,
        e.mean_distance,
        e.survival_rate(),
        e.stood_still_rate(),
        e.count(Outcome::Border),
        e.count(Outcome::Front),
        e.count(Outcome::Side),
        e.count(Outcome::Rear),
        e.mean_cars_passed,
        e.mean_speed,
        e.mean_q,
        e.mean_return,
        e.wall_episodes,
        e.wall_survival_rate(),
        e.wall_passed_rate(),
        // Kun målt i den endelige test, ellers tom.
        e.ray_failures.as_ref().map_or(String::new(), |f| format!("{:.4}", f.mean_rate()))
    )
}

fn chart<'a>(title: &'a str, y_format: Format, y_range: Option<(f64, f64)>, series: &'a [Series]) -> LineChart<'a> {
    LineChart { title, x_label: "Træningsskridt", y_format, y_range, series, references: &[] }
}

/// "0° (lige frem)", "-32° (venstre)", "+166° (højre)".
fn ray_label(angle: f64) -> String {
    let degrees = angle.round();
    if degrees == 0.0 {
        "0° (lige frem)".to_string()
    } else {
        format!("{degrees:+}° ({})", if degrees < 0.0 { "venstre" } else { "højre" })
    }
}

/// Rækker til en tabel over døde stråler: én kolonne pr. måling. Første række
/// er uden fejl på de samme episoder, sidste er gennemsnittet over strålerne.
fn ray_failure_rows(columns: &[&RayFailures]) -> String {
    let mut md = String::new();
    let Some(first) = columns.first() else { return md };
    let row = |label: &str, value: &dyn Fn(&RayFailures) -> f64| {
        let cells: Vec<String> = columns.iter().map(|f| format_value(value(f), Format::Percent)).collect();
        format!("| {label} | {} |\n", cells.join(" | "))
    };
    md.push_str(&row("Ingen død (samme episoder)", &RayFailures::healthy_rate));
    for (i, (angle, _)) in first.rays.iter().enumerate() {
        md.push_str(&row(&ray_label(*angle), &|f| f.rate(i)));
    }
    md.push_str(&row("Gennemsnit over stråler", &RayFailures::mean_rate));
    md
}

/// Gennemsnittet over en variants seeds ved hvert checkpoint, med min-max som bånd.
fn across_seeds(variant: &VariantResult, metric: fn(&Evaluation) -> f64) -> Series {
    let checkpoints = variant.runs.iter().map(|r| r.evaluations.len()).min().unwrap_or(0);
    let mut points = Vec::new();
    let mut band = Vec::new();
    for i in 0..checkpoints {
        let values: Vec<f64> = variant.runs.iter().map(|r| metric(&r.evaluations[i])).collect();
        let x = variant.runs[0].evaluations[i].train_steps as f64;
        points.push((x, mean(&values)));
        band.push((x, values.iter().copied().fold(f64::MAX, f64::min), values.iter().copied().fold(f64::MIN, f64::max)));
    }
    Series { name: variant.name.clone(), points, band: if variant.runs.len() > 1 { band } else { Vec::new() } }
}

/// Automatiske observationer for én kørsel. Kun det der kan aflæses direkte af
/// tallene, ingen fortolkning.
fn run_observations(evaluations: &[Evaluation]) -> Vec<String> {
    let mut out = Vec::new();
    let (Some(last), Some(best)) = (evaluations.last(), evaluations.iter().max_by(|a, b| a.mean_distance.total_cmp(&b.mean_distance))) else {
        return out;
    };
    out.push(format!(
        "Bedste checkpoint i valideringen: {} skridt med gennemsnitlig distance {} og {} overlevede.",
        format_value(best.train_steps as f64, Format::Number),
        format_value(best.mean_distance, Format::Number),
        format_value(best.survival_rate(), Format::Percent)
    ));
    if last.mean_distance < best.mean_distance * 0.9 {
        out.push(format!(
            "Sidste checkpoint ligger {} under det bedste: træningen har ikke holdt det bedste niveau.",
            format_value(1.0 - last.mean_distance / best.mean_distance, Format::Percent)
        ));
    }
    let stood: Vec<String> = evaluations
        .iter()
        .filter(|e| e.stood_still_rate() >= 0.5)
        .map(|e| format_value(e.train_steps as f64, Format::Steps))
        .collect();
    if !stood.is_empty() {
        out.push(format!("Bilen stod stille i mindst halvdelen af valideringsepisoderne ved: {}.", stood.join(", ")));
    }
    let crashes = [Outcome::Border, Outcome::Front, Outcome::Side, Outcome::Rear];
    let total: Vec<(Outcome, usize)> = crashes.iter().map(|&o| (o, evaluations.iter().map(|e| e.count(o)).sum())).collect();
    if let Some((outcome, count)) = total.iter().max_by_key(|(_, c)| *c).filter(|(_, c)| *c > 0) {
        let all: usize = total.iter().map(|(_, c)| c).sum();
        out.push(format!(
            "Mest almindelige crash over alle checkpoints: {} ({} af {all} crash).",
            outcome_text(*outcome),
            count
        ));
    }
    out
}

/// Automatiske observationer på tværs af varianter.
fn experiment_observations(variants: &[VariantResult]) -> Vec<String> {
    let mut out = Vec::new();
    let best_tests = |v: &VariantResult| -> Vec<f64> { v.runs.iter().map(|r| r.final_test.best.mean_distance).collect() };
    let base = variants.first().map(|v| mean(&best_tests(v)));
    if let Some(best) = variants.iter().max_by(|a, b| mean(&best_tests(a)).total_cmp(&mean(&best_tests(b)))) {
        let best_mean = mean(&best_tests(best));
        let mut line = format!(
            "Højeste gennemsnitlige distance på testtrafik (bedste checkpoint): {} ({}).",
            best.name,
            format_value(best_mean, Format::Number)
        );
        if let (Some(base), Some(first)) = (base, variants.first())
            && first.name != best.name
            && base > 0.0
        {
            line.push_str(&format!(" Det er {} over {}.", format_value(best_mean / base - 1.0, Format::Percent), first.name));
        }
        out.push(line);
    }
    for v in variants {
        let survival = |pick: fn(&FinalTest) -> &Evaluation| -> f64 {
            mean(&v.runs.iter().map(|r| pick(&r.final_test).survival_rate()).collect::<Vec<_>>())
        };
        let (best, last) = (survival(|f| &f.best), survival(|f| &f.last));
        out.push(format!(
            "{}: bedste checkpoint overlevede {} på testtrafik mod {} for sidste checkpoint ({} point).",
            v.name,
            format_value(best, Format::Percent),
            format_value(last, Format::Percent),
            format!("{:+.0}", (best - last) * 100.0).replace('.', ",")
        ));
        let values = best_tests(v);
        if values.len() > 1 && mean(&values) > 0.0 && std_dev(&values) / mean(&values) > 0.25 {
            out.push(format!(
                "{} varierer meget mellem seeds (standardafvigelse {} af gennemsnittet): resultatet afhænger af tilfældigheder i træningen.",
                v.name,
                format_value(std_dev(&values) / mean(&values), Format::Percent)
            ));
        }
        // Alle checkpoints hvor bilen stod stille i mindst halvdelen af
        // valideringen, også dem den kom sig over igen.
        let stood: Vec<String> = v
            .runs
            .iter()
            .flat_map(|r| {
                r.evaluations
                    .iter()
                    .filter(|e| e.stood_still_rate() >= 0.5)
                    .map(move |e| format!("seed {} ved {}", r.seed, format_value(e.train_steps as f64, Format::Steps)))
            })
            .collect();
        if !stood.is_empty() {
            out.push(format!(
                "{}: bilen stod stille i mindst halvdelen af valideringsepisoderne ved {} af {} checkpoints ({}).",
                v.name,
                stood.len(),
                v.runs.iter().map(|r| r.evaluations.len()).sum::<usize>(),
                stood.join(", ")
            ));
        }
    }
    out
}

fn raw_data_notes(single_run: bool) -> String {
    let mut md = String::from("## Rådata\n\n");
    if single_run {
        md.push_str("- `episodes.csv`: én række pr. trænings-episode. `outcome` er timeout (ingen crash), border (vejkant), front (ramte bilen foran), side eller rear (ramt bagfra). `mean_loss` er gennemsnitligt tab over episodens træningsskridt.\n");
        md.push_str("- `evaluations.csv`: én række pr. checkpoint, målt på valideringstrafik. Andele er mellem 0 og 1.\n");
        md.push_str("- `final-test.csv`: det bedste (`best`) og det sidste (`last`) netværk målt på testtrafik. `train_steps` er checkpointet netværket er fra.\n");
        md.push_str("- `network.csv`: én række pr. checkpoint, plus skridt 0 før træningen. `learning_rate` og `epsilon` som de var. `layerN_norm` er længden (2-normen) af lag N's vægte og bias samlet, `layerN_change` er længden af ændringen siden forrige række.\n");
        md.push_str("- `weights-initial.csv`, `weights-best.csv`, `weights-last.csv`: alle vægte og bias før træningen, i det bedste og i det sidste netværk. `value` er vægten fra neuron `input` i laget før til neuron `neuron` i lag `layer`.\n");
    } else {
        md.push_str("- `summary.csv`: validering ved alle checkpoints fra alle kørsler, én række pr. variant, seed og checkpoint. Andele er mellem 0 og 1.\n");
        md.push_str("- `final-test.csv`: det bedste (`best`) og det sidste (`last`) netværk fra hver kørsel, målt på testtrafik.\n");
        md.push_str("- `ray-failures.csv`: overlevelse med én død stråle ad gangen, én række pr. variant, seed, checkpoint og stråle (`none` = ingen død, samme episoder). `angle_degrees` er strålens retning: 0 = lige frem, negativ = venstre.\n");
        md.push_str("- `references.csv`: den blinde bil og planlæggeren på valideringstrafikken.\n");
        md.push_str("- `<variant>/seed-<n>/`: hver kørsels egne filer (`episodes.csv`, `evaluations.csv`, `final-test.csv`, `summary.md`).\n");
    }
    md.push_str("- `mean_q` er netværkets eget skøn (største Q-værdi) i gennemsnit over beslutningerne i episoderne, `mean_return` er den diskonterede belønning bilen faktisk fik fra de samme beslutninger, skaleret som i træningen. Beslutninger mindre end 100 beslutninger før en timeout er ikke med, da belønningen efter timeouten ikke kendes.\n");
    let _ = writeln!(
        md,
        "- Validering og test er greedy (ingen tilfældige handlinger) på fast trafik med hvert sit seed. \"Stod stille\" = ingen crash og under {} px på {} frames. Vægtesten tæller \"fulgte efter og kom forbi\" når bilen overlevede uden at bakke og nåede {} px.",
        STOOD_STILL_DISTANCE,
        crate::world::MAX_FRAMES_PER_EPISODE,
        WALL_PASSED_DISTANCE
    );
    md
}

fn ray_failure_intro(episodes: usize) -> String {
    format!(
        "De første {episodes} testepisoder er kørt igen én gang for hver stråle, med netop den stråle død: den melder altid \"intet i sigte\", og netværket får ikke at vide at den er død. Tallene er andelen af episoder uden crash."
    )
}

fn outcome_text(outcome: Outcome) -> &'static str {
    match outcome {
        Outcome::Timeout => "ingen crash",
        Outcome::Border => "i vejkanten",
        Outcome::Front => "forfra ind i bilen foran",
        Outcome::Side => "fra siden",
        Outcome::Rear => "bagfra",
    }
}

/// Tabel med kolonner for hvert netværk, fx bedste og sidste checkpoint.
fn final_test_table(columns: &[(&str, &Evaluation)]) -> String {
    let mut md = String::new();
    let header: Vec<String> =
        columns.iter().map(|(name, e)| format!("{name} ({} skridt)", format_value(e.train_steps as f64, Format::Number))).collect();
    let _ = writeln!(md, "| | {} |", header.join(" | "));
    let _ = writeln!(md, "|---|{}", "---:|".repeat(columns.len()));
    type Row<'a> = (&'a str, &'a dyn Fn(&Evaluation) -> String);
    let rows: [Row; 8] = [
        ("Gns. distance", &|e| format_value(e.mean_distance, Format::Number)),
        ("Overlevede", &|e| format!("{}/{} ({})", e.count(Outcome::Timeout), e.episodes, format_value(e.survival_rate(), Format::Percent))),
        ("Stod stille", &|e| format!("{}/{}", e.stood_still, e.episodes)),
        ("Crash forfra", &|e| e.count(Outcome::Front).to_string()),
        ("Crash i kanten", &|e| e.count(Outcome::Border).to_string()),
        ("Crash fra siden / bagfra", &|e| format!("{} / {}", e.count(Outcome::Side), e.count(Outcome::Rear))),
        ("Vægtest overlevede", &|e| format!("{}/{}", e.wall_survived, e.wall_episodes)),
        ("Overlevede med én død stråle (gns.)", &|e| e.ray_failures.as_ref().map_or("-".to_string(), |f| format_value(f.mean_rate(), Format::Percent))),
    ];
    for (label, value) in rows {
        let cells: Vec<String> = columns.iter().map(|(_, e)| value(e)).collect();
        let _ = writeln!(md, "| {label} | {} |", cells.join(" | "));
    }
    md
}

/// "gennemsnit ± sd (min-max)" for en tabelcelle.
fn spread_cell(values: &[f64], format: Format) -> String {
    if values.is_empty() {
        return "-".to_string();
    }
    if values.len() == 1 {
        return format_value(values[0], format);
    }
    let min = values.iter().copied().fold(f64::MAX, f64::min);
    let max = values.iter().copied().fold(f64::MIN, f64::max);
    if min == max {
        return format_value(min, format);
    }
    // Spredningen skrives med samme præcision som gennemsnittet.
    let sd = std_dev(values);
    let sd = if matches!(format, Format::Number) && mean(values).abs() >= 100.0 { sd.round() } else { sd };
    format!(
        "{} ± {} ({}-{})",
        format_value(mean(values), format),
        format_value(sd, format),
        format_value(min, format),
        format_value(max, format)
    )
}

#[must_use]
pub fn rolling_mean(points: &[(f64, f64)], window: usize) -> Vec<(f64, f64)> {
    // Højst ~500 punkter, så diagrammet ikke bliver tungt.
    let stride = (points.len() / 500).max(1);
    let mut out = Vec::new();
    let mut sum = 0.0;
    for (i, &(x, y)) in points.iter().enumerate() {
        sum += y;
        if i >= window {
            sum -= points[i - window].1;
        }
        if i % stride == 0 || i == points.len() - 1 {
            out.push((x, sum / (i + 1).min(window) as f64));
        }
    }
    out
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() { 0.0 } else { values.iter().sum::<f64>() / values.len() as f64 }
}

fn std_dev(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let m = mean(values);
    (values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (values.len() - 1) as f64).sqrt()
}

/// Commit-hash for koden der kørte, med "+ ændringer" hvis der var ucommittede
/// ændringer. Så kan et resultat altid spores tilbage til koden.
fn git_commit() -> String {
    let run = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    match run(&["rev-parse", "--short", "HEAD"]) {
        Some(hash) if run(&["status", "--porcelain", "--", "src", "Cargo.toml"]).is_some_and(|s| !s.is_empty()) => format!("{hash} + ændringer"),
        Some(hash) => hash,
        None => "ukendt".to_string(),
    }
}

/// Tidspunkt i UTC, fx "2026-12-13 14:05 UTC".
#[must_use]
pub fn timestamp() -> String {
    let (date, hour, minute) = utc_now();
    format!("{date} {hour:02}:{minute:02} UTC")
}

/// Navn til en mappe, fx "2026-12-13-1405".
#[must_use]
pub fn timestamp_slug() -> String {
    let (date, hour, minute) = utc_now();
    format!("{date}-{hour:02}{minute:02}")
}

fn utc_now() -> (String, u64, u64) {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let days = (secs / 86_400) as i64;
    // Dato ud fra dage siden 1970-01-01 (Howard Hinnants civil_from_days).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (format!("{year:04}-{month:02}-{day:02}"), (secs % 86_400) / 3600, (secs % 3600) / 60)
}
