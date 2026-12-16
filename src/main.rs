//! Selvkørende bil der lærer at køre gennem trafik.
//!
//!   cargo run --release                vindue: træner live, viser bilen og netværket
//!   cargo run --release -- train ...   én træning uden vindue
//!   cargo run --release -- experiment ...  flere varianter x seeds parallelt
//!   cargo run --release -- help        alle muligheder
//!
//! Alle kørsler gemmer data og fund i `results/` (se report.rs).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use macroquad::prelude::*;
use macroquad::ui::root_ui;

use sop::agent::{DqnConfig, argmax, build_action_space};
use sop::car::{Car, Controls};
use sop::evaluation::Evaluation;
use sop::experiment::{BestCheckpoint, Variant, checkpoint, run_experiment, run_single};
use sop::geometry::lerp;
use sop::network::NeuralNetwork;
use sop::report::{RunRecorder, RunSettings, fresh_dir, timestamp_slug};
use sop::traffic::Kind;
use sop::trainer::{DEFAULT_SEED, Stats, Trainer};
use sop::world::{ACTION_REPEAT, MAX_FRAMES_PER_EPISODE, TRAFFIC_SEED, World};

/// Frames pr. skærmbillede i den viste episode. 1 = realtid.
const REPLAY_SPEED: u32 = 2;
/// Bilen står her på skærmen, målt fra toppen (andel af højden).
const CAMERA_ANCHOR: f32 = 0.7;
/// Bredden af vejen til venstre; netværkspanelet fylder resten.
const WORLD_WIDTH: f32 = 600.0;
const PANEL_WIDTH: f32 = 420.0;
/// Andel af panelets højde til netværket; graferne fylder resten.
const NETWORK_SHARE: f32 = 0.55;

const BACKGROUND: Color = Color::from_rgba(169, 169, 169, 255);
const PRIMARY_COLOR: Color = Color::from_rgba(0x2f, 0x6b, 0xff, 255);
const TRAFFIC_COLOR: Color = Color::from_rgba(0xe5, 0x39, 0x3a, 255);
const TRUCK_COLOR: Color = Color::from_rgba(0x2b, 0x2d, 0x42, 255);
const HOG_COLOR: Color = Color::from_rgba(0x8e, 0x44, 0xad, 255);
const PANEL_COLOR: Color = Color::from_rgba(24, 24, 27, 255);

// Graferne: farveblind-sikre seriefarver til mørk baggrund, i fast rækkefølge.
const CHART_SERIES: [Color; 3] = [
    Color::from_rgba(0x33, 0x8c, 0xed, 255),
    Color::from_rgba(0xe7, 0x66, 0x24, 255),
    Color::from_rgba(0x00, 0xa8, 0x88, 255),
];
const CHART_TEXT: Color = Color::from_rgba(0xef, 0xef, 0xef, 255);
const CHART_TEXT_SECONDARY: Color = Color::from_rgba(0x9c, 0x9c, 0x9c, 255);
const CHART_GRID: Color = Color::from_rgba(0x30, 0x30, 0x30, 255);
const CHART_AXIS: Color = Color::from_rgba(0x47, 0x47, 0x47, 255);

/// Det træningstråden deler med vinduet.
struct Shared {
    stats: Stats,
    network: NeuralNetwork,
    history: History,
    /// Det bedste netværk indtil videre, valgt på valideringen.
    best: Option<BestCheckpoint>,
    /// Hvor sessionens data gemmes, hvis det lykkedes at oprette mappen.
    results: Option<String>,
}

/// Data til graferne under netværket.
#[derive(Default)]
struct History {
    /// (træningsskridt, gennemsnitlig distance over de sidste 100 episoder)
    training_distance: Vec<(f64, f64)>,
    /// (træningsskridt, gennemsnitligt tab over de sidste 100 episoder)
    loss: Vec<(f64, f64)>,
    evaluations: Vec<Evaluation>,
}

const USAGE: &str = "Brug:
  sop                               vindue: træner live og gemmer data i results/live-<tid>/
  sop train [muligheder]            én træning uden vindue
  sop experiment [muligheder] --variant NAVN[:nøgle=værdi,...] ...
                                    flere varianter x seeds parallelt, med samlet rapport

Muligheder:
  --name NAVN          mappe under results/ (standard: train-<tid> / experiment-<tid>)
  --steps N            træningsskridt pr. kørsel, fx 2400000 eller 2.4M (standard 2.4M)
  --seed N             seed til train (standard 7)
  --seeds 1,2,3        seeds til experiment (standard 1,2,3,4,5)
  --eval-every N       evaluér hvert N. skridt (standard 100k)
  --eval-episodes N    testepisoder pr. evaluering (standard 50)
  --failure-episodes N episoder pr. død stråle i den endelige test (standard 30, 0 = spring over)
  --set nøgle=værdi    ændr en indstilling for alle kørsler (kan gentages)
  --variant SPEC       en variant: navn, eller navn:nøgle=værdi,nøgle=værdi (kan gentages)

Indstillinger (--set og varianter):
  hidden=64x64  gamma=0.96  n_step=5  lr=0.0001  lr_end=0.00001  lr_decay_steps=2400000
  optimizer=adam|sgd  huber=1|none  clip=10|none
  double=true|false  reward_scale=0.01  batch=32  buffer=100000  target_sync=1000
  epsilon_start=1  epsilon_min=0.05  epsilon_decay=0.00003  threads=2
  sensor_noise=0          målestøj på alle stråler, fx 0.02 = typisk 2 % forkert afstand
  sensor_failure_rate=0   andel trænings-episoder med én tilfældig død stråle, fx 0.5

Eksempel:
  sop experiment --name netvaerk --steps 2.4M --variant 2x64 --variant 1x64:hidden=64 --variant 2x128:hidden=128x128";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        None => {
            macroquad::Window::from_config(
                Conf {
                    window_title: "SOP".into(),
                    window_width: (WORLD_WIDTH + PANEL_WIDTH) as i32,
                    window_height: 900,
                    ..Default::default()
                },
                viewer(),
            );
            Ok(())
        }
        Some("train") => cli_train(&args[1..]),
        Some("experiment") => cli_experiment(&args[1..]),
        Some("help" | "--help" | "-h") => {
            println!("{USAGE}");
            Ok(())
        }
        Some(other) => Err(format!("ukendt kommando '{other}'")),
    };
    if let Err(error) = result {
        eprintln!("Fejl: {error}\n\n{USAGE}");
        std::process::exit(2);
    }
}

/// Muligheder fælles for `train` og `experiment`.
struct Options {
    name: Option<String>,
    settings: RunSettings,
    seeds: Vec<u32>,
    config: DqnConfig,
    variants: Vec<Variant>,
}

fn parse_options(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        name: None,
        settings: RunSettings::default(),
        seeds: vec![1, 2, 3, 4, 5],
        config: DqnConfig::default(),
        variants: Vec::new(),
    };
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or(format!("{flag} mangler en værdi"));
        match flag.as_str() {
            "--name" => options.name = Some(value()?.clone()),
            "--steps" => options.settings.steps = parse_count(value()?)?,
            "--seed" => options.settings.seed = value()?.parse().map_err(|_| "--seed skal være et tal")?,
            "--seeds" => {
                options.seeds = value()?.split(',').map(|s| s.trim().parse().map_err(|_| format!("ugyldigt seed '{s}'"))).collect::<Result<_, _>>()?;
            }
            "--eval-every" => options.settings.eval_every = parse_count(value()?)?.max(1),
            "--eval-episodes" => options.settings.eval_episodes = value()?.parse().map_err(|_| "--eval-episodes skal være et tal")?,
            "--failure-episodes" => {
                options.settings.failure_episodes = value()?.parse().map_err(|_| "--failure-episodes skal være et tal")?;
            }
            "--set" => {
                let (key, v) = value()?.split_once('=').ok_or("--set skal have formen nøgle=værdi")?;
                options.config.set(key, v)?;
            }
            "--variant" => options.variants.push(Variant::parse(value()?)?),
            other => return Err(format!("ukendt mulighed '{other}'")),
        }
    }
    Ok(options)
}

/// Læser et antal skridt: 2400000, 2.4M, 2,4M eller 600k.
fn parse_count(text: &str) -> Result<u64, String> {
    let lower = text.to_lowercase().replace(',', ".");
    let (number, factor) = match lower.strip_suffix('m') {
        Some(n) => (n, 1e6),
        None => lower.strip_suffix('k').map_or((lower.as_str(), 1.0), |n| (n, 1e3)),
    };
    number.parse::<f64>().map(|n| (n * factor).round() as u64).map_err(|_| format!("ugyldigt antal '{text}'"))
}

fn cli_train(args: &[String]) -> Result<(), String> {
    let options = parse_options(args)?;
    let name = options.name.unwrap_or_else(|| format!("train-{}", timestamp_slug()));
    let dir = run_single(&name, options.config, &options.settings).map_err(|e| e.to_string())?;
    println!("Færdig. Fund og data: {}", dir.join("summary.md").display());
    Ok(())
}

fn cli_experiment(args: &[String]) -> Result<(), String> {
    let mut options = parse_options(args)?;
    if options.variants.is_empty() {
        options.variants.push(Variant { name: "standard".to_string(), changes: Vec::new() });
    }
    let name = options.name.unwrap_or_else(|| format!("experiment-{}", timestamp_slug()));
    let dir = run_experiment(&name, &options.config, &options.variants, &options.seeds, &options.settings)?;
    println!("Færdig. Fund og data: {}", dir.join("summary.md").display());
    Ok(())
}

/// Træner i bidder af ~100 ms, gemmer data løbende og deler stats, vægte og
/// grafdata med vinduet efter hver bid.
fn spawn_trainer(mut trainer: Trainer, shared: Arc<Mutex<Shared>>) {
    let settings = RunSettings { steps: u64::MAX, seed: DEFAULT_SEED, ..RunSettings::default() };
    let mut recorder = fresh_dir(&format!("live-{}", timestamp_slug()))
        .and_then(|dir| RunRecorder::create(dir, "Live-session fra vinduet", trainer.agent.config.entries(), settings.clone()))
        .inspect_err(|e| eprintln!("Kunne ikke gemme data: {e}"))
        .ok();
    shared.lock().unwrap().results =
        recorder.as_ref().map(|r| r.dir.strip_prefix(env!("CARGO_MANIFEST_DIR")).unwrap_or(&r.dir).display().to_string());

    thread::spawn(move || {
        // De sidste 100 episoders distance og tab, til graferne.
        let mut recent: VecDeque<(f64, Option<f64>)> = VecDeque::with_capacity(100);
        let mut last_point = 0;
        loop {
            let start = Instant::now();
            let start_steps = trainer.agent.train_step_count;
            let mut evaluation = None;
            while start.elapsed().as_millis() < 100 && evaluation.is_none() {
                let before = trainer.agent.train_step_count;
                if let Some(record) = trainer.step() {
                    if let Some(recorder) = &mut recorder {
                        let _ = recorder.episode(&record);
                    }
                    if recent.len() == 100 {
                        recent.pop_front();
                    }
                    recent.push_back((record.distance, record.mean_loss));
                }
                let steps = trainer.agent.train_step_count;
                if steps != before && steps.is_multiple_of(settings.eval_every) {
                    evaluation = Some(checkpoint(&mut trainer, &settings));
                }
            }
            trainer.stats.steps_per_second =
                (trainer.agent.train_step_count - start_steps) as f64 / start.elapsed().as_secs_f64();

            let mut shared = shared.lock().unwrap();
            shared.stats = trainer.stats.clone();
            shared.network.copy_from(&trainer.agent.main_network);
            // Højst ét grafpunkt pr. 1000 skridt, så graferne er billige at tegne.
            let steps = trainer.agent.train_step_count;
            if steps >= last_point + 1000 && !recent.is_empty() {
                last_point = steps;
                let n = recent.len() as f64;
                shared.history.training_distance.push((steps as f64, recent.iter().map(|r| r.0).sum::<f64>() / n));
                let losses: Vec<f64> = recent.iter().filter_map(|r| r.1).collect();
                if !losses.is_empty() {
                    shared.history.loss.push((steps as f64, losses.iter().sum::<f64>() / losses.len() as f64));
                }
            }
            if let Some(evaluation) = evaluation {
                BestCheckpoint::offer(&mut shared.best, &trainer.agent.main_network, &evaluation);
                shared.history.evaluations.push(evaluation.clone());
                if let Some(recorder) = &mut recorder {
                    let _ = recorder.evaluation(evaluation);
                }
            }
        }
    });
}

async fn viewer() {
    let trainer = Trainer::new(DqnConfig::default(), DEFAULT_SEED);
    let shared = Arc::new(Mutex::new(Shared {
        stats: trainer.stats.clone(),
        network: trainer.agent.main_network.clone(),
        history: History::default(),
        best: None,
        results: None,
    }));
    spawn_trainer(trainer, Arc::clone(&shared));

    // Eget seed, så den viste episode er trafik netværket ikke har trænet på.
    let mut world = World::new(TRAFFIC_SEED + 1);
    let mut state = world.reset();
    let actions = build_action_space();
    let mut network = shared.lock().unwrap().network.clone();
    let mut showing = false;
    // Hvilket netværk den viste episode køres med.
    let mut showing_best = false;
    let mut frame_in_episode = 0;

    loop {
        if showing {
            for _ in 0..REPLAY_SPEED {
                // Samme rytme som træningen: ny handling hvert ACTION_REPEAT frame.
                if frame_in_episode % ACTION_REPEAT == 0 {
                    world.car.controls = actions[argmax(network.forward(&state))];
                }
                world.frame();
                frame_in_episode += 1;
                if frame_in_episode % ACTION_REPEAT == 0 {
                    state = world.car.state();
                }
                if world.car.crashed || frame_in_episode >= MAX_FRAMES_PER_EPISODE {
                    showing = false;
                    break;
                }
            }
        }

        clear_background(BACKGROUND);
        draw_world(&world);

        let panel_width = screen_width() - WORLD_WIDTH;
        let network_height = screen_height() * NETWORK_SHARE;
        let (stats, results, best) = {
            let shared = shared.lock().unwrap();
            // Uden for en episode følger panelet de nyeste vægte. Under en
            // episode vises det netværk der faktisk kører bilen.
            if !showing {
                network.copy_from(&shared.network);
            }
            draw_charts(&shared.history, Rect::new(WORLD_WIDTH, network_height, panel_width, screen_height() - network_height));
            let best = shared.best.as_ref().map(|b| b.validation.clone());
            (shared.stats.clone(), shared.results.clone(), best)
        };
        // Billigt nok til hvert frame, og så passer aktiveringerne altid til `state`.
        network.forward(&state);
        draw_network(&network, &state, &actions, Rect::new(WORLD_WIDTH, 0.0, panel_width, network_height));

        let mut lines = stats_lines(&stats);
        if let Some(best) = &best {
            lines.push(format!(
                "best: {} steps, distance {:.0}, survived {:.0}%",
                compact(best.train_steps as f64),
                best.mean_distance,
                best.survival_rate() * 100.0
            ));
        }
        if let Some(results) = results {
            lines.push(format!("saving to: {results}"));
        }
        for (i, line) in lines.iter().enumerate() {
            draw_text(line, 12.0, 24.0 + i as f32 * 18.0, 20.0, WHITE);
        }

        // Den seneste vægte eller det bedste checkpoint (valgt på valideringen).
        let button_y = 24.0 + lines.len() as f32 * 18.0;
        let latest_label = if showing && !showing_best { "Showing latest" } else { "Show latest" };
        let best_label = if showing && showing_best { "Showing best" } else { "Show best" };
        let show_latest = root_ui().button(vec2(12.0, button_y), latest_label);
        let show_best = best.is_some() && root_ui().button(vec2(120.0, button_y), best_label);
        if (show_latest || show_best) && !showing {
            let shared = shared.lock().unwrap();
            network = match (&shared.best, show_best) {
                (Some(best), true) => best.network.clone(),
                _ => shared.network.clone(),
            };
            showing_best = show_best;
            state = world.reset();
            frame_in_episode = 0;
            showing = true;
        }

        next_frame().await;
    }
}

/// Fire små grafer under hinanden: testresultater fra checkpoints og
/// træningens løbende gennemsnit.
fn draw_charts(history: &History, area: Rect) {
    draw_rectangle(area.x, area.y, area.w, area.h, PANEL_COLOR);
    let at = |f: fn(&Evaluation) -> f64| -> Vec<(f64, f64)> {
        history.evaluations.iter().map(|e| (e.train_steps as f64, f(e))).collect()
    };
    let test_distance = at(|e| e.mean_distance);
    let survived = at(Evaluation::survival_rate);
    let stood_still = at(Evaluation::stood_still_rate);

    let row = area.h / 4.0;
    let rect = |i: f32| Rect::new(area.x, area.y + i * row, area.w, row);
    draw_live_chart(rect(0.0), "Test distance (avg of 50 episodes)", &[("distance", &test_distance)], false);
    draw_live_chart(rect(1.0), "Test outcome", &[("survived", &survived), ("stood still", &stood_still)], true);
    draw_live_chart(rect(2.0), "Training distance (avg of last 100 episodes)", &[("distance", &history.training_distance)], false);
    draw_live_chart(rect(3.0), "Loss (avg of last 100 episodes)", &[("loss", &history.loss)], false);
}

/// Ét lille linjediagram. Én serie navngives af titlen; flere får en
/// signaturforklaring. `percent` betyder værdier fra 0 til 1, vist i procent.
fn draw_live_chart(area: Rect, title: &str, series: &[(&str, &[(f64, f64)])], percent: bool) {
    let (left, right, top, bottom) = (52.0, 16.0, 26.0, 20.0);
    let plot = Rect::new(area.x + left, area.y + top, area.w - left - right, area.h - top - bottom);
    draw_text(title, area.x + 12.0, area.y + 17.0, 16.0, CHART_TEXT);
    if series.len() > 1 {
        let mut x = area.x + area.w - right;
        for (i, (name, _)) in series.iter().enumerate().rev() {
            let width = measure_text(name, None, 14, 1.0).width;
            x -= width;
            draw_text(name, x, area.y + 17.0, 14.0, CHART_TEXT_SECONDARY);
            x -= 18.0;
            draw_line(x, area.y + 13.0, x + 12.0, area.y + 13.0, 2.0, CHART_SERIES[i]);
            x -= 12.0;
        }
    }

    let points = series.iter().flat_map(|(_, p)| p.iter());
    let x_max = points.clone().map(|p| p.0).fold(0.0, f64::max).max(1.0);
    let y_max = if percent { 1.0 } else { points.map(|p| p.1).filter(|v| v.is_finite()).fold(0.0, f64::max).max(1e-9) * 1.1 };
    let to_screen = |x: f64, y: f64| {
        vec2(
            plot.x + (x / x_max) as f32 * plot.w,
            plot.y + plot.h - ((y / y_max).clamp(0.0, 1.0)) as f32 * plot.h,
        )
    };

    for fraction in [0.5, 1.0] {
        let y = plot.y + plot.h - fraction * plot.h;
        draw_line(plot.x, y, plot.x + plot.w, y, 1.0, CHART_GRID);
        let value = y_max * f64::from(fraction);
        let label = if percent { format!("{:.0} %", value * 100.0) } else { compact(value) };
        let width = measure_text(&label, None, 13, 1.0).width;
        draw_text(&label, plot.x - width - 6.0, y + 4.0, 13.0, CHART_TEXT_SECONDARY);
    }
    draw_line(plot.x, plot.y + plot.h, plot.x + plot.w, plot.y + plot.h, 1.0, CHART_AXIS);
    let steps = format!("{} steps", compact(x_max));
    let width = measure_text(&steps, None, 13, 1.0).width;
    draw_text(&steps, plot.x + plot.w - width, area.y + area.h - 4.0, 13.0, CHART_TEXT_SECONDARY);

    if series.iter().all(|(_, p)| p.is_empty()) {
        draw_text("waiting for data", plot.x + 8.0, plot.y + plot.h / 2.0, 14.0, CHART_TEXT_SECONDARY);
        return;
    }
    for (i, (_, points)) in series.iter().enumerate() {
        let color = CHART_SERIES[i];
        for pair in points.windows(2) {
            let (a, b) = (to_screen(pair[0].0, pair[0].1), to_screen(pair[1].0, pair[1].1));
            draw_line(a.x, a.y, b.x, b.y, 2.0, color);
        }
        // Få punkter (checkpoints) får markører med en ring i baggrundsfarven.
        if points.len() <= 60 {
            for &(x, y) in points.iter() {
                let p = to_screen(x, y);
                draw_circle(p.x, p.y, 6.0, PANEL_COLOR);
                draw_circle(p.x, p.y, 4.0, color);
            }
        }
    }
}

/// Kort tal til akser: 0.0021, 0.35, 950, 4.5k, 1.2M.
fn compact(value: f64) -> String {
    if value > 0.0 && value < 1.0 {
        // Nok decimaler til to betydende cifre, så et lille tab ikke vises som 0.00.
        let decimals = (1.0 - value.log10().floor()) as usize;
        return format!("{value:.decimals$}");
    }
    if value >= 1e6 {
        format!("{:.1}M", value / 1e6)
    } else if value >= 1e4 {
        format!("{:.0}k", value / 1e3)
    } else if value >= 1e3 {
        format!("{:.1}k", value / 1e3)
    } else if value >= 10.0 {
        format!("{value:.0}")
    } else {
        format!("{value:.2}")
    }
}

fn stats_lines(stats: &Stats) -> Vec<String> {
    let loss = match stats.loss {
        None => "warming up".to_string(),
        Some(loss) if loss.is_finite() => compact(loss),
        Some(_) => "invalid".to_string(),
    };
    vec![
        format!("episode: {}", stats.episode),
        format!("train steps: {}", stats.train_steps),
        format!("steps/s: {:.0}", stats.steps_per_second),
        format!("epsilon: {:.3}", stats.epsilon),
        format!("last reward: {:.1}", stats.last_reward),
        format!("last distance: {:.1}", stats.last_distance),
        format!("last frames: {}", stats.last_frames),
        format!("loss: {loss}"),
    ]
}

/// Tegner vejen, bilerne og sensoren, med kameraet fulgt efter agentens bil.
fn draw_world(world: &World) {
    let road = &world.road;
    let offset_x = WORLD_WIDTH / 2.0 - road.x as f32;
    let offset_y = screen_height() * CAMERA_ANCHOR - world.car.y as f32;
    let to_screen = |x: f64, y: f64| vec2(x as f32 + offset_x, y as f32 + offset_y);

    // Synligt udsnit af vejen i verdens-koordinater.
    let top = f64::from(-offset_y);
    let bottom = top + f64::from(screen_height());

    // Stiplede banelinjer, 20 px streg og 20 px mellemrum.
    for lane in 1..road.lane_count {
        let x = lerp(road.left, road.right, lane as f64 / road.lane_count as f64);
        let mut y = (top / 40.0).floor() * 40.0;
        while y < bottom {
            let (a, b) = (to_screen(x, y), to_screen(x, y + 20.0));
            draw_line(a.x, a.y, b.x, b.y, 5.0, WHITE);
            y += 40.0;
        }
    }
    for border in &road.borders {
        let (a, b) = (to_screen(border[0].x, top), to_screen(border[0].x, bottom));
        draw_line(a.x, a.y, b.x, b.y, 5.0, WHITE);
    }

    // Trafikken farves efter bilist: lastbiler mørke, venstrebanekørere lilla.
    if let Some(traffic) = &world.traffic {
        for (car, driver) in traffic.cars().iter().zip(traffic.drivers()) {
            let color = match driver.kind {
                Kind::Truck => TRUCK_COLOR,
                Kind::Hog => HOG_COLOR,
                Kind::Normal | Kind::LaneKeeper => TRAFFIC_COLOR,
            };
            draw_car(car, color, &to_screen);
        }
    }
    draw_car(&world.car, PRIMARY_COLOR, &to_screen);

    if let Some(sensor) = &world.car.sensor {
        for (ray, reading) in sensor.rays.iter().zip(&sensor.readings) {
            let hit = reading.map_or(ray[1], |touch| touch.point);
            let (start, end, hit) = (to_screen(ray[0].x, ray[0].y), to_screen(ray[1].x, ray[1].y), to_screen(hit.x, hit.y));
            draw_line(start.x, start.y, hit.x, hit.y, 2.0, YELLOW);
            draw_line(end.x, end.y, hit.x, hit.y, 2.0, BLACK);
        }
    }
}

/// Bilen tegnes som sin hitbox, så det man ser er præcis det der kan ramme.
fn draw_car(car: &Car, color: Color, to_screen: &impl Fn(f64, f64) -> Vec2) {
    let [a, b, c, d] = car.polygon.map(|p| to_screen(p.x, p.y));
    draw_triangle(a, b, c, color);
    draw_triangle(a, c, d, color);
}

/// Tegner netværket som søjler af neuroner (input til venstre, Q-værdier til
/// højre). Kanter farves efter vægtens fortegn og er stærkere jo større |w| er
/// i forhold til lagets største. Neuroner farves efter aktivering, normaliseret
/// pr. lag. `inputs` er den state netværket sidst blev kørt på.
fn draw_network(network: &NeuralNetwork, inputs: &[f32], actions: &[Controls], area: Rect) {
    draw_rectangle(area.x, area.y, area.w, area.h, PANEL_COLOR);

    let layers: Vec<&[f32]> = std::iter::once(inputs).chain(network.levels.iter().map(|l| l.outputs.as_slice())).collect();
    let (margin_x, margin_y, label_width) = (24.0, 28.0, 56.0);
    let column_gap = (area.w - 2.0 * margin_x - label_width) / (layers.len() - 1) as f32;
    let spacing = layers.iter().map(|l| l.len()).max().map_or(1.0, |n| (area.h - 2.0 * margin_y) / n as f32);
    let radius = (spacing * 0.35).min(6.0);
    // Hver søjle centreres lodret, så små lag ikke klumper sig i toppen.
    let node = |layer: usize, i: usize| {
        let count = layers[layer].len() as f32;
        // Små lag (fx de 9 Q-værdier) spredes mere, så deres tekster ikke overlapper.
        let layer_spacing = spacing.max(((area.h - 2.0 * margin_y) / count).min(22.0));
        vec2(
            area.x + margin_x + layer as f32 * column_gap,
            area.y + area.h / 2.0 + (i as f32 - (count - 1.0) / 2.0) * layer_spacing,
        )
    };

    for (l, level) in network.levels.iter().enumerate() {
        let max_weight = level.weights.iter().fold(0.0, |m: f32, w| m.max(w.abs()));
        if max_weight == 0.0 {
            continue;
        }
        for j in 0..level.output_count {
            let to = node(l + 1, j);
            for i in 0..level.input_count {
                let weight = level.weights[j * level.input_count + i];
                let strength = weight.abs() / max_weight;
                if strength < 0.15 {
                    continue; // små vægte er bare støj på skærmen
                }
                let color = signed_color(weight, 0.5 * strength * strength);
                let from = node(l, i);
                draw_line(from.x, from.y, to.x, to.y, 1.0, color);
            }
        }
    }

    let chosen = argmax(layers[layers.len() - 1]);
    for (l, values) in layers.iter().enumerate() {
        let is_output = l == layers.len() - 1;
        let max_abs = values.iter().fold(0.0, |m: f32, v| m.max(v.abs()));
        for (i, &value) in values.iter().enumerate() {
            let p = node(l, i);
            let strength = if max_abs > 0.0 { value.abs() / max_abs } else { 0.0 };
            draw_circle(p.x, p.y, radius, Color::from_rgba(60, 60, 66, 255));
            draw_circle(p.x, p.y, radius, signed_color(value, strength));
            if is_output {
                if i == chosen {
                    draw_circle_lines(p.x, p.y, radius + 3.0, 2.0, WHITE);
                }
                let color = if i == chosen { WHITE } else { GRAY };
                draw_text(format!("{} {value:.1}", action_label(actions[i])), p.x + radius + 8.0, p.y + 5.0, 18.0, color);
            }
        }
    }
}

/// Blå for positive værdier, rød for negative, med den givne alpha.
fn signed_color(value: f32, alpha: f32) -> Color {
    let base = if value >= 0.0 { PRIMARY_COLOR } else { TRAFFIC_COLOR };
    Color { a: alpha, ..base }
}

/// Kort navn til en handling: F(orward), B(ack), L(eft), R(ight). "-" er rul.
fn action_label(controls: Controls) -> String {
    let label: String = [(controls.forward, 'F'), (controls.reverse, 'B'), (controls.left, 'L'), (controls.right, 'R')]
        .iter()
        .filter_map(|&(on, c)| on.then_some(c))
        .collect();
    if label.is_empty() { "-".to_string() } else { label }
}
