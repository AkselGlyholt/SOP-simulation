//! Måler hvor godt netværket kører lige nu, uden at træne og uden tilfældige
//! handlinger (greedy). Bruges ved hvert checkpoint under træningen.
//!
//! Der er to sæt trafik, som netværket aldrig har trænet på, og som bygges
//! forfra ved hver evaluering, så alle testes på præcis de samme situationer:
//! - valideringstrafik ved hvert checkpoint, til at vælge det bedste checkpoint
//! - testtrafik én gang til sidst, til det endelige resultat
//!
//! Hvis det bedste checkpoint blev valgt og målt på den samme trafik, ville
//! resultatet være for flot: man vælger netop det checkpoint der var heldigt
//! med de episoder.

use crate::agent::argmax;
use crate::car::{Car, Controls, Role};
use crate::network::NeuralNetwork;
use crate::sensor::{Sensor, SensorFaults};
use crate::traffic::Traffic;
use crate::world::{ACTION_REPEAT, MAX_FRAMES_PER_EPISODE, Outcome, World};

/// Seed for valideringstrafikken ved hvert checkpoint.
pub const VALIDATION_SEED: u32 = 4242;
/// Seed for testtrafikken til det endelige resultat. Bruges kun én gang til sidst.
pub const TEST_SEED: u32 = 9001;
/// En episode der slutter uden crash og under denne distance, tæller som at
/// bilen stod stille.
pub const STOOD_STILL_DISTANCE: f64 = 500.0;
/// Bilen skal være kommet mindst så langt for at have fulgt muren og kommet
/// forbi, i stedet for at holde stille bag den.
pub const WALL_PASSED_DISTANCE: f64 = 1500.0;

/// Resultatet af én evaluering (ét checkpoint).
#[derive(Clone, Debug)]
pub struct Evaluation {
    pub train_steps: u64,
    /// Trænings-episoder kørt indtil checkpointet.
    pub train_episodes: u64,
    pub episodes: usize,
    /// Gennemsnitlig distance pr. testepisode (det primære mål).
    pub mean_distance: f64,
    pub mean_speed: f64,
    pub mean_cars_passed: f64,
    /// Antal testepisoder pr. udfald, i rækkefølgen `Outcome::ALL`.
    pub outcomes: [usize; 5],
    /// Testepisoder der sluttede uden crash men næsten uden at flytte sig.
    pub stood_still: usize,
    pub wall_episodes: usize,
    /// Vægtesten: overlevede bag tre biler side om side.
    pub wall_survived: usize,
    /// Vægtesten: overlevede ved at bremse og følge efter, og kom forbi bagefter.
    pub wall_passed: usize,
    /// Overlevelse med én død stråle ad gangen. Måles kun i den endelige test.
    pub ray_failures: Option<RayFailures>,
    /// Netværkets eget skøn: gennemsnittet af max Q over beslutningerne i
    /// episoderne (se `ReturnCheck`).
    pub mean_q: f64,
    /// Det bilen faktisk fik fra de samme beslutninger: den diskonterede,
    /// skalerede sum af rewards. Er `mean_q` højere, overvurderer netværket.
    pub mean_return: f64,
    /// Den største mulige diskonterede belønning: fuld fart i al fremtid (se `ReturnCheck::ceiling`).
    pub return_ceiling: f64,
}

/// Hvordan Q-skønnet sammenlignes med den belønning bilen faktisk fik: rewards
/// skaleres og diskonteres som i træningen.
#[derive(Clone, Copy, Debug)]
pub struct ReturnCheck {
    pub gamma: f32,
    pub reward_scale: f32,
}

impl ReturnCheck {
    /// Fuld fart i al fremtid: højst 1 i reward pr. frame, så højst
    /// `ACTION_REPEAT * reward_scale` pr. beslutning, og den geometriske række
    /// giver det delt med (1 - gamma). Med standardindstillingerne præcis 1.
    #[must_use]
    pub fn ceiling(self) -> f64 {
        f64::from(ACTION_REPEAT as f32 * self.reward_scale / (1.0 - self.gamma))
    }
}

/// Beslutninger tættere end dette på en timeout tælles ikke med i Q-sammenligningen:
/// bilen kunne have kørt videre, men belønningen derefter er ikke målt.
/// gamma^100 er under 2 % med gamma = 0,96.
const RETURN_HORIZON: usize = 100;

/// Resultatet af at køre de samme episoder igen med én død stråle ad gangen.
#[derive(Clone, Debug)]
pub struct RayFailures {
    /// Episoder pr. stråle (de første fra samme trafik som resten af testen).
    pub episodes: usize,
    /// Overlevede med alle stråler i orden, på de samme episoder.
    pub healthy_survived: usize,
    /// Én pr. stråle, fra bilens venstre side rundt til dens højre: strålens
    /// retning i grader (0 = lige frem, negativ = venstre, positiv = højre) og
    /// hvor mange episoder bilen overlevede med netop den stråle død.
    pub rays: Vec<(f64, usize)>,
}

impl RayFailures {
    /// Andel (0-1) overlevet med alle stråler i orden.
    #[must_use]
    pub fn healthy_rate(&self) -> f64 {
        self.healthy_survived as f64 / self.episodes.max(1) as f64
    }

    /// Andel (0-1) overlevet med stråle `i` død.
    #[must_use]
    pub fn rate(&self, i: usize) -> f64 {
        self.rays[i].1 as f64 / self.episodes.max(1) as f64
    }

    /// Gennemsnittet over alle stråler: overlevelse når én tilfældig stråle er død.
    #[must_use]
    pub fn mean_rate(&self) -> f64 {
        (0..self.rays.len()).map(|i| self.rate(i)).sum::<f64>() / self.rays.len().max(1) as f64
    }

    /// Strålen bilen klarer sig dårligst uden: (retning i grader, andel overlevet).
    #[must_use]
    pub fn worst(&self) -> Option<(f64, f64)> {
        (0..self.rays.len()).map(|i| (self.rays[i].0, self.rate(i))).min_by(|a, b| a.1.total_cmp(&b.1))
    }
}

impl Evaluation {
    #[must_use]
    pub fn count(&self, outcome: Outcome) -> usize {
        self.outcomes[Outcome::ALL.iter().position(|&o| o == outcome).unwrap_or(0)]
    }

    /// Andel (0-1) af testepisoderne uden crash.
    #[must_use]
    pub fn survival_rate(&self) -> f64 {
        self.count(Outcome::Timeout) as f64 / self.episodes.max(1) as f64
    }

    /// Andel (0-1) af testepisoderne hvor bilen stod stille.
    #[must_use]
    pub fn stood_still_rate(&self) -> f64 {
        self.stood_still as f64 / self.episodes.max(1) as f64
    }

    /// Andel (0-1) af testepisoderne der endte med et bestemt udfald.
    #[must_use]
    pub fn rate(&self, outcome: Outcome) -> f64 {
        self.count(outcome) as f64 / self.episodes.max(1) as f64
    }

    #[must_use]
    pub fn wall_survival_rate(&self) -> f64 {
        self.wall_survived as f64 / self.wall_episodes.max(1) as f64
    }

    #[must_use]
    pub fn wall_passed_rate(&self) -> f64 {
        self.wall_passed as f64 / self.wall_episodes.max(1) as f64
    }
}

/// Kører `episodes` greedy episoder i trafikken fra `seed` og `wall_episodes`
/// i vægtesten, med `sensor_noise` målestøj på sensoren. Ændrer ikke
/// netværkets vægte.
#[must_use]
pub fn evaluate(
    network: &mut NeuralNetwork,
    actions: &[Controls],
    seed: u32,
    sensor_noise: f64,
    returns: ReturnCheck,
    episodes: usize,
    wall_episodes: usize,
) -> Evaluation {
    let mut world = World::new(seed);
    world.set_sensor_faults(SensorFaults { noise: sensor_noise, dead_ray: None });
    let (mut distance, mut speed_sum, mut frames, mut passed) = (0.0, 0.0, 0u64, 0usize);
    let (mut outcomes, mut stood_still) = ([0usize; 5], 0);
    let (mut q_sum, mut return_sum, mut decisions) = (0.0, 0.0, 0usize);

    for _ in 0..episodes {
        world.reset();
        // max Q og summen af rewards for hver beslutning i episoden.
        let mut q_max = Vec::new();
        let mut rewards = Vec::new();
        let mut frame = 0;
        drive(
            network,
            actions,
            &mut world,
            |q| q_max.push(q.iter().copied().fold(f32::MIN, f32::max)),
            |w| {
                speed_sum += w.car.speed;
                frames += 1;
                let decision = frame / ACTION_REPEAT as usize;
                if rewards.len() <= decision {
                    rewards.push(0.0);
                }
                rewards[decision] += w.car.reward() as f32 * returns.reward_scale;
                frame += 1;
            },
        );
        let car = &world.car;
        let d = car.start.y - car.y;
        distance += d;
        passed += world.traffic_cars().iter().filter(|other| other.y > car.y + car.height).count();
        let outcome = world.outcome();
        outcomes[Outcome::ALL.iter().position(|&o| o == outcome).unwrap_or(0)] += 1;
        if outcome == Outcome::Timeout && d < STOOD_STILL_DISTANCE {
            stood_still += 1;
        }

        // Faktisk diskonteret belønning fra hver beslutning, regnet bagfra:
        // G_t = r_t + gamma * G_(t+1). Efter et crash er fremtiden 0, så hele
        // episoden tæller. Efter en timeout tælles kun beslutninger, der har
        // mindst RETURN_HORIZON beslutninger efter sig.
        let counted = if car.crashed { rewards.len() } else { rewards.len().saturating_sub(RETURN_HORIZON) };
        let mut g = 0.0;
        for t in (0..rewards.len()).rev() {
            g = rewards[t] + returns.gamma * g;
            if t < counted {
                q_sum += f64::from(q_max[t]);
                return_sum += f64::from(g);
                decisions += 1;
            }
        }
    }

    let (wall_survived, wall_passed) = wall_test(network, actions, seed, sensor_noise, wall_episodes);
    let n = episodes.max(1) as f64;
    let per_decision = decisions.max(1) as f64;
    Evaluation {
        train_steps: 0,
        train_episodes: 0,
        episodes,
        mean_distance: distance / n,
        mean_speed: speed_sum / frames.max(1) as f64,
        mean_cars_passed: passed as f64 / n,
        outcomes,
        stood_still,
        wall_episodes,
        wall_survived,
        wall_passed,
        ray_failures: None,
        mean_q: q_sum / per_decision,
        mean_return: return_sum / per_decision,
        return_ceiling: returns.ceiling(),
    }
}

/// Kører de første `episodes` episoder af trafikken fra `seed` én gang med
/// alle stråler i orden og én gang for hver stråle med netop den død. Samme
/// episoder hver gang, så forskellen kun skyldes den døde stråle.
#[must_use]
pub fn ray_failure_test(network: &mut NeuralNetwork, actions: &[Controls], seed: u32, sensor_noise: f64, episodes: usize) -> RayFailures {
    let mut survived_with = |dead_ray: Option<usize>| {
        let mut world = World::new(seed);
        world.set_sensor_faults(SensorFaults { noise: sensor_noise, dead_ray });
        (0..episodes)
            .filter(|_| {
                world.reset();
                drive(network, actions, &mut world, |_| {}, |_| {});
                !world.car.crashed
            })
            .count()
    };
    let healthy_survived = survived_with(None);
    let sensor = Sensor::new();
    // Sensoren regner vinkler positive mod venstre. Her vendes fortegnet, så
    // tabeller og diagrammer går fra venstre mod højre ligesom bilen ser det.
    let rays = (0..sensor.ray_count).map(|i| (-sensor.ray_angle(i).to_degrees(), survived_with(Some(i)))).collect();
    RayFailures { episodes, healthy_survived, rays }
}

/// Kører én greedy episode til crash eller timeout. `on_decision` får
/// Q-værdierne ved hver beslutning, og `on_frame` kaldes efter hvert frame.
fn drive(
    network: &mut NeuralNetwork,
    actions: &[Controls],
    world: &mut World,
    mut on_decision: impl FnMut(&[f32]),
    mut on_frame: impl FnMut(&World),
) {
    let mut state = world.car.state();
    let mut frame = 0;
    while !world.car.crashed && frame < MAX_FRAMES_PER_EPISODE {
        let q = network.forward(&state);
        on_decision(q);
        world.car.controls = actions[argmax(q)];
        for _ in 0..ACTION_REPEAT {
            if world.car.crashed {
                break;
            }
            world.frame();
            frame += 1;
            on_frame(world);
        }
        state = world.car.state();
    }
}

/// Tre biler side om side 400 px foran ved næsten samme fart. Bilen kan ikke
/// komme forbi før de glider fra hinanden, så at overleve kræver at bremse.
/// Returnerer (overlevede, overlevede ved at følge efter og komme forbi).
fn wall_test(network: &mut NeuralNetwork, actions: &[Controls], seed: u32, sensor_noise: f64, episodes: usize) -> (usize, usize) {
    let mut world = World::new(seed);
    world.set_sensor_faults(SensorFaults { noise: sensor_noise, dead_ray: None });
    let (mut survived, mut passed) = (0, 0);
    for e in 0..episodes {
        world.reset();
        // Farten varierer mellem episoderne, og hvilken bane der er hurtigst skifter.
        let base = 1.0 + (e % 10) as f64 * 0.1;
        let offsets = [[0.0, 0.04, 0.08], [0.04, 0.08, 0.0], [0.08, 0.0, 0.04]][e % 3];
        let y = world.car.start.y - 400.0;
        let cars: Vec<Car> = (0..world.road.lane_count)
            .map(|lane| Car::new(world.road.lane_center(lane), y, 40.0, 88.0, Role::Traffic, base + offsets[lane % 3]))
            .collect();
        if let Some(traffic) = &mut world.traffic {
            traffic.set_lane_keepers(cars);
        }
        world.car.sensor_update(&world.road.borders, world.traffic.as_ref().map_or(&[], Traffic::cars));

        // Bakker den væk i stedet for at følge efter, tæller det ikke som at følge.
        let (mut frame, mut min_speed) = (0, f64::MAX);
        drive(network, actions, &mut world, |_| {}, |w| {
            frame += 1;
            if frame > 200 {
                min_speed = min_speed.min(w.car.speed);
            }
        });
        if !world.car.crashed {
            survived += 1;
            let d = world.car.start.y - world.car.y;
            if min_speed >= -0.05 && d >= WALL_PASSED_DISTANCE {
                passed += 1;
            }
        }
    }
    (survived, passed)
}
