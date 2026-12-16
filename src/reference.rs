//! Faste sammenligningspunkter for netværket: to bilister der ikke lærer
//! noget, kørt på præcis de samme episoder som netværket valideres på.
//!
//! - Den blinde bil holder speederen i bund og gør intet andet. Den viser hvor
//!   langt man kommer uden at reagere på noget: det netværket mindst skal slå.
//! - Planlæggeren kender alle bilers præcise position og fart og prøver sine
//!   handlinger af på en kopi af simulationen, før den vælger. Den viser hvad
//!   der overhovedet er muligt i trafikken: det netværket højst kan nå.
//!
//! Uden dem siger "86 % overlevede" ikke meget: er opgaven nem, eller er 100 %
//! slet ikke muligt?

use std::thread;

use crate::car::{Car, Controls};
use crate::world::{ACTION_REPEAT, MAX_FRAMES_PER_EPISODE, World};

/// Hvordan én bilist klarede sig.
#[derive(Clone, Debug)]
pub struct Reference {
    pub name: &'static str,
    /// Andel (0-1) af episoderne uden crash.
    pub survival_rate: f64,
    pub mean_distance: f64,
}

/// Kører den blinde bil og planlæggeren i de første `episodes` episoder af
/// trafikken fra `seed`, fordelt på `threads` kerner. Planlæggeren er langsom
/// (ca. 8 CPU-sekunder pr. episode), fordi hver beslutning simulerer 150
/// mulige forløb.
#[must_use]
pub fn measure(seed: u32, episodes: usize, threads: usize) -> Vec<Reference> {
    let full_throttle = Controls { forward: true, ..Controls::default() };
    vec![
        drive_all("Blind bil (holder speederen i bund)", seed, episodes, threads, || move |_: &World| full_throttle),
        drive_all("Planlægger (kender alle biler)", seed, episodes, threads, || {
            let mut planner = Planner::new();
            move |world: &World| planner.decide(world)
        }),
    ]
}

/// Kører en bilist gennem episoderne. `new_driver` laver en frisk bilist til
/// hver episode: en funktion fra verden til styresignaler for næste beslutning.
/// Hver tråd genskaber hele trafikken fra `seed` og kører kun sine egne
/// episoder, så resultatet er det samme uanset antal tråde.
fn drive_all<D: FnMut(&World) -> Controls>(
    name: &'static str,
    seed: u32,
    episodes: usize,
    threads: usize,
    new_driver: impl Fn() -> D + Sync,
) -> Reference {
    let threads = threads.max(1);
    let (survived, distance) = thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|thread| {
                let new_driver = &new_driver;
                scope.spawn(move || {
                    let mut world = World::new(seed);
                    let (mut survived, mut distance) = (0usize, 0.0);
                    for episode in 0..episodes {
                        world.reset();
                        if episode % threads != thread {
                            continue;
                        }
                        let mut driver = new_driver();
                        let mut frame = 0;
                        while !world.car.crashed && frame < MAX_FRAMES_PER_EPISODE {
                            world.car.controls = driver(&world);
                            for _ in 0..ACTION_REPEAT {
                                if world.car.crashed {
                                    break;
                                }
                                world.frame();
                                frame += 1;
                            }
                        }
                        survived += usize::from(!world.car.crashed);
                        distance += world.car.start.y - world.car.y;
                    }
                    (survived, distance)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("tråden gik ned")).fold((0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
    });
    let n = episodes.max(1) as f64;
    Reference { name, survival_rate: survived as f64 / n, mean_distance: distance / n }
}

/// Hvor mange beslutninger frem planlæggeren simulerer (128 frames).
const HORIZON: u32 = 32;
/// En ny plan skal være så mange px bedre end den igangværende for at blive
/// valgt, så planlæggeren ikke skifter mening ved hver beslutning.
const SWITCH_MARGIN: f64 = 15.0;

#[derive(Clone, Copy)]
enum Throttle {
    Full,
    /// Hold denne fart: brems hvis bilen er over, giv gas hvis den er under.
    Hold(f64),
}

/// Én manøvre: drej til siden i `steer_for` beslutninger, hold retningen i
/// `hold_for`, og ret så op til lige ud. Speederen følger `throttle` hele vejen.
#[derive(Clone, Copy)]
struct Plan {
    /// 1 = venstre, -1 = højre, 0 = bliv i sporet.
    steer: i8,
    steer_for: u32,
    hold_for: u32,
    throttle: Throttle,
    /// Hvor mange beslutninger af planen der er udført.
    step: u32,
}

impl Plan {
    /// Styresignalerne for planens næste beslutning.
    fn controls(&self, car: &Car) -> Controls {
        let mut controls = Controls::default();
        if self.step < self.steer_for {
            controls.left = self.steer > 0;
            controls.right = self.steer < 0;
        } else if self.step >= self.steer_for + self.hold_for {
            // Ret op: én beslutning drejer 0,12 rad, så under 0,06 er lige ud.
            let angle = car.angle.sin().atan2(car.angle.cos());
            controls.right = angle > 0.06;
            controls.left = angle < -0.06;
        }
        match self.throttle {
            Throttle::Full => controls.forward = true,
            // Én beslutnings bremsning tager 1,0 af farten.
            Throttle::Hold(speed) => {
                controls.reverse = car.speed > speed + 1.0;
                controls.forward = car.speed < speed;
            }
        }
        controls
    }
}

/// Vælger handlinger ved at simulere et fast sæt manøvrer `HORIZON`
/// beslutninger frem i en kopi af verden og tage den der kommer længst uden
/// at crashe. Der planlægges forfra ved hver beslutning.
struct Planner {
    plans: Vec<Plan>,
    /// Planen der blev fulgt ved sidste beslutning.
    current: Option<Plan>,
}

impl Planner {
    fn new() -> Self {
        let throttles = [Throttle::Full, Throttle::Hold(0.0), Throttle::Hold(1.0), Throttle::Hold(1.5), Throttle::Hold(2.0), Throttle::Hold(2.5)];
        let mut steerings = vec![(0, 0, 0)];
        for steer in [1, -1] {
            for steer_for in [1, 2, 4] {
                for hold_for in [0, 3, 6, 12] {
                    steerings.push((steer, steer_for, hold_for));
                }
            }
        }
        let plans = steerings
            .iter()
            .flat_map(|&(steer, steer_for, hold_for)| throttles.map(|throttle| Plan { steer, steer_for, hold_for, throttle, step: 0 }))
            .collect();
        Self { plans, current: None }
    }

    fn decide(&mut self, world: &World) -> Controls {
        // Den første af de bedste, så lige gode planer altid vælges ens.
        let (mut plan, mut best) = (self.plans[0], f64::NEG_INFINITY);
        for &candidate in &self.plans {
            let candidate_score = score(world, candidate);
            if candidate_score > best {
                (plan, best) = (candidate, candidate_score);
            }
        }
        if let Some(current) = self.current {
            let current_score = score(world, current);
            if current_score > 0.0 && current_score >= best - SWITCH_MARGIN {
                plan = current;
            }
        }
        let controls = plan.controls(&world.car);
        plan.step += 1;
        self.current = Some(plan);
        controls
    }
}

/// Hvor godt det går at følge `plan` fra verdens nuværende tilstand: kørt
/// distance hvis bilen overlever horisonten, ellers stærkt negativt, men
/// mindre negativt jo senere crashet kommer.
fn score(world: &World, mut plan: Plan) -> f64 {
    let mut world = world.clone();
    let start_y = world.car.y;
    let mut frames = 0;
    for _ in 0..HORIZON {
        world.car.controls = plan.controls(&world.car);
        for _ in 0..ACTION_REPEAT {
            world.frame();
            frames += 1;
            if world.car.crashed {
                return -1e9 + f64::from(frames) * 1e3;
            }
        }
        plan.step += 1;
    }
    start_y - world.car.y
}
