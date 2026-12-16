use std::ops::Range;

use crate::car::{Car, Role};
use crate::geometry::{Point, lerp};
use crate::rng::Rng;
use crate::road::Road;

/// Seeded motorvejstrafik foran agentens bil. Bilerne placeres i rækker med 1
/// til (`lane_count` - 1) biler, så der altid er en åben bane når trafikken
/// spawner. Alle kører langsommere end agentens `max_speed`, så agenten kan
/// indhente og overhale.
///
/// Trafikken følger tre regler:
/// - Hold afstand: en bil der indhenter noget i sin bane (anden trafik eller
///   agenten) sætter farten ned og følger efter. Den kører aldrig op i nogen.
/// - Overhal til venstre: en bil der holdes nede af en langsommere bil,
///   trækker én bane til venstre når der er plads.
/// - Hold til højre: bagefter trækker den ind igen når højre bane er fri.
///
/// Ikke alle følger alle regler (se `Kind`). Hvis alle holdt til højre, var
/// venstre bane næsten altid tom, og agenten kunne bare blive liggende der:
/// det er venstrebanekørerne der gør det nødvendigt at skifte bane.
///
/// Én RNG lever på tværs af episoder: hver episode får et nyt layout, men
/// hele kørslen kan genskabes ud fra samme seed.
#[derive(Clone)]
pub struct Traffic {
    rng: Rng,
    /// Agentens start-y. Trafikken spawner foran den.
    start_y: f64,
    /// Fri afstand foran agenten ved episode-start.
    clearance: f64,
    /// Hvor langt frem trafikken strækker sig.
    length: f64,
    /// Afstand mellem rækker.
    min_gap: f64,
    max_gap: f64,
    lane_centers: Vec<f64>,
    cars: Vec<Car>,
    /// Bilisten i hver bil, i samme rækkefølge som `cars`.
    drivers: Vec<Driver>,
    /// Fartgrænsen pr. bil i det aktuelle frame (genbrugt buffer).
    speed_limits: Vec<f64>,
}

/// Hvordan en bilist kører. Bane 0 er venstre bane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Lastbil: langsom og lang, bliver i højre bane og overhaler ikke.
    Truck,
    /// Almindelig bilist: holder til højre, overhaler til venstre og trækker
    /// ind igen.
    Normal,
    /// Venstrebanekører: starter i venstre eller midterste bane, overhaler til
    /// venstre og trækker aldrig ind igen.
    Hog,
    /// Bliver i sin bane uanset hvad (bilerne i vægtesten).
    LaneKeeper,
}

/// Andelen af hver slags bilist i trafikken. Målt på 60 episoder: med kun
/// almindelige bilister lå 2 % af trafikken i venstre bane, og en bil der blev
/// der og kun bremsede kom lige så langt som en der skiftede bane. Med denne
/// blanding ligger 26 % i venstre bane, og det koster 14 % af distancen aldrig
/// at skifte bane.
const MIX: [(Kind, f64); 3] = [(Kind::Truck, 0.25), (Kind::Normal, 0.35), (Kind::Hog, 0.40)];

impl Kind {
    /// Laveste og højeste fart bilisten kan få.
    fn speed_range(self) -> (f64, f64) {
        match self {
            Kind::Truck => (1.0, 1.4),
            Kind::Normal => (1.5, 2.3),
            Kind::Hog | Kind::LaneKeeper => (1.7, 2.5),
        }
    }

    fn length(self) -> f64 {
        if self == Kind::Truck { 130.0 } else { 88.0 }
    }

    fn overtakes(self) -> bool {
        matches!(self, Kind::Normal | Kind::Hog)
    }

    fn keeps_right(self) -> bool {
        matches!(self, Kind::Truck | Kind::Normal)
    }

    /// Banerne bilisten kan spawne i på en vej med `lane_count` baner.
    fn spawn_lanes(self, lane_count: usize) -> Range<usize> {
        match self {
            Kind::Truck => lane_count - 1..lane_count,
            Kind::Normal => lane_count.saturating_sub(2)..lane_count,
            Kind::Hog => 0..(lane_count - 1).max(1),
            Kind::LaneKeeper => 0..lane_count,
        }
    }
}

/// Bilisten i én trafikbil.
#[derive(Clone, Copy, Debug)]
pub struct Driver {
    pub kind: Kind,
    /// Banen bilen er i eller på vej over i.
    target_lane: usize,
}

/// Afstanden (px) en trafikbil holder til det den følger efter.
const FOLLOW_GAP: f64 = 10.0;
/// Hvor meget hurtigere end bilen foran den må køre pr. px ekstra afstand.
/// Farten falder altså jævnt fra ~130 px ude og rammer bilen foran aldrig.
const FOLLOW_GAIN: f64 = 0.02;
/// En bil vil overhale når bilen foran holder den så meget under dens egen fart.
const HELD_UP_MARGIN: f64 = 0.2;
/// Halvdelen af en banes bredde: det der rager ind her, er i banen.
const HALF_LANE: f64 = 30.0;
/// Mindste afstand (px) til en bil foran i den nye bane, plus så mange frames
/// af den fart bilen selv er hurtigere med.
const GAP_AHEAD: (f64, f64) = (20.0, 60.0);
/// Det samme til en bil bagved i den nye bane. Den er større, fordi det er den
/// bagved (ofte agenten) der skal nå at se baneskiftet og bremse.
const GAP_BEHIND: (f64, f64) = (40.0, 120.0);
/// En bil trækker ikke ind til højre bag en langsommere bil inden for denne
/// afstand: den skulle bare ud igen med det samme.
const RETURN_LOOKAHEAD: f64 = 300.0;
/// Styring under et baneskift: vinkel pr. px fra banens midte, og største vinkel.
const STEER_GAIN: f64 = 0.04;
const MAX_STEER: f64 = 0.3;

impl Traffic {
    #[must_use]
    pub fn new(road: &Road, seed: u32, start_y: f64) -> Self {
        let mut traffic = Self {
            rng: Rng::new(seed),
            start_y,
            clearance: 300.0,
            length: 5000.0,
            // Tættere end de 400-700 px trafikken havde uden baneskift: ellers
            // er der for sjældent en bil i vejen i venstre bane.
            min_gap: 300.0,
            max_gap: 500.0,
            lane_centers: (0..road.lane_count).map(|lane| road.lane_center(lane)).collect(),
            cars: Vec::new(),
            drivers: Vec::new(),
            speed_limits: Vec::new(),
        };
        traffic.reset(road);
        traffic
    }

    #[must_use]
    pub fn cars(&self) -> &[Car] {
        &self.cars
    }

    /// Bilisten i hver bil, i samme rækkefølge som `cars()`.
    #[must_use]
    pub fn drivers(&self) -> &[Driver] {
        &self.drivers
    }

    /// Genererer et nyt layout. Kaldes ved starten af hver episode.
    pub fn reset(&mut self, road: &Road) {
        self.cars.clear();
        self.drivers.clear();

        let end_y = self.start_y - self.clearance - self.length;
        let mut y = self.start_y - self.clearance;
        let total_share: f64 = MIX.iter().map(|(_, share)| share).sum();

        while y > end_y {
            let cars_in_row = 1 + self.rng.below(road.lane_count - 1);
            let mut taken = vec![false; road.lane_count];

            for _ in 0..cars_in_row {
                let mut pick = self.rng.next_f64() * total_share;
                let kind = MIX
                    .iter()
                    .find(|(_, share)| {
                        pick -= share;
                        pick < 0.0
                    })
                    .map_or(MIX[0].0, |(kind, _)| *kind);
                let lane_pick = self.rng.next_f64();
                let (min_speed, max_speed) = kind.speed_range();
                let speed = lerp(min_speed, max_speed, self.rng.next_f64());

                // Er bilistens baner optaget i denne række, kommer bilen ikke med.
                let free: Vec<usize> = kind.spawn_lanes(road.lane_count).filter(|&lane| !taken[lane]).collect();
                let Some(&lane) = free.get((lane_pick * free.len() as f64) as usize) else { continue };
                taken[lane] = true;
                self.cars.push(Car::new(road.lane_center(lane), y, 40.0, kind.length(), Role::Traffic, speed));
                self.drivers.push(Driver { kind, target_lane: lane });
            }

            y -= lerp(self.min_gap, self.max_gap, self.rng.next_f64());
        }
    }

    /// Erstatter trafikken med de givne biler, som bliver i den bane de står i.
    /// Bruges til faste opstillinger som vægtesten.
    pub fn set_lane_keepers(&mut self, cars: Vec<Car>) {
        self.drivers = cars
            .iter()
            .map(|car| {
                let distance = |lane: usize| (car.x - self.lane_centers[lane]).abs();
                let nearest = (0..self.lane_centers.len()).min_by(|&a, &b| distance(a).total_cmp(&distance(b))).unwrap_or(0);
                Driver { kind: Kind::LaneKeeper, target_lane: nearest }
            })
            .collect();
        self.cars = cars;
    }

    /// Kører trafikken ét frame. `agent` er agentens bil, som trafikken holder
    /// afstand til og tager hensyn til ved baneskift.
    pub fn update(&mut self, road_borders: &[[Point; 2]], agent: &Car) {
        let cars = &self.cars;
        self.speed_limits.clear();
        self.speed_limits.extend(cars.iter().map(|car| speed_limit(car, cars.iter().chain([agent]))));

        // Én bil ad gangen, så to biler ikke vælger den samme plads i samme frame.
        for i in 0..self.cars.len() {
            if let Some(lane) = self.lane_change(i, agent) {
                self.drivers[i].target_lane = lane;
            }
        }

        for ((car, driver), &limit) in self.cars.iter_mut().zip(&self.drivers).zip(&self.speed_limits) {
            // Styr mod midten af banen. Bilen drejer som agentens bil, så et
            // baneskift ses i sensoren som en bil der kommer skråt ind.
            let center = self.lane_centers[driver.target_lane];
            let offset = car.x - center;
            if offset.abs() < 0.5 {
                car.x = center;
                car.angle = 0.0;
            } else {
                car.angle = (offset * STEER_GAIN).clamp(-MAX_STEER, MAX_STEER);
            }

            // Grænsen gælder kun dette frame: bilens egen topfart er uændret.
            let cruise = car.max_speed;
            car.max_speed = cruise.min(limit);
            car.update(road_borders, &[]);
            car.max_speed = cruise;
        }
    }

    /// Banen bil `i` vil skifte til i dette frame, hvis nogen: til venstre for
    /// at overhale, eller tilbage til højre når der er fri bane.
    fn lane_change(&self, i: usize, agent: &Car) -> Option<usize> {
        let (car, driver) = (&self.cars[i], &self.drivers[i]);
        let lane = driver.target_lane;
        if (car.x - self.lane_centers[lane]).abs() > 0.5 {
            return None; // midt i et baneskift
        }

        let held_up = self.speed_limits[i] < car.max_speed - HELD_UP_MARGIN;
        if driver.kind.overtakes() && held_up && lane > 0 && self.lane_is_free(i, lane - 1, agent, false) {
            return Some(lane - 1);
        }
        let right = lane + 1;
        if driver.kind.keeps_right() && !held_up && right < self.lane_centers.len() && self.lane_is_free(i, right, agent, true) {
            return Some(right);
        }
        None
    }

    /// Om bil `i` kan skifte til banen `target` uden at genere nogen: der skal
    /// være plads til dem foran og bagved i banen, målt efter hvor hurtigt
    /// afstanden lukker sig. Agenten tæller med, så trafikken aldrig trækker
    /// ind i siden på den eller så tæt foran at den ikke kan nå at bremse.
    /// Med `returning` (tilbage til højre) må der heller ikke ligge en
    /// langsommere bil lige foran i banen.
    fn lane_is_free(&self, i: usize, target: usize, agent: &Car, returning: bool) -> bool {
        let car = &self.cars[i];
        let center = self.lane_centers[target];
        let traffic = self.cars.iter().zip(&self.drivers).enumerate().filter(|&(j, _)| j != i);
        // Biler på vej over i banen tæller som om de allerede er der.
        let others = traffic.map(|(_, (other, driver))| (other, driver.target_lane == target)).chain([(agent, false)]);

        for (other, heading_there) in others {
            let (left, right) = extent(other, |p| p.x);
            let in_lane = left < center + HALF_LANE && right > center - HALF_LANE;
            if !(in_lane || heading_there) {
                continue;
            }
            let gap = (other.y - car.y).abs() - (other.height + car.height) / 2.0;
            let ahead = other.y < car.y;
            let needed = if ahead {
                GAP_AHEAD.0 + (car.speed - other.speed).max(0.0) * GAP_AHEAD.1
            } else {
                GAP_BEHIND.0 + (other.speed - car.speed).max(0.0) * GAP_BEHIND.1
            };
            if gap < needed {
                return false;
            }
            if returning && ahead && gap < RETURN_LOOKAHEAD && other.speed < car.max_speed - HELD_UP_MARGIN / 2.0 {
                return false;
            }
        }
        true
    }
}

/// Den højeste fart `car` må have for ikke at køre op i noget foran sig i sin
/// bane: farten på det nærmeste foran plus lidt pr. px afstand ud over
/// `FOLLOW_GAP`. Uendelig hvis banen er fri. En bil tæller som "foran i banen"
/// hvis dens midte er foran og den overlapper sideværts, så en bil midt i et
/// baneskift (også agenten) bliver bremset for i begge baner.
fn speed_limit<'a>(car: &Car, others: impl Iterator<Item = &'a Car>) -> f64 {
    let (left, right) = extent(car, |p| p.x);
    let (front, _) = extent(car, |p| p.y);
    others
        .filter(|lead| lead.y < car.y)
        .filter(|lead| {
            let (lead_left, lead_right) = extent(lead, |p| p.x);
            lead_left < right && lead_right > left
        })
        .map(|lead| {
            let (_, lead_rear) = extent(lead, |p| p.y);
            lead.speed.max(0.0) + (front - lead_rear - FOLLOW_GAP) * FOLLOW_GAIN
        })
        .fold(f64::INFINITY, f64::min)
        .max(0.0)
}

/// Mindste og største værdi af en koordinat over bilens hjørner.
fn extent(car: &Car, coordinate: impl Fn(&Point) -> f64) -> (f64, f64) {
    car.polygon.iter().map(coordinate).fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), v| (min.min(v), max.max(v)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::polys_intersect;

    fn road() -> Road {
        Road::new(100.0, 180.0, 3)
    }

    /// Trafik med præcis de givne biler (bane, y, fart, slags).
    fn traffic_with(road: &Road, cars: &[(usize, f64, f64, Kind)]) -> Traffic {
        let mut traffic = Traffic::new(road, 1, 0.0);
        traffic.cars = cars.iter().map(|&(lane, y, speed, kind)| Car::new(road.lane_center(lane), y, 40.0, kind.length(), Role::Traffic, speed)).collect();
        traffic.drivers = cars.iter().map(|&(lane, _, _, kind)| Driver { kind, target_lane: lane }).collect();
        traffic
    }

    fn agent_at(road: &Road, lane: usize, y: f64) -> Car {
        Car::new(road.lane_center(lane), y, 40.0, 88.0, Role::Primary, 3.0)
    }

    /// En hurtig trafikbil der indhenter en stillestående agent og en langsom
    /// trafikbil i samme bane, bremser og følger efter uden at røre nogen af dem.
    #[test]
    fn traffic_follows_instead_of_ramming() {
        let road = road();
        let agent = agent_at(&road, 1, 0.0);
        let mut traffic = traffic_with(&road, &[(1, 400.0, 1.0, Kind::LaneKeeper), (1, 800.0, 2.5, Kind::LaneKeeper)]);

        for _ in 0..3000 {
            traffic.update(&road.borders, &agent);
            let [slow, fast] = &traffic.cars[..] else { unreachable!() };
            assert!(!polys_intersect(&slow.polygon, &agent.polygon), "kørte op i agenten");
            assert!(!polys_intersect(&fast.polygon, &slow.polygon), "kørte op i trafikken foran");
        }
        // Begge er nået frem og holder stille lige bag det foran.
        let [slow, fast] = &traffic.cars[..] else { unreachable!() };
        assert!(slow.y - agent.y < 88.0 + 2.0 * FOLLOW_GAP);
        assert!(fast.y - slow.y < 88.0 + 2.0 * FOLLOW_GAP);
    }

    /// En almindelig bilist bag en lastbil i højre bane overhaler til venstre
    /// og trækker ind til højre igen foran den.
    #[test]
    fn normal_driver_overtakes_on_the_left_and_returns() {
        let road = road();
        let agent = agent_at(&road, 0, 50_000.0); // langt bagude, uden betydning
        let mut traffic = traffic_with(&road, &[(2, 0.0, 1.0, Kind::Truck), (2, 400.0, 2.2, Kind::Normal)]);

        let mut pulled_out = false;
        for _ in 0..3000 {
            traffic.update(&road.borders, &agent);
            let [truck, car] = &traffic.cars[..] else { unreachable!() };
            assert!(!polys_intersect(&truck.polygon, &car.polygon));
            pulled_out |= traffic.drivers[1].target_lane == 1;
        }
        let [truck, car] = &traffic.cars[..] else { unreachable!() };
        assert!(pulled_out, "overhalede ikke");
        assert!(car.y < truck.y, "kom ikke forbi");
        assert_eq!(car.x, road.lane_center(2), "trak ikke ind til højre igen");
        assert_eq!(truck.x, road.lane_center(2), "lastbilen skiftede bane");
    }

    /// Trafikken skifter ikke bane ind i agenten: hverken når den ligger ved
    /// siden af, eller når den kommer hurtigt bagfra i den nye bane.
    #[test]
    fn lane_change_waits_for_the_agent() {
        let road = road();
        let traffic = traffic_with(&road, &[(2, 0.0, 1.0, Kind::Normal)]);

        let beside = agent_at(&road, 1, 20.0);
        assert!(!traffic.lane_is_free(0, 1, &beside, false));

        let mut closing_in = agent_at(&road, 1, 250.0);
        closing_in.speed = 3.0;
        assert!(!traffic.lane_is_free(0, 1, &closing_in, false));

        let far_behind = agent_at(&road, 1, 1000.0);
        assert!(traffic.lane_is_free(0, 1, &far_behind, false));
    }
}
