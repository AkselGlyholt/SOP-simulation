use crate::car::{Car, Role};
use crate::geometry::polys_intersect;
use crate::road::Road;
use crate::sensor::SensorFaults;
use crate::traffic::Traffic;

/// Slå fra for at træne på tom vej.
pub const TRAFFIC_ENABLED: bool = true;
/// Samme seed giver samme kørsel.
pub const TRAFFIC_SEED: u32 = 1337;
/// Sikkerhedsnet, hvis bilen aldrig crasher.
pub const MAX_FRAMES_PER_EPISODE: u32 = 2000;
/// Hver handling holdes i så mange frames. Ét frame drejer kun 0.03 rad, så
/// enkelt-frame beslutninger er næsten ens og drukner i støj.
pub const ACTION_REPEAT: u32 = 4;

/// Hvordan en episode sluttede.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Nåede `MAX_FRAMES_PER_EPISODE` uden at crashe.
    Timeout,
    /// Kørte ind i vejkanten.
    Border,
    /// Ramte bagenden af en bil foran.
    Front,
    /// Ramte eller blev ramt fra siden (typisk under et vognbaneskift).
    Side,
    /// Ramte en bil bagved: trak ind foran en bil den var ved at overhale, eller
    /// bakkede ind i den. (Trafikken holder selv afstand og kører ikke op i agenten.)
    Rear,
}

impl Outcome {
    pub const ALL: [Outcome; 5] = [Outcome::Timeout, Outcome::Border, Outcome::Front, Outcome::Side, Outcome::Rear];

    /// Kort navn til CSV og rapporter.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Outcome::Timeout => "timeout",
            Outcome::Border => "border",
            Outcome::Front => "front",
            Outcome::Side => "side",
            Outcome::Rear => "rear",
        }
    }
}

/// Vej, agentens bil og (valgfri) trafik. Samme verden bruges til træning og
/// til den viste episode. Kan kopieres, så en planlægger kan prøve handlinger
/// af på en kopi (se reference.rs).
#[derive(Clone)]
pub struct World {
    pub road: Road,
    pub car: Car,
    pub traffic: Option<Traffic>,
}

impl World {
    #[must_use]
    pub fn new(traffic_seed: u32) -> Self {
        let road = Road::new(100.0, 180.0, 3);
        let mut car = Car::new(road.lane_center(1), 100.0, 40.0, 88.0, Role::Primary, 3.0);
        if let Some(sensor) = &mut car.sensor {
            sensor.seed_noise(traffic_seed);
        }
        let traffic = TRAFFIC_ENABLED.then(|| Traffic::new(&road, traffic_seed, car.start.y));
        Self { road, car, traffic }
    }

    /// Sætter fejlene på agentens sensor. De gælder indtil de ændres igen.
    pub fn set_sensor_faults(&mut self, faults: SensorFaults) {
        if let Some(sensor) = &mut self.car.sensor {
            sensor.faults = faults;
        }
    }

    #[must_use]
    pub fn traffic_cars(&self) -> &[Car] {
        self.traffic.as_ref().map_or(&[], Traffic::cars)
    }

    /// Starter en ny episode og returnerer den første state.
    pub fn reset(&mut self) -> Vec<f32> {
        // Trafik før sensoren læser, ellers ser den gamle positioner.
        if let Some(traffic) = &mut self.traffic {
            traffic.reset(&self.road);
        }
        self.car.reset();
        // Sensoren skal opdateres før state læses, ellers er alle stråler tomme.
        let traffic = self.traffic.as_ref().map_or(&[][..], Traffic::cars);
        self.car.sensor_update(&self.road.borders, traffic);
        self.car.state()
    }

    /// Hvordan episoden endte, ud fra hvad bilen står i nu. Kald når den er slut.
    #[must_use]
    pub fn outcome(&self) -> Outcome {
        let car = &self.car;
        if !car.crashed {
            return Outcome::Timeout;
        }
        if self.road.borders.iter().any(|border| polys_intersect(&car.polygon, border)) {
            return Outcome::Border;
        }
        // Den ramte bil er foran (mindre y) eller bagved med mere end en halv
        // billængde imellem centrene, ellers står de side om side.
        let hit = self.traffic_cars().iter().find(|other| polys_intersect(&car.polygon, &other.polygon));
        match hit {
            Some(other) if other.y < car.y - car.height / 2.0 => Outcome::Front,
            Some(other) if other.y > car.y + car.height / 2.0 => Outcome::Rear,
            _ => Outcome::Side,
        }
    }

    /// Kører ét frame: trafik først, så agentens bil.
    pub fn frame(&mut self) {
        if let Some(traffic) = &mut self.traffic {
            traffic.update(&self.road.borders, &self.car);
        }
        let traffic = self.traffic.as_ref().map_or(&[][..], Traffic::cars);
        self.car.update(&self.road.borders, traffic);
    }
}
