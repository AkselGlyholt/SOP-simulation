use std::f64::consts::PI;

use crate::car::Car;
use crate::geometry::{Point, Touch, get_intersection, lerp};
use crate::rng::Rng;

/// Fejl på sensoren, som en rigtig afstandssensor har dem. Uden fejl måler
/// strålerne den præcise afstand, hvilket ingen rigtig sensor gør.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SensorFaults {
    /// Målestøj på alle stråler: hver målt afstand ganges med et normalfordelt
    /// tal omkring 1 med denne standardafvigelse (0.02 = typisk 2 % forkert).
    /// Støjen er ny for hver stråle i hvert frame.
    pub noise: f64,
    /// En stråle der er død: den melder altid "intet i sigte", som en sensor
    /// der ikke får noget ekko tilbage. Netværket får ikke at vide at den er død.
    pub dead_ray: Option<usize>,
}

/// Stråler hele vejen rundt fra bilens midte. Strålerne er samlet fremad
/// (`ray_focus`), så en bil lige foran altid rammes uanset `ray_count`, og
/// nabobanerne foran har flere stråler end siderne. De få stråler bagud ser
/// bilen man er ved at overhale, så den ikke skærer ind for tidligt.
#[derive(Clone)]
pub struct Sensor {
    pub ray_count: usize,
    /// Nok til at nå at skifte bane før en bil.
    pub ray_length: f64,
    /// Fuld cirkel minus ét mellemrum, så første og sidste stråle ikke
    /// overlapper lige bagud (rad).
    pub ray_spread: f64,
    /// 1 = jævnt fordelt, højere = tættere stråler fremad.
    pub ray_focus: f64,

    pub rays: Vec<[Point; 2]>,
    /// Nærmeste ramte punkt pr. stråle, hvis noget er i sigte.
    pub readings: Vec<Option<Touch>>,
    /// Nærhed pr. stråle: 0 = intet i sigte, 1 = lige ved bilen.
    pub proximities: Vec<f64>,
    /// Hvor hurtigt hver stråles nærhed vokser pr. frame (positiv = noget
    /// kommer tættere på), ganget med 20 så det ligger omkring [-0.5, 0.5].
    /// Uden den kan én aflæsning ikke skelne en bil der holder afstand fra
    /// en der er ved at blive kørt op i, og så lærer bilen ikke at bremse.
    pub closing_rates: Vec<f64>,
    /// Falsk lige efter reset: første aflæsning i en episode har closing rate 0.
    has_previous: bool,
    pub faults: SensorFaults,
    /// Til målestøjen. Seeded, så en kørsel med støj kan genskabes.
    noise_rng: Rng,
}

impl Default for Sensor {
    fn default() -> Self {
        Self::new()
    }
}

impl Sensor {
    #[must_use]
    pub fn new() -> Self {
        let ray_count = 13;
        Self {
            ray_count,
            ray_length: 220.0,
            ray_spread: (2.0 * PI * (ray_count as f64 - 1.0)) / ray_count as f64,
            ray_focus: 1.5,
            rays: vec![[Point::default(); 2]; ray_count],
            readings: vec![None; ray_count],
            proximities: vec![0.0; ray_count],
            closing_rates: vec![0.0; ray_count],
            has_previous: false,
            faults: SensorFaults::default(),
            noise_rng: Rng::new(0),
        }
    }

    /// Starter målestøjen forfra ud fra `seed`.
    pub fn seed_noise(&mut self, seed: u32) {
        self.noise_rng = Rng::new(seed);
    }

    /// Glemmer forrige frame, så næste aflæsning har closing rate 0.
    pub fn reset(&mut self) {
        self.has_previous = false;
    }

    /// Kaster strålerne fra `origin` og læser mod vejkanter og trafik.
    /// Kun trafik der `is_near` testes, resten kan strålerne ikke nå.
    pub fn update(
        &mut self,
        origin: Point,
        angle: f64,
        road_borders: &[[Point; 2]],
        traffic: &[Car],
        is_near: impl Fn(&Car) -> bool,
    ) {
        for i in 0..self.ray_count {
            let ray_angle = self.ray_angle(i) + angle;
            let end = Point::new(
                origin.x - ray_angle.sin() * self.ray_length,
                origin.y - ray_angle.cos() * self.ray_length,
            );
            self.rays[i] = [origin, end];
            let reading = Self::reading(self.rays[i], road_borders, traffic, &is_near);
            self.readings[i] = self.with_faults(i, reading);
        }

        for i in 0..self.ray_count {
            let proximity = self.readings[i].map_or(0.0, |touch| 1.0 - touch.offset);
            self.closing_rates[i] = if self.has_previous {
                (proximity - self.proximities[i]) * 20.0
            } else {
                0.0
            };
            self.proximities[i] = proximity;
        }
        self.has_previous = true;
    }

    /// Det stråle `i` melder, når den rigtige aflæsning er `reading`: intet
    /// hvis strålen er død, ellers afstanden med målestøj. Punktet flyttes
    /// med, så det viste punkt er det sensoren tror den ser.
    fn with_faults(&mut self, i: usize, reading: Option<Touch>) -> Option<Touch> {
        if self.faults.dead_ray == Some(i) {
            return None;
        }
        if self.faults.noise == 0.0 {
            return reading;
        }
        let [start, end] = self.rays[i];
        reading.map(|touch| {
            let offset = (touch.offset * (1.0 + self.faults.noise * self.noise_rng.next_gaussian())).clamp(0.0, 1.0);
            Touch { point: Point::new(lerp(start.x, end.x, offset), lerp(start.y, end.y, offset)), offset }
        })
    }

    /// Nærmeste skæring langs strålen.
    fn reading(
        ray: [Point; 2],
        road_borders: &[[Point; 2]],
        traffic: &[Car],
        is_near: &impl Fn(&Car) -> bool,
    ) -> Option<Touch> {
        let mut nearest: Option<Touch> = None;
        let mut consider = |touch: Option<Touch>| {
            if let Some(touch) = touch
                && nearest.is_none_or(|n| touch.offset < n.offset)
            {
                nearest = Some(touch);
            }
        };

        for border in road_borders {
            consider(get_intersection(ray[0], ray[1], border[0], border[1]));
        }
        for car in traffic.iter().filter(|car| is_near(car)) {
            let poly = &car.polygon;
            for j in 0..poly.len() {
                consider(get_intersection(ray[0], ray[1], poly[j], poly[(j + 1) % poly.len()]));
            }
        }
        nearest
    }

    /// Strålens vinkel relativt til bilen. Jævnt fordelte punkter i [-1, 1]
    /// opløftes i `ray_focus`, hvilket presser strålerne ind mod 0 (lige frem).
    /// Ved jævn fordeling over 180 grader og et lige antal stråler peger ingen
    /// stråle lige frem, og en bil foran var usynlig indtil den var ~60px væk.
    #[must_use]
    pub fn ray_angle(&self, i: usize) -> f64 {
        let u = if self.ray_count == 1 {
            0.0
        } else {
            lerp(1.0, -1.0, i as f64 / (self.ray_count as f64 - 1.0))
        };
        let sign = if u > 0.0 { 1.0 } else if u < 0.0 { -1.0 } else { 0.0 };
        (sign * u.abs().powf(self.ray_focus) * self.ray_spread) / 2.0
    }
}
