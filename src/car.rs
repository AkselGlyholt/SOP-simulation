use std::f64::consts::PI;

use crate::geometry::{Point, polys_intersect};
use crate::sensor::Sensor;

/// Agentens bil har sensor og kan crashe. Trafik kører ligeud i sin bane og
/// holder afstand til det foran (se traffic.rs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Primary,
    Traffic,
}

/// De fire styresignaler. Agenten vælger en kombination pr. beslutning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Controls {
    pub forward: bool,
    pub left: bool,
    pub right: bool,
    pub reverse: bool,
}

#[derive(Clone)]
pub struct Car {
    pub start: Point,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub role: Role,
    pub max_speed: f64,
    pub acceleration: f64,
    pub friction: f64,
    pub speed: f64,
    pub angle: f64,
    pub crashed: bool,
    /// Hjørnerne, også hitboxen. Bilen tegnes som præcis denne firkant.
    pub polygon: [Point; 4],
    /// Kun agentens bil har en sensor.
    pub sensor: Option<Sensor>,
    pub controls: Controls,
    /// Bruges til at beregne per-frame reward (fremdrift siden sidste frame).
    pub previous_y: f64,
}

impl Car {
    pub fn new(x: f64, y: f64, width: f64, height: f64, role: Role, max_speed: f64) -> Self {
        let mut car = Self {
            start: Point::new(x, y),
            x,
            y,
            width,
            height,
            role,
            max_speed,
            acceleration: 0.2,
            friction: 0.05,
            speed: 0.0,
            angle: 0.0,
            crashed: false,
            polygon: [Point::default(); 4],
            // Trafik har ingen sensor og kan ikke crashe. Afstanden til det foran
            // styres udefra i `Traffic::update`.
            sensor: (role == Role::Primary).then(Sensor::new),
            controls: Controls { forward: role == Role::Traffic, ..Controls::default() },
            previous_y: y,
        };
        car.reset();
        car
    }

    /// Tilbage til udgangspositionen. Kaldes ved starten af hver episode.
    pub fn reset(&mut self) {
        self.x = self.start.x;
        self.y = self.start.y;
        self.speed = 0.0;
        self.angle = 0.0;
        self.crashed = false;
        self.polygon = self.create_polygon();
        if let Some(sensor) = &mut self.sensor {
            sensor.reset();
        }
        self.previous_y = self.y;
    }

    /// Kør simulationen ét frame frem. State og reward læses bagefter med
    /// `state()` og `reward()`, så rækkefølgen state -> handling -> frame ->
    /// reward er tydelig ét sted (træningsløkken).
    pub fn update(&mut self, road_borders: &[[Point; 2]], traffic: &[Car]) {
        if self.crashed {
            return;
        }

        self.previous_y = self.y;
        self.do_move();
        self.polygon = self.create_polygon();

        if self.sensor.is_none() {
            return; // trafik: kun bevægelse
        }

        let is_near = self.is_near();
        self.crashed = road_borders.iter().any(|border| polys_intersect(&self.polygon, border))
            || traffic.iter().any(|other| is_near(other) && polys_intersect(&self.polygon, &other.polygon));
        self.sensor_update(road_borders, traffic);
    }

    /// Læser sensoren uden at flytte bilen (også ved episode-start).
    pub fn sensor_update(&mut self, road_borders: &[[Point; 2]], traffic: &[Car]) {
        let is_near = self.is_near();
        let (origin, angle) = (Point::new(self.x, self.y), self.angle);
        if let Some(sensor) = &mut self.sensor {
            sensor.update(origin, angle, road_borders, traffic, is_near);
        }
    }

    /// Kun biler inden for strålernes rækkevidde kan ses eller rammes. Resten
    /// springes over, så hvert frame ikke tester mod al trafik på vejen.
    fn is_near(&self) -> impl Fn(&Car) -> bool + use<> {
        let y = self.y;
        let reach = self.sensor.as_ref().map_or(0.0, |s| s.ray_length);
        move |other: &Car| (other.y - y).abs() < reach + other.height
    }

    /// State-vektor til netværket: nærhed pr. sensor-stråle (0 = intet i sigte,
    /// 1 = forhindring lige ved bilens midte), hvor hurtigt hver stråle lukker
    /// sig, normaliseret hastighed og vinkel. Vinklen fortæller hvor skævt bilen
    /// ligger, så den kan rette op.
    /// Den foldes ind i [-π, π]: en bil der bakker i ring kan ellers nå 60 rad,
    /// og så store inputs fik vægtene til at eksplodere til NaN.
    /// Længde 2 * `ray_count` + 2, i f32 som netværket regner i.
    #[must_use]
    pub fn state(&self) -> Vec<f32> {
        let sensor = self.sensor.as_ref().expect("kun agentens bil har en state");
        let normalized_speed = self.speed / self.max_speed; // i [-0.25, 1]
        let wrapped_angle = self.angle.sin().atan2(self.angle.cos());

        // Simulationen regner i f64, netværket i f32.
        sensor.proximities.iter()
            .chain(&sensor.closing_rates)
            .chain([&normalized_speed, &wrapped_angle])
            .map(|&v| v as f32)
            .collect()
    }

    /// Reward for det frame der lige er kørt. Kald EFTER `update()`.
    /// Fremdrift normaliseret til højst 1 pr. frame. Crash koster lidt, men det
    /// dyre er at episoden slutter og al fremtidig fremdrift forsvinder.
    /// (En straf for at være tæt på biler blev testet: den lærte bilen at køre
    /// ind i kanten for at slippe for straffen.)
    #[must_use]
    pub fn reward(&self) -> f64 {
        if self.crashed {
            return -10.0;
        }
        (self.previous_y - self.y) / self.max_speed
    }

    fn create_polygon(&self) -> [Point; 4] {
        let rad = self.width.hypot(self.height) / 2.0;
        let alpha = self.width.atan2(self.height);
        let corner = |a: f64| Point::new(self.x - a.sin() * rad, self.y - a.cos() * rad);
        [
            corner(self.angle - alpha),
            corner(self.angle + alpha),
            corner(PI + self.angle - alpha),
            corner(PI + self.angle + alpha),
        ]
    }

    fn do_move(&mut self) {
        if self.controls.forward {
            self.speed += self.acceleration;
        }
        if self.controls.reverse {
            self.speed -= self.acceleration;
        }

        if self.speed > self.max_speed {
            self.speed = self.max_speed;
        }
        if self.speed < -self.max_speed / 4.0 {
            self.speed = -self.max_speed / 4.0;
        }

        // Kan kun dreje mens bilen kører.
        if self.speed != 0.0 {
            if self.controls.left {
                self.angle += 0.03;
            }
            if self.controls.right {
                self.angle -= 0.03;
            }
        }

        if self.speed > 0.0 {
            self.speed -= self.friction;
        }
        if self.speed < 0.0 {
            self.speed += self.friction;
        }
        if self.speed.abs() < self.friction {
            self.speed = 0.0;
        }

        self.x -= self.angle.sin() * self.speed;
        self.y -= self.angle.cos() * self.speed;
    }
}
