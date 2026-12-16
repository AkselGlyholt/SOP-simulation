//! Punkter, linjestykker og skæringer.

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    #[must_use]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// Lineær interpolation: værdien en brøkdel `t` (0..1) af vejen fra `a` til `b`.
#[must_use]
pub fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Hvor et linjestykke rammer et andet. `offset` er hvor langt ad AB (0..1).
#[derive(Clone, Copy, Debug)]
pub struct Touch {
    pub point: Point,
    pub offset: f64,
}

/// Skæringspunktet mellem linjestykkerne AB og CD, hvis de krydser.
///
/// Løser begge linjers ligninger med 2D-krydsproduktet. `t` er hvor langt ad
/// AB skæringen ligger, `u` hvor langt ad CD. Kun når begge ligger i [0, 1]
/// ligger skæringen på begge (endelige) linjestykker.
#[must_use]
pub fn get_intersection(a: Point, b: Point, c: Point, d: Point) -> Option<Touch> {
    let t_top = (d.x - c.x) * (a.y - c.y) - (d.y - c.y) * (a.x - c.x);
    let u_top = (c.y - a.y) * (a.x - b.x) - (c.x - a.x) * (a.y - b.y);
    let bottom = (d.y - c.y) * (b.x - a.x) - (d.x - c.x) * (b.y - a.y);

    if bottom != 0.0 {
        let t = t_top / bottom;
        let u = u_top / bottom;
        if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
            return Some(Touch {
                point: Point::new(lerp(a.x, b.x, t), lerp(a.y, b.y, t)),
                offset: t,
            });
        }
    }
    None
}

/// Om to polygoner (lukkede punktlister) har kanter der krydser hinanden.
#[must_use]
pub fn polys_intersect(poly1: &[Point], poly2: &[Point]) -> bool {
    for i in 0..poly1.len() {
        for j in 0..poly2.len() {
            let touch = get_intersection(
                poly1[i],
                poly1[(i + 1) % poly1.len()],
                poly2[j],
                poly2[(j + 1) % poly2.len()],
            );
            if touch.is_some() {
                return true;
            }
        }
    }
    false
}
