use crate::geometry::Point;

/// Lige vej med et antal baner. Kanterne er to meget lange linjer.
#[derive(Clone)]
pub struct Road {
    pub x: f64,
    pub width: f64,
    pub lane_count: usize,
    pub left: f64,
    pub right: f64,
    pub borders: [[Point; 2]; 2],
}

impl Road {
    #[must_use]
    pub fn new(x: f64, width: f64, lane_count: usize) -> Self {
        let left = x - width / 2.0;
        let right = x + width / 2.0;
        let infinity = 1_000_000.0;
        let (top, bottom) = (-infinity, infinity);

        Self {
            x,
            width,
            lane_count,
            left,
            right,
            borders: [
                [Point::new(left, top), Point::new(left, bottom)],
                [Point::new(right, top), Point::new(right, bottom)],
            ],
        }
    }

    #[must_use]
    pub fn lane_center(&self, lane: usize) -> f64 {
        let lane_width = self.width / self.lane_count as f64;
        self.left + lane_width / 2.0 + lane.min(self.lane_count - 1) as f64 * lane_width
    }
}
