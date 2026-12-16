/// Seeded tilfældighedsgenerator (mulberry32). Samme seed giver samme
/// talrække, så en hel træning kan genskabes præcist.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u32,
}

impl Rng {
    #[must_use]
    pub fn new(seed: u32) -> Self {
        Self { state: seed }
    }

    /// Et tal i [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6d2b_79f5);
        let mut t = self.state;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    /// Et normalfordelt tal med middelværdi 0 og standardafvigelse 1
    /// (Box-Muller: to jævnt fordelte tal bliver til ét normalfordelt).
    pub fn next_gaussian(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.next_f64()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.next_f64()).cos()
    }

    /// Et heltal i [0, n).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_f64() * n as f64) as usize
    }
}
