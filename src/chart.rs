//! Simple linjediagrammer som SVG-filer, til rapporten. SVG kan sættes direkte
//! ind i Word og skaleres uden at blive sløret.
//!
//! Følger faste regler: én y-akse pr. diagram, 2 px linjer, svage gitterlinjer,
//! en signaturforklaring når der er mere end én serie, og farver i fast
//! rækkefølge (farveblind-sikker palet), så samme variant altid har samme farve.

use std::fmt::Write;

/// Seriefarverne i fast rækkefølge (lys baggrund).
pub const SERIES_COLORS: [&str; 8] =
    ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];

const SURFACE: &str = "#ffffff";
const INK: &str = "#191919";
const INK_SECONDARY: &str = "#666666";
const GRID: &str = "#e7e7e7";
const AXIS: &str = "#c2c2c2";
const FONT: &str = "system-ui, -apple-system, 'Segoe UI', sans-serif";

/// Én linje i diagrammet.
pub struct Series {
    pub name: String,
    /// (x, y), sorteret efter x.
    pub points: Vec<(f64, f64)>,
    /// Valgfrit bånd (x, lav, høj) bag linjen, fx min og max over seeds.
    pub band: Vec<(f64, f64, f64)>,
}

/// Hvordan tal på en akse skrives.
#[derive(Clone, Copy)]
pub enum Format {
    /// Antal træningsskridt: 600k, 1,2M.
    Steps,
    /// Almindeligt tal med dansk tusindtalsseparator: 4.500.
    Number,
    /// Procent, hvor 1.0 = 100 %.
    Percent,
}

/// En vandret stiplet linje til sammenligning, fx hvad en fast bilist opnår.
pub struct ReferenceLine {
    pub name: String,
    pub y: f64,
}

pub struct LineChart<'a> {
    pub title: &'a str,
    pub x_label: &'a str,
    pub y_format: Format,
    /// Fast y-område, ellers fra 0 til lidt over den største værdi.
    pub y_range: Option<(f64, f64)>,
    pub series: &'a [Series],
    pub references: &'a [ReferenceLine],
}

const WIDTH: f64 = 720.0;
const HEIGHT: f64 = 400.0;

impl LineChart<'_> {
    /// Diagrammet som en komplet SVG-fil.
    #[must_use]
    pub fn to_svg(&self) -> String {
        let series = &self.series[..self.series.len().min(SERIES_COLORS.len())];
        let legend = series.len() >= 2;
        let (left, right) = (64.0, if (2..=4).contains(&series.len()) { 128.0 } else { 32.0 });
        let top = if legend { 76.0 } else { 52.0 };
        let bottom = 52.0;
        let plot_w = WIDTH - left - right;
        let plot_h = HEIGHT - top - bottom;

        let all_x = series.iter().flat_map(|s| s.points.iter().map(|p| p.0));
        let (x_min, x_max) = all_x.fold((f64::MAX, f64::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
        let (x_min, x_max) = if x_min <= x_max { (0.0f64.min(x_min), x_max.max(x_min + 1.0)) } else { (0.0, 1.0) };
        let (y_min, y_max) = self.y_range.unwrap_or_else(|| {
            let highest = series
                .iter()
                .flat_map(|s| s.points.iter().map(|p| p.1).chain(s.band.iter().map(|b| b.2)))
                .chain(self.references.iter().map(|r| r.y))
                .filter(|v| v.is_finite())
                .fold(0.0f64, f64::max);
            (0.0, nice_ceiling(highest))
        });
        let sx = |x: f64| left + (x - x_min) / (x_max - x_min) * plot_w;
        let sy = |y: f64| top + plot_h - (y.clamp(y_min, y_max) - y_min) / (y_max - y_min).max(f64::EPSILON) * plot_h;

        let mut svg = String::new();
        let _ = write!(
            svg,
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" font-family="{FONT}">"#
        );
        let _ = write!(svg, r#"<rect width="{WIDTH}" height="{HEIGHT}" fill="{SURFACE}"/>"#);
        let _ = write!(svg, r#"<text x="{left}" y="28" font-size="16" font-weight="600" fill="{INK}">{}</text>"#, escape(self.title));

        if legend {
            let mut x = left;
            for (i, s) in series.iter().enumerate() {
                let color = SERIES_COLORS[i];
                let _ = write!(
                    svg,
                    r#"<line x1="{x}" y1="50" x2="{}" y2="50" stroke="{color}" stroke-width="2" stroke-linecap="round"/><text x="{}" y="54" font-size="12" fill="{INK_SECONDARY}">{}</text>"#,
                    x + 16.0,
                    x + 22.0,
                    escape(&s.name)
                );
                x += 22.0 + text_width(&s.name, 12.0) + 20.0;
            }
        }

        // Gitterlinjer og y-akse.
        for tick in ticks(y_min, y_max) {
            let y = sy(tick);
            let _ = write!(svg, r#"<line x1="{left}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="{GRID}" stroke-width="1"/>"#, left + plot_w);
            let _ = write!(
                svg,
                r#"<text x="{:.1}" y="{:.1}" font-size="11" fill="{INK_SECONDARY}" text-anchor="end" style="font-variant-numeric: tabular-nums">{}</text>"#,
                left - 8.0,
                y + 4.0,
                format_value(tick, self.y_format)
            );
        }
        let _ = write!(
            svg,
            r#"<line x1="{left}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{AXIS}" stroke-width="1"/>"#,
            top + plot_h,
            left + plot_w,
            top + plot_h
        );
        for tick in ticks(x_min, x_max) {
            let x = sx(tick);
            let _ = write!(
                svg,
                r#"<text x="{x:.1}" y="{:.1}" font-size="11" fill="{INK_SECONDARY}" text-anchor="middle" style="font-variant-numeric: tabular-nums">{}</text>"#,
                top + plot_h + 18.0,
                format_value(tick, Format::Steps)
            );
        }
        let _ = write!(
            svg,
            r#"<text x="{:.1}" y="{:.1}" font-size="12" fill="{INK_SECONDARY}" text-anchor="middle">{}</text>"#,
            left + plot_w / 2.0,
            HEIGHT - 12.0,
            escape(self.x_label)
        );

        // Sammenligningslinjer: stiplede og grå, med navnet over linjen til venstre.
        for reference in self.references {
            let y = sy(reference.y);
            let _ = write!(
                svg,
                r#"<line x1="{left}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="{INK_SECONDARY}" stroke-width="1.5" stroke-dasharray="6 4"/><text x="{:.1}" y="{:.1}" font-size="11" fill="{INK_SECONDARY}">{}</text>"#,
                left + plot_w,
                left + 6.0,
                y - 5.0,
                escape(&reference.name)
            );
        }

        // Bånd bag linjerne, så linjerne altid ligger øverst.
        for (i, s) in series.iter().enumerate() {
            if s.band.len() < 2 {
                continue;
            }
            let upper = s.band.iter().map(|b| format!("{:.1},{:.1}", sx(b.0), sy(b.2)));
            let lower = s.band.iter().rev().map(|b| format!("{:.1},{:.1}", sx(b.0), sy(b.1)));
            let points: Vec<String> = upper.chain(lower).collect();
            let _ = write!(svg, r#"<polygon points="{}" fill="{}" fill-opacity="0.1"/>"#, points.join(" "), SERIES_COLORS[i]);
        }

        for (i, s) in series.iter().enumerate() {
            let points: Vec<String> = s.points.iter().map(|p| format!("{:.1},{:.1}", sx(p.0), sy(p.1))).collect();
            let color = SERIES_COLORS[i];
            let _ = write!(
                svg,
                r#"<polyline points="{}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>"#,
                points.join(" ")
            );
            // Få punkter (checkpoints) får markører med en hvid ring.
            if s.points.len() <= 40 {
                for p in &s.points {
                    let _ = write!(
                        svg,
                        r#"<circle cx="{:.1}" cy="{:.1}" r="4" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>"#,
                        sx(p.0),
                        sy(p.1)
                    );
                }
            }
        }

        // Navn ved linjens ende, når der er 2-4 serier og navnene ikke støder
        // sammen. Én serie navngives af titlen.
        if (2..=4).contains(&series.len()) {
            let ends: Vec<Option<f64>> = series.iter().map(|s| s.points.last().map(|p| sy(p.1))).collect();
            let collide = ends.iter().enumerate().any(|(i, a)| {
                ends.iter().skip(i + 1).any(|b| matches!((a, b), (Some(a), Some(b)) if (a - b).abs() < 14.0))
            });
            if !collide {
                for (s, end) in series.iter().zip(&ends) {
                    if let (Some(end), Some(last)) = (end, s.points.last()) {
                        let _ = write!(
                            svg,
                            r#"<text x="{:.1}" y="{:.1}" font-size="12" fill="{INK}">{}</text>"#,
                            sx(last.0) + 10.0,
                            end + 4.0,
                            escape(&s.name)
                        );
                    }
                }
            }
        }

        svg.push_str("</svg>\n");
        svg
    }
}

/// Runde værdier til akseinddeling: ca. 5 trin af 1, 2, 2,5 eller 5 gange 10^n.
fn ticks(min: f64, max: f64) -> Vec<f64> {
    let span = (max - min).max(f64::EPSILON);
    let raw = span / 5.0;
    let magnitude = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0].iter().map(|m| m * magnitude).find(|s| span / s <= 6.0).unwrap_or(raw);
    let mut out = Vec::new();
    let mut tick = (min / step).ceil() * step;
    while tick <= max + step * 1e-9 {
        out.push(tick);
        tick += step;
    }
    out
}

/// Det næste runde tal over `value`, så y-aksen slutter på et pænt tal.
fn nice_ceiling(value: f64) -> f64 {
    if value <= 0.0 || !value.is_finite() {
        return 1.0;
    }
    let magnitude = 10f64.powf(value.log10().floor());
    [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0].iter().map(|m| m * magnitude).find(|v| *v >= value).unwrap_or(value)
}

/// Tal skrevet på dansk: komma som decimaltegn, punktum mellem tusinder.
#[must_use]
pub fn format_value(value: f64, format: Format) -> String {
    match format {
        Format::Percent => format!("{} %", trim_decimals(value * 100.0, 0)),
        Format::Steps => {
            if value.abs() >= 1e6 {
                format!("{}M", trim_decimals(value / 1e6, 1))
            } else if value.abs() >= 1e3 {
                format!("{}k", trim_decimals(value / 1e3, 0))
            } else {
                trim_decimals(value, 0)
            }
        }
        Format::Number => {
            if value.abs() >= 100.0 {
                thousands(value.round())
            } else if value != 0.0 && value.abs() < 0.1 {
                // Nok decimaler til to betydende cifre, så et lille tab ikke vises som 0.
                trim_decimals(value, (1.0 - value.abs().log10().floor()) as usize)
            } else {
                trim_decimals(value, 2)
            }
        }
    }
}

/// Med højst `decimals` decimaler, uden overflødige nuller, med decimalkomma.
fn trim_decimals(value: f64, decimals: usize) -> String {
    let text = format!("{value:.decimals$}");
    let text = if text.contains('.') { text.trim_end_matches('0').trim_end_matches('.').to_string() } else { text };
    text.replace('.', ",")
}

fn thousands(value: f64) -> String {
    let digits = format!("{}", value.abs() as u64);
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push('.');
        }
        out.push(c);
    }
    if value < 0.0 { format!("-{out}") } else { out }
}

/// Grov bredde af en tekst, nok til at placere signaturforklaringen.
fn text_width(text: &str, size: f64) -> f64 {
    text.chars().count() as f64 * size * 0.56
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}
