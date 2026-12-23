//! Geostatistics — spatial analysis and interpolation.
//!
//! Implements:
//! - Variogram modeling (empirical variogram, spherical/exponential/gaussian models)
//! - Ordinary kriging interpolation

use crate::cloud::{Point3, PointCloud};
use crate::interpolation::InterpolatedGrid;

/// Empirical variogram bin.
#[derive(Debug, Clone)]
pub struct VariogramBin {
    pub lag: f64,
    pub semivariance: f64,
    pub count: usize,
}

/// Variogram model types.
#[derive(Debug, Clone, Copy)]
pub enum VariogramModel {
    /// Spherical: γ(h) = C₀ + C₁ * [1.5(h/a) - 0.5(h/a)³]  for h <= a
    Spherical { nugget: f64, sill: f64, range: f64 },
    /// Exponential: γ(h) = C₀ + C₁ * [1 - exp(-3h/a)]
    Exponential { nugget: f64, sill: f64, range: f64 },
    /// Gaussian: γ(h) = C₀ + C₁ * [1 - exp(-3(h/a)²)]
    Gaussian { nugget: f64, sill: f64, range: f64 },
}

/// Compute the empirical variogram from a point cloud.
pub fn empirical_variogram(cloud: &PointCloud, n_bins: usize, max_lag: f64) -> Vec<VariogramBin> {
    let points = cloud.points();
    let n = points.len();
    let bin_width = max_lag / n_bins as f64;

    let mut bins: Vec<(f64, usize)> = vec![(0.0, 0); n_bins];

    for i in 0..n {
        for j in (i + 1)..n {
            let dist = points[i].distance_2d(&points[j]);
            if dist >= max_lag {
                continue;
            }
            let bin_idx = (dist / bin_width) as usize;
            if bin_idx < n_bins {
                let diff = points[i].z - points[j].z;
                bins[bin_idx].0 += diff * diff;
                bins[bin_idx].1 += 1;
            }
        }
    }

    bins.iter()
        .enumerate()
        .filter(|(_, (_, count))| *count > 0)
        .map(|(i, (sum_sq, count))| VariogramBin {
            lag: (i as f64 + 0.5) * bin_width,
            semivariance: sum_sq / (2.0 * *count as f64),
            count: *count,
        })
        .collect()
}

impl VariogramModel {
    /// Evaluate the variogram model at distance h.
    pub fn evaluate(&self, h: f64) -> f64 {
        if h <= 0.0 {
            return 0.0;
        }
        match self {
            VariogramModel::Spherical {
                nugget,
                sill,
                range,
            } => {
                if h >= *range {
                    nugget + sill
                } else {
                    let hr = h / range;
                    nugget + sill * (1.5 * hr - 0.5 * hr.powi(3))
                }
            }
            VariogramModel::Exponential {
                nugget,
                sill,
                range,
            } => nugget + sill * (1.0 - (-3.0 * h / range).exp()),
            VariogramModel::Gaussian {
                nugget,
                sill,
                range,
            } => nugget + sill * (1.0 - (-3.0 * (h / range).powi(2)).exp()),
        }
    }

    pub fn fit_spherical(bins: &[VariogramBin]) -> Self {
        fit_least_squares(bins, |nugget, sill, range| VariogramModel::Spherical {
            nugget,
            sill,
            range,
        })
    }

    pub fn fit_exponential(bins: &[VariogramBin]) -> Self {
        fit_least_squares(bins, |nugget, sill, range| VariogramModel::Exponential {
            nugget,
            sill,
            range,
        })
    }

    pub fn fit_gaussian(bins: &[VariogramBin]) -> Self {
        fit_least_squares(bins, |nugget, sill, range| VariogramModel::Gaussian {
            nugget,
            sill,
            range,
        })
    }
}

const RANGE_CANDIDATES: usize = 200;
const LONGEST_RANGE_IN_LAGS: f64 = 10.0;
const GOLDEN_SECTION_STEPS: usize = 60;

fn fit_least_squares(
    bins: &[VariogramBin],
    model: fn(f64, f64, f64) -> VariogramModel,
) -> VariogramModel {
    let (Some(first), Some(last)) = (bins.first(), bins.last()) else {
        return model(0.0, 1.0, 1.0);
    };

    let growth =
        (LONGEST_RANGE_IN_LAGS * last.lag / first.lag).powf(1.0 / (RANGE_CANDIDATES - 1) as f64);
    let candidate = |index: usize| first.lag * growth.powi(index as i32);
    let error_at = |range: f64| fit_at_range(bins, model, range).squared_error;
    let best = (0..RANGE_CANDIDATES)
        .min_by(|&a, &b| error_at(candidate(a)).total_cmp(&error_at(candidate(b))))
        .expect("there is at least one candidate");

    let mut low = candidate(best.saturating_sub(1));
    let mut high = candidate((best + 1).min(RANGE_CANDIDATES - 1));
    let golden = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..GOLDEN_SECTION_STEPS {
        let width = golden * (high - low);
        if error_at(high - width) <= error_at(low + width) {
            high = low + width;
        } else {
            low = high - width;
        }
    }

    let range = (low + high) / 2.0;
    let FitAtRange { nugget, sill, .. } = fit_at_range(bins, model, range);
    model(nugget, sill, range)
}

struct FitAtRange {
    nugget: f64,
    sill: f64,
    squared_error: f64,
}

fn fit_at_range(
    bins: &[VariogramBin],
    model: fn(f64, f64, f64) -> VariogramModel,
    range: f64,
) -> FitAtRange {
    let unit_model = model(0.0, 1.0, range);
    let weight = |bin: &VariogramBin| bin.count as f64 / (bin.lag * bin.lag);

    let mut weights = 0.0;
    let mut rises = 0.0;
    let mut squared_rises = 0.0;
    let mut semivariances = 0.0;
    let mut products = 0.0;
    for bin in bins {
        let rise = unit_model.evaluate(bin.lag);
        weights += weight(bin);
        rises += weight(bin) * rise;
        squared_rises += weight(bin) * rise * rise;
        semivariances += weight(bin) * bin.semivariance;
        products += weight(bin) * rise * bin.semivariance;
    }

    let fit = |nugget: f64, sill: f64| {
        let fitted = model(nugget, sill, range);
        FitAtRange {
            nugget,
            sill,
            squared_error: bins
                .iter()
                .map(|bin| weight(bin) * (bin.semivariance - fitted.evaluate(bin.lag)).powi(2))
                .sum(),
        }
    };
    let determinant = weights * squared_rises - rises * rises;
    let sill_only = fit(0.0, products / squared_rises);
    let nugget_only = fit(semivariances / weights, 0.0);
    let both = fit(
        (squared_rises * semivariances - rises * products) / determinant,
        (weights * products - rises * semivariances) / determinant,
    );

    let mut best = nugget_only;
    for candidate in [sill_only, both] {
        let is_valid = candidate.nugget >= 0.0 && candidate.sill >= 0.0;
        if is_valid && candidate.squared_error < best.squared_error {
            best = candidate;
        }
    }
    best
}

/// Ordinary kriging interpolation.
///
/// Produces a gridded estimate from irregularly-spaced point observations
/// using the supplied variogram model.
pub fn ordinary_kriging(
    cloud: &PointCloud,
    model: &VariogramModel,
    cell_size: f64,
    search_radius: f64,
) -> InterpolatedGrid {
    let points = cloud.points();
    let bounds = cloud
        .bounds()
        .unwrap_or((Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 1.0, 1.0)));

    let width = ((bounds.1.x - bounds.0.x) / cell_size).ceil() as usize + 1;
    let height = ((bounds.1.y - bounds.0.y) / cell_size).ceil() as usize + 1;
    let mut data = vec![f64::NAN; width * height];

    for row in 0..height {
        for col in 0..width {
            let x = bounds.0.x + col as f64 * cell_size;
            let y = bounds.0.y + row as f64 * cell_size;

            // Find nearby points
            let nearby: Vec<usize> = points
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    let dx = p.x - x;
                    let dy = p.y - y;
                    (dx * dx + dy * dy).sqrt() <= search_radius
                })
                .map(|(i, _)| i)
                .collect();

            if nearby.len() < 3 {
                continue;
            }

            let n = nearby.len();

            // Build kriging system: (n+1) × (n+1) matrix
            let size = n + 1;
            let mut a = vec![0.0; size * size];
            let mut b = vec![0.0; size];

            // Fill variogram matrix
            for i in 0..n {
                for j in 0..n {
                    let dist = points[nearby[i]].distance_2d(&points[nearby[j]]);
                    a[i * size + j] = model.evaluate(dist);
                }
                // Lagrange multiplier row/column
                a[i * size + n] = 1.0;
                a[n * size + i] = 1.0;
            }
            a[n * size + n] = 0.0;

            // Fill RHS with variogram values to estimation point
            for i in 0..n {
                let target = Point3::new(x, y, 0.0);
                let dist = points[nearby[i]].distance_2d(&target);
                b[i] = model.evaluate(dist);
            }
            b[n] = 1.0;

            // Solve system using Gaussian elimination
            if let Some(weights) = solve_linear_system(&mut a, &mut b, size) {
                let mut z_est = 0.0;
                for i in 0..n {
                    z_est += weights[i] * points[nearby[i]].z;
                }
                data[row * width + col] = z_est;
            }
        }
    }

    InterpolatedGrid {
        width,
        height,
        cell_size,
        origin_x: bounds.0.x,
        origin_y: bounds.0.y,
        data,
        nodata: f64::NAN,
    }
}

/// Gaussian elimination for solving Ax = b.
fn solve_linear_system(a: &mut [f64], b: &mut [f64], n: usize) -> Option<Vec<f64>> {
    // Forward elimination with partial pivoting
    for col in 0..n {
        // Find pivot
        let mut max_val = a[col * n + col].abs();
        let mut max_row = col;
        for row in (col + 1)..n {
            let val = a[row * n + col].abs();
            if val > max_val {
                max_val = val;
                max_row = row;
            }
        }

        if max_val < 1e-12 {
            return None; // Singular
        }

        // Swap rows
        if max_row != col {
            for k in 0..n {
                a.swap(col * n + k, max_row * n + k);
            }
            b.swap(col, max_row);
        }

        // Eliminate
        for row in (col + 1)..n {
            let factor = a[row * n + col] / a[col * n + col];
            for k in col..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }

    // Back substitution
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        x[i] = sum / a[i * n + i];
    }

    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cloud() -> PointCloud {
        PointCloud::from_points(vec![
            Point3::new(0.0, 0.0, 10.0),
            Point3::new(1.0, 0.0, 12.0),
            Point3::new(0.0, 1.0, 11.0),
            Point3::new(1.0, 1.0, 13.0),
            Point3::new(0.5, 0.5, 15.0),
            Point3::new(2.0, 0.0, 8.0),
            Point3::new(0.0, 2.0, 9.0),
            Point3::new(2.0, 2.0, 7.0),
        ])
    }

    #[test]
    fn empirical_variogram_produces_bins() {
        let cloud = test_cloud();
        let bins = empirical_variogram(&cloud, 5, 3.0);
        assert!(!bins.is_empty());
        for bin in &bins {
            assert!(bin.semivariance >= 0.0);
            assert!(bin.count > 0);
        }
    }

    #[test]
    fn spherical_model_evaluation() {
        let model = VariogramModel::Spherical {
            nugget: 0.5,
            sill: 10.0,
            range: 5.0,
        };
        // At h=0, gamma=0
        assert!((model.evaluate(0.0) - 0.0).abs() < 1e-10);
        // At h=range, gamma=nugget+sill
        assert!((model.evaluate(5.0) - 10.5).abs() < 1e-10);
        // Beyond range, gamma=nugget+sill
        assert!((model.evaluate(10.0) - 10.5).abs() < 1e-10);
        // At h=range/2, partial
        let mid = model.evaluate(2.5);
        assert!(mid > 0.5 && mid < 10.5);
    }

    #[test]
    fn exponential_model_evaluation() {
        let model = VariogramModel::Exponential {
            nugget: 0.0,
            sill: 10.0,
            range: 5.0,
        };
        assert!((model.evaluate(0.0) - 0.0).abs() < 1e-10);
        // Approaches sill asymptotically
        let far = model.evaluate(50.0);
        assert!((far - 10.0).abs() < 0.1);
    }

    #[test]
    fn gaussian_model_evaluation() {
        let model = VariogramModel::Gaussian {
            nugget: 1.0,
            sill: 9.0,
            range: 5.0,
        };
        assert!((model.evaluate(0.0) - 0.0).abs() < 1e-10);
        let far = model.evaluate(50.0);
        assert!((far - 10.0).abs() < 0.1);
    }

    #[test]
    fn fit_spherical_model() {
        let cloud = test_cloud();
        let bins = empirical_variogram(&cloud, 5, 3.0);
        let model = VariogramModel::fit_spherical(&bins);
        match model {
            VariogramModel::Spherical {
                nugget,
                sill,
                range,
            } => {
                assert!(nugget >= 0.0);
                assert!(sill > 0.0);
                assert!(range > 0.0);
            }
            _ => panic!("Expected Spherical model"),
        }
    }

    #[test]
    fn ordinary_kriging_produces_grid() {
        let cloud = test_cloud();
        let model = VariogramModel::Spherical {
            nugget: 0.5,
            sill: 10.0,
            range: 3.0,
        };
        let grid = ordinary_kriging(&cloud, &model, 0.5, 5.0);
        assert!(grid.width > 0);
        assert!(grid.height > 0);
        // At least some cells should be interpolated
        let valid_count = grid.data.iter().filter(|v| !v.is_nan()).count();
        assert!(valid_count > 0);
    }

    #[test]
    fn solve_linear_system_basic() {
        // 2x + y = 5
        // x + 3y = 10
        let mut a = vec![2.0, 1.0, 1.0, 3.0];
        let mut b = vec![5.0, 10.0];
        let x = solve_linear_system(&mut a, &mut b, 2).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-10);
        assert!((x[1] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn solve_linear_system_singular() {
        let mut a = vec![1.0, 2.0, 2.0, 4.0];
        let mut b = vec![3.0, 6.0];
        let result = solve_linear_system(&mut a, &mut b, 2);
        assert!(result.is_none());
    }
}
