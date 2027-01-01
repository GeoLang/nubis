use nubis_surfaces::Method;
use serde_json::{Value, from_value};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(getter_with_clone)]
#[derive(Debug)]
pub struct Refusal {
    #[wasm_bindgen(readonly)]
    pub reason: String,
    #[wasm_bindgen(readonly, js_name = "finestCellSize")]
    pub finest_cell_size: Option<f64>,
}

impl Refusal {
    fn because(reason: impl ToString) -> Refusal {
        Refusal {
            reason: reason.to_string(),
            finest_cell_size: None,
        }
    }
}

impl From<nubis_surfaces::Refusal> for Refusal {
    fn from(refusal: nubis_surfaces::Refusal) -> Refusal {
        Refusal {
            reason: refusal.reason,
            finest_cell_size: refusal.finest_cell_size,
        }
    }
}

#[wasm_bindgen]
pub struct Samples(nubis_surfaces::Samples);

#[wasm_bindgen]
impl Samples {
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(js_name = "longitudesLatitudesValues")] points: &[f64],
        method: &str,
    ) -> Result<Samples, Refusal> {
        let method: Method = from_value(Value::from(method)).map_err(Refusal::because)?;
        let (points, _) = points.as_chunks();
        Ok(Samples(nubis_surfaces::Samples::checked(points, method)?))
    }

    #[wasm_bindgen(getter)]
    pub fn count(&self) -> usize {
        self.0.count()
    }

    #[wasm_bindgen(getter)]
    pub fn epsg(&self) -> u32 {
        self.0.epsg()
    }

    #[wasm_bindgen(getter, js_name = "longitudesLatitudes")]
    pub fn places(&self) -> Vec<f64> {
        self.0.places().flatten().collect()
    }

    #[wasm_bindgen(js_name = "planSurface")]
    pub fn plan_surface(
        &self,
        #[wasm_bindgen(js_name = "utmPlaces")] utm_places: &[f64],
        #[wasm_bindgen(js_name = "cellSize")] cell_size: Option<f64>,
        #[wasm_bindgen(js_name = "mostCells")] most_cells: f64,
    ) -> Result<Surface, Refusal> {
        let (utm_places, _) = utm_places.as_chunks();
        let surface = nubis_surfaces::Surface::planned(&self.0, utm_places, cell_size, most_cells)?;
        Ok(Surface(surface))
    }
}

#[wasm_bindgen]
pub struct Surface(nubis_surfaces::Surface);

#[wasm_bindgen]
impl Surface {
    #[wasm_bindgen(getter)]
    pub fn columns(&self) -> usize {
        self.0.columns
    }

    #[wasm_bindgen(getter)]
    pub fn rows(&self) -> usize {
        self.0.rows
    }

    #[wasm_bindgen(getter, js_name = "cellSize")]
    pub fn cell_size(&self) -> f64 {
        self.0.cell_size
    }

    #[wasm_bindgen(getter)]
    pub fn west(&self) -> f64 {
        self.0.west
    }

    #[wasm_bindgen(getter)]
    pub fn north(&self) -> f64 {
        self.0.north()
    }

    #[wasm_bindgen(js_name = "computeRows")]
    pub fn compute_rows(
        &self,
        #[wasm_bindgen(js_name = "firstRow")] first_row: usize,
        #[wasm_bindgen(js_name = "rowCount")] row_count: usize,
    ) -> Result<Vec<f64>, Refusal> {
        let rows = first_row..first_row + row_count;
        self.0.compute_rows(rows).map_err(Refusal::because)
    }

    // json with the leave-one-out errors and the variogram
    pub fn checks(&self) -> Result<String, Refusal> {
        let checks = self.0.checks().map_err(Refusal::because)?;
        Ok(checks.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: [f64; 12] = [
        9.0, 47.0, 10.0, 9.001, 47.0, 20.0, 9.0, 47.001, 30.0, 9.001, 47.001, 60.0,
    ];

    #[test]
    fn flat_numbers_become_a_surface_with_its_grid_and_checks() {
        let samples = Samples::new(&SQUARE, "inverse_distance").unwrap();
        assert_eq!((samples.count(), samples.epsg()), (4, 32632));
        assert_eq!(samples.places()[2..4], [9.001, 47.0]);
        let corners = [0.0, 0.0, 100.0, 0.0, 0.0, 100.0, 100.0, 100.0];
        let surface = samples.plan_surface(&corners, Some(10.0), 1e6).unwrap();
        assert_eq!((surface.columns(), surface.rows()), (10, 10));
        assert_eq!((surface.west(), surface.north()), (0.0, 100.0));
        let cells = surface.compute_rows(0, 10).unwrap();
        // the first row is the northern one
        assert!((cells[0] - 30.0).abs() < 1.0, "{}", cells[0]);
        assert_eq!(surface.compute_rows(4, 2).unwrap(), cells[40..60]);
        let checks: Value = serde_json::from_str(&surface.checks().unwrap()).unwrap();
        assert_eq!(checks["method"], "inverse_distance");
        assert_eq!(checks["points"], 4);
    }

    #[test]
    fn too_many_cells_are_refused_with_the_finest_cell_size() {
        let samples = Samples::new(&SQUARE, "spline").unwrap();
        let corners = [0.0, 0.0, 100.0, 0.0, 0.0, 100.0, 100.0, 100.0];
        let refusal = samples
            .plan_surface(&corners, Some(1.0), 100.0)
            .err()
            .unwrap();
        assert_eq!(refusal.finest_cell_size, Some(10.0));
        assert!(Samples::new(&SQUARE, "kriging").is_err());
    }
}
