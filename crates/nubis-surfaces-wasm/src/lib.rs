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

    #[wasm_bindgen(js_name = "computeSurface")]
    pub fn compute_surface(
        &self,
        #[wasm_bindgen(js_name = "utmPlaces")] utm_places: &[f64],
        #[wasm_bindgen(js_name = "cellSize")] cell_size: Option<f64>,
        #[wasm_bindgen(js_name = "mostCells")] most_cells: f64,
    ) -> Result<ComputedSurface, Refusal> {
        let (utm_places, _) = utm_places.as_chunks();
        let surface = nubis_surfaces::Surface::planned(&self.0, utm_places, cell_size, most_cells)?;
        let computed = surface.compute().map_err(Refusal::because)?;
        Ok(ComputedSurface {
            cells: computed.cells,
            summary: computed.summary.to_string(),
            columns: surface.columns,
            rows: surface.rows,
            cell_size: surface.cell_size,
            west: surface.west,
            north: surface.north(),
        })
    }
}

#[wasm_bindgen]
pub struct ComputedSurface {
    cells: Vec<f64>,
    #[wasm_bindgen(readonly, getter_with_clone)]
    pub summary: String,
    #[wasm_bindgen(readonly)]
    pub columns: usize,
    #[wasm_bindgen(readonly)]
    pub rows: usize,
    #[wasm_bindgen(readonly, js_name = "cellSize")]
    pub cell_size: f64,
    #[wasm_bindgen(readonly)]
    pub west: f64,
    #[wasm_bindgen(readonly)]
    pub north: f64,
}

#[wasm_bindgen]
impl ComputedSurface {
    #[wasm_bindgen(js_name = "takeCells")]
    pub fn take_cells(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.cells)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: [f64; 12] = [
        9.0, 47.0, 10.0, 9.001, 47.0, 20.0, 9.0, 47.001, 30.0, 9.001, 47.001, 60.0,
    ];

    #[test]
    fn flat_numbers_become_a_surface_with_its_grid_and_summary() {
        let samples = Samples::new(&SQUARE, "inverse_distance").unwrap();
        assert_eq!((samples.count(), samples.epsg()), (4, 32632));
        assert_eq!(samples.places()[2..4], [9.001, 47.0]);
        let corners = [0.0, 0.0, 100.0, 0.0, 0.0, 100.0, 100.0, 100.0];
        let mut surface = samples.compute_surface(&corners, Some(10.0), 1e6).unwrap();
        assert_eq!((surface.columns, surface.rows), (10, 10));
        assert_eq!((surface.west, surface.north), (0.0, 100.0));
        let cells = surface.take_cells();
        // the first row is the northern one
        assert!((cells[0] - 30.0).abs() < 1.0, "{}", cells[0]);
        let summary: Value = serde_json::from_str(&surface.summary).unwrap();
        assert_eq!(summary["surface"]["method"], "inverse_distance");
        assert_eq!(summary["surface"]["points"], 4);
    }

    #[test]
    fn too_many_cells_are_refused_with_the_finest_cell_size() {
        let samples = Samples::new(&SQUARE, "spline").unwrap();
        let corners = [0.0, 0.0, 100.0, 0.0, 0.0, 100.0, 100.0, 100.0];
        let refusal = samples
            .compute_surface(&corners, Some(1.0), 100.0)
            .err()
            .unwrap();
        assert_eq!(refusal.finest_cell_size, Some(10.0));
        assert!(Samples::new(&SQUARE, "kriging").is_err());
    }
}
