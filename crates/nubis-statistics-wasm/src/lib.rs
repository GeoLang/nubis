use nubis_statistics::StatisticsRequest;
use wasm_bindgen::prelude::*;

const FEATURE_LIMIT: usize = 20_000;
const GWR_FEATURE_LIMIT: usize = 5_000;

#[wasm_bindgen(js_name = "runStatistics")]
pub fn wasm_run_statistics(request_json: &str) -> Result<String, JsError> {
    let request = serde_json::from_str(request_json)?;
    let feature_limit = match request {
        StatisticsRequest::Gwr(_) => GWR_FEATURE_LIMIT,
        _ => FEATURE_LIMIT,
    };
    let response = nubis_statistics::run(&request, feature_limit)?;
    Ok(serde_json::to_string(&response)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_json_request_returns_a_json_response() {
        let response = wasm_run_statistics(
            r#"{
                "method": "ols",
                "locations": {
                    "coordinates": [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]],
                    "distance": "planar"
                },
                "neighbours": { "nearest": 1 },
                "dependent": { "name": "y", "numbers": [2, 4, 5, 4, 5] },
                "explanatory": [{ "name": "x", "numbers": [1, 2, 3, 4, 5] }]
            }"#,
        )
        .unwrap();
        let response: serde_json::Value = serde_json::from_str(&response).unwrap();
        let slope = &response["report"]["variables"][1];
        assert_eq!(slope["name"], "x");
        assert!((slope["coefficient"].as_f64().unwrap() - 0.6).abs() < 1e-12);
        let residuals = response["columns"]
            .as_array()
            .unwrap()
            .iter()
            .find(|column| column["name"] == "ols_residual")
            .unwrap();
        assert_eq!(residuals["values"].as_array().unwrap().len(), 5);
    }
}
