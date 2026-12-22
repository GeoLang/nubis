mod autocorrelation;
mod bandwidth;
mod design;
mod error;
mod gwr;
mod neighbours;
mod ols;
mod table;

use serde::{Deserialize, Serialize};

pub use autocorrelation::{
    HotSpotReport, LocalMoranClass, LocalMoranReport, MoranReport, MoranTest, ValueRequest,
};
pub use bandwidth::{BandwidthCriterion, BandwidthKind, BandwidthSearch};
pub use design::CategoryReference;
pub use error::Error;
pub use gwr::{BandwidthChoice, GwrReport, GwrRequest, GwrVariable, KernelShape};
pub use neighbours::{DistanceKind, NeighbourRule};
pub use ols::{OlsReport, OlsRequest, OlsVariable};
pub use table::{Column, ColumnValues, FeatureLocations};

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum StatisticsRequest {
    Ols(OlsRequest),
    Gwr(GwrRequest),
    MoransI(ValueRequest),
    LocalMoransI(ValueRequest),
    GetisOrdGiStar(ValueRequest),
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum Report {
    Ols(OlsReport),
    Gwr(GwrReport),
    MoransI(MoranReport),
    LocalMoransI(LocalMoranReport),
    GetisOrdGiStar(HotSpotReport),
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum ResultValues {
    Numbers(Vec<Option<f64>>),
    LocalMoranClasses(Vec<Option<LocalMoranClass>>),
}

#[derive(Debug, Clone, Serialize)]
pub struct ResultColumn {
    pub name: String,
    pub values: ResultValues,
}

impl ResultColumn {
    fn numbers(name: &str, values: Vec<Option<f64>>) -> Self {
        Self {
            name: name.to_string(),
            values: ResultValues::Numbers(values),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct StatisticsResponse {
    pub columns: Vec<ResultColumn>,
    pub report: Report,
}

pub fn run(request: &StatisticsRequest, feature_limit: usize) -> Result<StatisticsResponse, Error> {
    match request {
        StatisticsRequest::Ols(request) => ols::fit(request, feature_limit),
        StatisticsRequest::Gwr(request) => gwr::fit(request, feature_limit),
        StatisticsRequest::MoransI(request) => autocorrelation::morans_i(request, feature_limit),
        StatisticsRequest::LocalMoransI(request) => {
            autocorrelation::local_morans_i(request, feature_limit)
        }
        StatisticsRequest::GetisOrdGiStar(request) => {
            autocorrelation::getis_ord_gi_star(request, feature_limit)
        }
    }
}
