#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    #[error("{column} has {values} values for {locations} features")]
    ColumnLength {
        column: String,
        values: usize,
        locations: usize,
    },
    #[error(
        "feature {feature} is at {longitude}, {latitude}, which is not a longitude and latitude"
    )]
    NotGeographic {
        feature: usize,
        longitude: f64,
        latitude: f64,
    },
    #[error("{features} features have every value, and the limit is {limit}")]
    TooManyFeatures { features: usize, limit: usize },
    #[error("{features} features have every value, and at least {minimum} are needed")]
    TooFewFeatures { features: usize, minimum: usize },
    #[error("{column} is text, and this needs a number column")]
    TextColumn { column: String },
    #[error("{column} has the same value on every feature")]
    ConstantColumn { column: String },
    #[error("{column} has {values} different values, and a category can have at most {limit}")]
    TooManyCategories {
        column: String,
        values: usize,
        limit: usize,
    },
    #[error("pick at least one explanatory column")]
    NoExplanatoryColumns,
    #[error("the explanatory columns expand to {columns}, and the limit is {limit}")]
    TooManyColumns { columns: usize, limit: usize },
    #[error("{column} can be computed from the explanatory columns before it, so remove one")]
    DependentColumns { column: String },
    #[error("the explanatory columns give {column} exactly, so nothing is left to test")]
    ExactFit { column: String },
    #[error("the neighbour count must be at least 1")]
    NoNeighbours,
    #[error("the neighbour distance must be above 0")]
    NoNeighbourDistance,
    #[error("{features} features have no neighbour within the distance")]
    IsolatedFeatures { features: usize },
    #[error("{features} features have every other feature as a neighbour, so use fewer neighbours")]
    EveryFeatureIsNeighbour { features: usize },
    #[error("the features have over {limit} neighbour pairs, so use fewer neighbours")]
    TooManyPairs { limit: usize },
    #[error("Moran's I of {column} is the same for every arrangement of its values")]
    SameInEveryArrangement { column: String },
    #[error("the fixed bandwidth must be a distance above 0")]
    NoBandwidthDistance,
    #[error("the adaptive bandwidth must be a whole number from 1 to {features}")]
    BandwidthNotACount { features: usize },
    #[error(
        "the features around feature {feature} cannot be fitted on their own, so use a wider bandwidth or fewer columns"
    )]
    SingularLocalFit { feature: usize },
    #[error("the bandwidth leaves too few degrees of freedom, so use a wider one")]
    TooFewDegreesOfFreedom,
    #[error(
        "no bandwidth gives a fit at every feature, so remove a column, a category that clusters in space often causes this"
    )]
    NoUsableBandwidth,
    #[error("two result columns have the name {column}, so rename an explanatory column")]
    DuplicateResultColumn { column: String },
}
