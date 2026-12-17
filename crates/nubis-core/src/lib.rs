//! Nubis — Point cloud processing engine.
//!
//! LiDAR point cloud operations: classification, ground filtering,
//! thinning, spatial indexing, and statistics.

mod classification;
mod cloud;
mod error;
mod filter;
mod geostatistics;
mod interpolation;
mod io;
mod normals;
mod octree;

pub use classification::Classification;
pub use cloud::{Point3, PointCloud};
pub use error::Error;
pub use filter::{PmfParams, ground_filter_pmf, ground_filter_simple, thin_random, thin_voxel};
pub use geostatistics::{
    VariogramBin, VariogramModel, empirical_variogram, getis_ord_gi_star, ordinary_kriging,
};
pub use interpolation::{
    GridWindow, InterpolatedGrid, idw_interpolation, idw_window, statistical_outlier_removal,
};
pub use io::{CloudStats, LasEncoding, LasHeader, read_las, write_las, write_las_encoded};
pub use normals::estimate_normals;
pub use octree::Octree;
