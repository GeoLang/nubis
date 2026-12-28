//! Nubis — Point cloud processing engine.
//!
//! LiDAR point cloud operations: classification, ground filtering,
//! thinning, spatial indexing, and statistics.

mod classification;
mod cloud;
mod error;
mod filter;
mod gaps;
mod geostatistics;
mod interpolation;
mod io;
mod normals;
mod octree;
mod scan;
mod scan_cleaning;
mod scan_raster;
mod spline;
mod stray_points;
mod voxels;

pub use classification::Classification;
pub use cloud::{Point3, PointCloud};
pub use error::Error;
pub use filter::{PmfParams, ground_filter_pmf, ground_filter_simple, thin_random, thin_voxel};
pub use geostatistics::{VariogramBin, VariogramModel, empirical_variogram, ordinary_kriging};
pub use interpolation::{
    GridWindow, InterpolatedGrid, idw_interpolation, idw_window, statistical_outlier_removal,
};
pub use io::{CloudStats, read_las, read_las_with_records, write_las, write_laz};
pub use las::Header as LasHeader;
pub use normals::estimate_normals;
pub use octree::Octree;
pub use scan::{CellGrid, MetresPerUnit, Scan};
pub use scan_cleaning::{CleanedScan, ColorsAt, ScanCleaning, StrayPoints};
pub use scan_raster::{
    CellStatistic, ComputedScanRaster, GroundPoints, ScanRaster, ScanRasterContent,
};
pub use spline::{SplineSettings, spline_with_tension};
