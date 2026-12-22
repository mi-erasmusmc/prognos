//! Compiled Rust extension module for prognos sparse matrix and evaluation kernels.

mod concordance;
mod csr;
mod metrics;
mod parquet_fast;
mod pcg64;
mod preprocess;
mod simd;
mod spmv;

use pyo3::prelude::*;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<csr::CsrStreamBuilder>()?;
    m.add_class::<csr::CovariateSummaryAccumulator>()?;
    m.add_class::<csr::PresentCountsAccumulator>()?;
    m.add_class::<csr::ParquetColumnStatsAccumulator>()?;
    m.add_class::<csr::CscBandStreamer>()?;
    m.add_class::<csr::ParquetLinearDotAccumulator>()?;
    m.add_class::<csr::ConceptExpander>()?;
    m.add_function(wrap_pyfunction!(parquet_fast::parquet_covariate_summary, m)?)?;
    m.add_function(wrap_pyfunction!(parquet_fast::parquet_multi_fold_stats, m)?)?;
    m.add_function(wrap_pyfunction!(parquet_fast::parquet_stream_csc_bands, m)?)?;
    m.add_function(wrap_pyfunction!(parquet_fast::parquet_linear_dot, m)?)?;
    m.add_function(wrap_pyfunction!(parquet_fast::parquet_build_csr, m)?)?;
    m.add_function(wrap_pyfunction!(csr::filter_csr_columns, m)?)?;
    m.add_function(wrap_pyfunction!(csr::take_csr_rows, m)?)?;
    m.add_function(wrap_pyfunction!(csr::scale_csr_data, m)?)?;
    m.add_function(wrap_pyfunction!(csr::normalize_max_csr, m)?)?;
    m.add_function(wrap_pyfunction!(csr::covariate_summary_csr, m)?)?;
    m.add_function(wrap_pyfunction!(csr::build_csr_from_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(csr::prepare_csr_dense_zeros, m)?)?;
    m.add_function(wrap_pyfunction!(csr::csr_to_csc_chunk, m)?)?;
    m.add_function(wrap_pyfunction!(csr::present_counts_csr, m)?)?;
    m.add_function(wrap_pyfunction!(csr::remap_covariates_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(csr::unique_int64_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(csr::map_int64_chunks_to_ids, m)?)?;
    m.add_function(wrap_pyfunction!(csr::filter_row_key_by_flag, m)?)?;
    m.add_function(wrap_pyfunction!(csr::sort_covariates_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(csr::csr_finite_and_indicators, m)?)?;
    m.add_function(wrap_pyfunction!(csr::build_ancestor_csr, m)?)?;
    m.add_function(wrap_pyfunction!(csr::pack_flag_columns, m)?)?;
    m.add_function(wrap_pyfunction!(csr::partition_concept_base, m)?)?;
    m.add_function(wrap_pyfunction!(csr::expand_concept_bucket, m)?)?;
    m.add_function(wrap_pyfunction!(concordance::build_concordance_native, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::binary_metrics_weighted, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::binary_bootstrap_batch, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::binary_bootstrap_pcg64, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::smoothed_calibration_weighted, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::survival_metrics_weighted, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::survival_bootstrap_batch, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::survival_bootstrap_pcg64, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::argsort_f64_stable, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::build_survival_grid_brier, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::build_binary_step0_cache, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::binary_point_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::build_cloglog_rows_native, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::survival_point_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::survival_decile_calibration, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess::remove_redundant_csr, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess::find_duplicate_columns_csr, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess::robust_scale_csr, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess::impute_csr, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess::log_transform_csr, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess::fit_presence_indicators_csr, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess::apply_presence_indicators_csr, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess::fit_quantile_splines_csr, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess::apply_quantile_splines_csr, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess::screen_interactions_csr, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess::apply_pairwise_products_csr, m)?)?;
    m.add_function(wrap_pyfunction!(simd::simd_tier, m)?)?;
    m.add_function(wrap_pyfunction!(spmv::csr_matvec_f64, m)?)?;
    m.add_function(wrap_pyfunction!(spmv::csr_rmatvec_f64, m)?)?;
    Ok(())
}
