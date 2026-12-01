//! Parallel low-level Rust Parquet readers bypassing PyArrow for scale-tier pipelines.
//!
//! Uses `parquet`'s zero-Arrow column readers (`SerializedFileReader<File>` with concurrent
//! `pread` per row group via Rayon) to stream flat sorted `(row_id, covariate_id, value)`
//! Parquet files with bounded cache-resident buffers (~1.5 MB/worker) and exact seam stitching
//! across row-group boundaries. Returns `None` cleanly on any unsupported schema, null,
//! non-finite value, directory dataset, or unsorted input so callers fall back to PyArrow/CSR.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
#[cfg(not(unix))]
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use bytes::Bytes;
use numpy::{PyArray1, PyReadonlyArray1};
use parquet::basic::{ConvertedType, LogicalType, Type as PhysicalType};
use parquet::column::reader::{ColumnReader, ColumnReaderImpl};
use parquet::data_type::{DoubleType, FloatType, Int32Type, Int64Type};
use parquet::file::metadata::ParquetMetaData;
use parquet::file::reader::{ChunkReader, FileReader, Length, SerializedFileReader};
use parquet::file::statistics::Statistics;
use parquet::schema::types::ColumnDescriptor;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::csr::{
    canonical_cell_f32, canonical_cell_f64, canonicalize_csr_buffers, cell_is_present, cow_slice,
    finish_csr_empty, finish_csr_output_typed, local_hist_workers, reduce_u32_histograms_into,
    CscBandStreamer, CsrData, CsrIndex, CsrIndices, CsrVal, EncodedCell, FastLookup, PendingCell,
    SegMeta,
};

const RG_BATCH: usize = 65_536;

/// Thread-safe `ChunkReader` that never shares an OS seek offset across Rayon workers.
///
/// On Unix, each `get_read` uses lock-free positional `pread` (`FileExt::read_at`) on a single
/// `Arc<File>`. On other platforms, each reader opens an independent file handle.
struct ConcurrentFile {
    #[cfg(unix)]
    file: Arc<File>,
    #[cfg(not(unix))]
    path: Arc<PathBuf>,
    len: u64,
}

impl ConcurrentFile {
    fn open(path: &Path) -> io::Result<Self> {
        let meta = std::fs::metadata(path)?;
        let len = meta.len();
        #[cfg(unix)]
        {
            let file = File::open(path)?;
            Ok(Self {
                file: Arc::new(file),
                len,
            })
        }
        #[cfg(not(unix))]
        {
            let _ = File::open(path)?;
            Ok(Self {
                path: Arc::new(PathBuf::from(path)),
                len,
            })
        }
    }
}

#[cfg(unix)]
struct PreadSlice {
    file: Arc<File>,
    pos: u64,
    end: u64,
}

#[cfg(unix)]
impl Read for PreadSlice {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        use std::os::unix::fs::FileExt;
        if self.pos >= self.end {
            return Ok(0);
        }
        let max_len = (self.end - self.pos).min(buf.len() as u64) as usize;
        loop {
            match self.file.read_at(&mut buf[..max_len], self.pos) {
                Ok(n) => {
                    self.pos += n as u64;
                    return Ok(n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }
}

impl Length for ConcurrentFile {
    fn len(&self) -> u64 {
        self.len
    }
}

impl ChunkReader for ConcurrentFile {
    #[cfg(unix)]
    type T = PreadSlice;
    #[cfg(not(unix))]
    type T = io::Take<File>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        #[cfg(unix)]
        {
            Ok(PreadSlice {
                file: Arc::clone(&self.file),
                pos: start,
                end: self.len,
            })
        }
        #[cfg(not(unix))]
        {
            use std::io::Seek;
            let mut f = File::open(&*self.path)?;
            f.seek(io::SeekFrom::Start(start))?;
            Ok(f.take(self.len.saturating_sub(start)))
        }
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        let mut buf = vec![0u8; length];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let mut off = 0usize;
            while off < length {
                let n = match self.file.read_at(&mut buf[off..], start + off as u64) {
                    Ok(n) => n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e.into()),
                };
                if n == 0 {
                    return Err(parquet::errors::ParquetError::EOF(
                        "unexpected EOF in ConcurrentFile::get_bytes".to_string(),
                    ));
                }
                off += n;
            }
        }
        #[cfg(not(unix))]
        {
            use std::io::Seek;
            let mut f = File::open(&*self.path)?;
            f.seek(io::SeekFrom::Start(start))?;
            f.read_exact(&mut buf)?;
        }
        Ok(Bytes::from(buf))
    }
}

#[derive(Clone, Copy)]
struct ParquetCols {
    row_idx: usize,
    col_idx: usize,
    val_idx: usize,
    row_nullable: bool,
    col_nullable: bool,
    val_nullable: bool,
}

fn is_supported_int_col(col: &ColumnDescriptor) -> bool {
    if !matches!(col.physical_type(), PhysicalType::INT32 | PhysicalType::INT64) {
        return false;
    }
    match col.logical_type() {
        Some(LogicalType::Integer {
            bit_width,
            is_signed,
        }) => is_signed || bit_width <= 16,
        Some(_) => false,
        None => matches!(
            col.converted_type(),
            ConvertedType::NONE
                | ConvertedType::INT_8
                | ConvertedType::INT_16
                | ConvertedType::INT_32
                | ConvertedType::INT_64
                | ConvertedType::UINT_8
                | ConvertedType::UINT_16
        ),
    }
}

fn is_supported_val_col(col: &ColumnDescriptor) -> bool {
    match col.physical_type() {
        PhysicalType::FLOAT | PhysicalType::DOUBLE => {
            col.logical_type().is_none() && col.converted_type() == ConvertedType::NONE
        }
        PhysicalType::INT32 | PhysicalType::INT64 => is_supported_int_col(col),
        _ => false,
    }
}

fn open_covariate_parquet(path: &str) -> Option<(SerializedFileReader<ConcurrentFile>, ParquetCols)> {
    let p = Path::new(path);
    if !p.is_file() {
        return None;
    }
    let file = ConcurrentFile::open(p).ok()?;
    let reader = SerializedFileReader::new(file).ok()?;
    let schema = reader.metadata().file_metadata().schema_descr();
    let mut row_idx = None;
    let mut col_idx = None;
    let mut val_idx = None;
    let mut row_nullable = true;
    let mut col_nullable = true;
    let mut val_nullable = true;

    for i in 0..schema.num_columns() {
        let col = schema.column(i);
        if col.path().parts().len() != 1 || col.max_rep_level() != 0 {
            continue;
        }
        let name = col.name();
        let nullable = col.max_def_level() > 0;
        match name {
            "row_id" => {
                if !is_supported_int_col(col.as_ref()) {
                    return None;
                }
                row_idx = Some(i);
                row_nullable = nullable;
            }
            "covariate_id" => {
                if !is_supported_int_col(col.as_ref()) {
                    return None;
                }
                col_idx = Some(i);
                col_nullable = nullable;
            }
            "value" => {
                if !is_supported_val_col(col.as_ref()) {
                    return None;
                }
                val_idx = Some(i);
                val_nullable = nullable;
            }
            _ => {}
        }
    }

    Some((
        reader,
        ParquetCols {
            row_idx: row_idx?,
            col_idx: col_idx?,
            val_idx: val_idx?,
            row_nullable,
            col_nullable,
            val_nullable,
        },
    ))
}

fn row_group_overlaps(
    meta: &ParquetMetaData,
    rg_idx: usize,
    row_col_idx: usize,
    min_row: i64,
    max_row: i64,
) -> bool {
    let Some(stats) = meta.row_group(rg_idx).column(row_col_idx).statistics() else {
        return true;
    };
    match stats {
        Statistics::Int32(s) => {
            if let (Some(&lo), Some(&hi)) = (s.min_opt(), s.max_opt()) {
                i64::from(hi) >= min_row && i64::from(lo) <= max_row
            } else {
                true
            }
        }
        Statistics::Int64(s) => {
            if let (Some(&lo), Some(&hi)) = (s.min_opt(), s.max_opt()) {
                hi >= min_row && lo <= max_row
            } else {
                true
            }
        }
        _ => true,
    }
}

enum IntColReader {
    I32 {
        reader: ColumnReaderImpl<Int32Type>,
        raw: Vec<i32>,
        defs: Vec<i16>,
        nullable: bool,
    },
    I64 {
        reader: ColumnReaderImpl<Int64Type>,
        raw: Vec<i64>,
        defs: Vec<i16>,
        nullable: bool,
    },
}

impl IntColReader {
    fn from_reader(cr: ColumnReader, nullable: bool) -> Option<Self> {
        match cr {
            ColumnReader::Int32ColumnReader(reader) => Some(Self::I32 {
                reader,
                raw: Vec::with_capacity(RG_BATCH),
                defs: Vec::new(),
                nullable,
            }),
            ColumnReader::Int64ColumnReader(reader) => Some(Self::I64 {
                reader,
                raw: Vec::with_capacity(RG_BATCH),
                defs: Vec::new(),
                nullable,
            }),
            _ => None,
        }
    }

    fn read_batch(&mut self, out: &mut Vec<i64>) -> Option<usize> {
        out.clear();
        match self {
            Self::I32 {
                reader,
                raw,
                defs,
                nullable,
            } => {
                raw.clear();
                defs.clear();
                let def_opt = if *nullable { Some(defs) } else { None };
                let (recs, vals, _lvls) = reader.read_records(RG_BATCH, def_opt, None, raw).ok()?;
                if vals != recs {
                    return None;
                }
                out.extend(raw.iter().map(|&x| i64::from(x)));
                Some(recs)
            }
            Self::I64 {
                reader,
                raw,
                defs,
                nullable,
            } => {
                raw.clear();
                defs.clear();
                let def_opt = if *nullable { Some(defs) } else { None };
                let (recs, vals, _lvls) = reader.read_records(RG_BATCH, def_opt, None, raw).ok()?;
                if vals != recs {
                    return None;
                }
                out.extend_from_slice(raw);
                Some(recs)
            }
        }
    }
}

enum ValColReader {
    I32 {
        reader: ColumnReaderImpl<Int32Type>,
        raw: Vec<i32>,
        defs: Vec<i16>,
        nullable: bool,
    },
    I64 {
        reader: ColumnReaderImpl<Int64Type>,
        raw: Vec<i64>,
        defs: Vec<i16>,
        nullable: bool,
    },
    F32 {
        reader: ColumnReaderImpl<FloatType>,
        raw: Vec<f32>,
        defs: Vec<i16>,
        nullable: bool,
    },
    F64 {
        reader: ColumnReaderImpl<DoubleType>,
        raw: Vec<f64>,
        defs: Vec<i16>,
        nullable: bool,
    },
}

impl ValColReader {
    fn from_reader(cr: ColumnReader, nullable: bool) -> Option<Self> {
        match cr {
            ColumnReader::Int32ColumnReader(reader) => Some(Self::I32 {
                reader,
                raw: Vec::with_capacity(RG_BATCH),
                defs: Vec::new(),
                nullable,
            }),
            ColumnReader::Int64ColumnReader(reader) => Some(Self::I64 {
                reader,
                raw: Vec::with_capacity(RG_BATCH),
                defs: Vec::new(),
                nullable,
            }),
            ColumnReader::FloatColumnReader(reader) => Some(Self::F32 {
                reader,
                raw: Vec::with_capacity(RG_BATCH),
                defs: Vec::new(),
                nullable,
            }),
            ColumnReader::DoubleColumnReader(reader) => Some(Self::F64 {
                reader,
                raw: Vec::with_capacity(RG_BATCH),
                defs: Vec::new(),
                nullable,
            }),
            _ => None,
        }
    }

    fn read_batch(&mut self, out: &mut Vec<f64>) -> Option<usize> {
        out.clear();
        match self {
            Self::I32 {
                reader,
                raw,
                defs,
                nullable,
            } => {
                raw.clear();
                defs.clear();
                let def_opt = if *nullable { Some(defs) } else { None };
                let (recs, vals, _lvls) = reader.read_records(RG_BATCH, def_opt, None, raw).ok()?;
                if vals != recs {
                    return None;
                }
                out.extend(raw.iter().map(|&x| f64::from(x)));
                Some(recs)
            }
            Self::I64 {
                reader,
                raw,
                defs,
                nullable,
            } => {
                raw.clear();
                defs.clear();
                let def_opt = if *nullable { Some(defs) } else { None };
                let (recs, vals, _lvls) = reader.read_records(RG_BATCH, def_opt, None, raw).ok()?;
                if vals != recs {
                    return None;
                }
                out.extend(raw.iter().map(|&x| x as f64));
                Some(recs)
            }
            Self::F32 {
                reader,
                raw,
                defs,
                nullable,
            } => {
                raw.clear();
                defs.clear();
                let def_opt = if *nullable { Some(defs) } else { None };
                let (recs, vals, _lvls) = reader.read_records(RG_BATCH, def_opt, None, raw).ok()?;
                if vals != recs {
                    return None;
                }
                out.extend(raw.iter().map(|&x| f64::from(x)));
                Some(recs)
            }
            Self::F64 {
                reader,
                raw,
                defs,
                nullable,
            } => {
                raw.clear();
                defs.clear();
                let def_opt = if *nullable { Some(defs) } else { None };
                let (recs, vals, _lvls) = reader.read_records(RG_BATCH, def_opt, None, raw).ok()?;
                if vals != recs {
                    return None;
                }
                out.extend_from_slice(raw);
                Some(recs)
            }
        }
    }

    fn read_batch_f32(&mut self, out: &mut Vec<f32>) -> Option<usize> {
        out.clear();
        match self {
            Self::I32 {
                reader,
                raw,
                defs,
                nullable,
            } => {
                raw.clear();
                defs.clear();
                let def_opt = if *nullable { Some(defs) } else { None };
                let (recs, vals, _lvls) = reader.read_records(RG_BATCH, def_opt, None, raw).ok()?;
                if vals != recs {
                    return None;
                }
                out.extend(raw.iter().map(|&x| x as f32));
                Some(recs)
            }
            Self::I64 {
                reader,
                raw,
                defs,
                nullable,
            } => {
                raw.clear();
                defs.clear();
                let def_opt = if *nullable { Some(defs) } else { None };
                let (recs, vals, _lvls) = reader.read_records(RG_BATCH, def_opt, None, raw).ok()?;
                if vals != recs {
                    return None;
                }
                out.extend(raw.iter().map(|&x| x as f32));
                Some(recs)
            }
            Self::F32 {
                reader,
                raw,
                defs,
                nullable,
            } => {
                raw.clear();
                defs.clear();
                let def_opt = if *nullable { Some(defs) } else { None };
                let (recs, vals, _lvls) = reader.read_records(RG_BATCH, def_opt, None, raw).ok()?;
                if vals != recs {
                    return None;
                }
                out.extend_from_slice(raw);
                Some(recs)
            }
            Self::F64 {
                reader,
                raw,
                defs,
                nullable,
            } => {
                raw.clear();
                defs.clear();
                let def_opt = if *nullable { Some(defs) } else { None };
                let (recs, vals, _lvls) = reader.read_records(RG_BATCH, def_opt, None, raw).ok()?;
                if vals != recs {
                    return None;
                }
                out.extend(raw.iter().map(|&x| x as f32));
                Some(recs)
            }
        }
    }
}

struct RowGroupSeam {
    first_rp: i32,
    last_rp: i32,
    head_cells: Vec<PendingCell>,
    tail_cells: Vec<PendingCell>,
    ok: bool,
}

impl RowGroupSeam {
    fn failed() -> Self {
        Self {
            first_rp: -1,
            last_rp: -1,
            head_cells: Vec::new(),
            tail_cells: Vec::new(),
            ok: false,
        }
    }

    fn empty() -> Self {
        Self {
            first_rp: -1,
            last_rp: -1,
            head_cells: Vec::new(),
            tail_cells: Vec::new(),
            ok: true,
        }
    }
}

/// Stream a single row group, emitting strictly interior rows (`first_rp < rp < last_rp`)
/// directly to `on_interior` while returning the boundary rows (`head_cells`, `tail_cells`)
/// for exact seam stitching across adjacent row groups.
#[allow(clippy::too_many_arguments)]
fn scan_row_group_cells<F>(
    reader: &SerializedFileReader<ConcurrentFile>,
    rg_idx: usize,
    cols: ParquetCols,
    row_lookup: &FastLookup,
    col_lookup: &FastLookup,
    cast_f32: bool,
    mut on_interior: F,
) -> RowGroupSeam
where
    F: FnMut(PendingCell) -> bool,
{
    let Ok(rg) = reader.get_row_group(rg_idx) else {
        return RowGroupSeam::failed();
    };
    let (Ok(rcr), Ok(ccr), Ok(vcr)) = (
        rg.get_column_reader(cols.row_idx),
        rg.get_column_reader(cols.col_idx),
        rg.get_column_reader(cols.val_idx),
    ) else {
        return RowGroupSeam::failed();
    };
    let (Some(mut r_col), Some(mut c_col), Some(mut v_col)) = (
        IntColReader::from_reader(rcr, cols.row_nullable),
        IntColReader::from_reader(ccr, cols.col_nullable),
        ValColReader::from_reader(vcr, cols.val_nullable),
    ) else {
        return RowGroupSeam::failed();
    };

    let mut r_buf: Vec<i64> = Vec::with_capacity(RG_BATCH);
    let mut c_buf: Vec<i64> = Vec::with_capacity(RG_BATCH);
    let mut v_buf: Vec<f64> = Vec::with_capacity(RG_BATCH);

    let mut first_rp = -1_i32;
    let mut head_cells: Vec<PendingCell> = Vec::new();
    let mut cur_row_rp = -1_i32;
    let mut cur_row_cells: Vec<PendingCell> = Vec::new();
    let mut has_last_r = false;
    let mut last_raw_r = 0_i64;
    let mut last_rp = -1_i32;

    loop {
        let (Some(rn), Some(cn), Some(vn)) = (
            r_col.read_batch(&mut r_buf),
            c_col.read_batch(&mut c_buf),
            v_col.read_batch(&mut v_buf),
        ) else {
            return RowGroupSeam::failed();
        };
        if rn != cn || cn != vn {
            return RowGroupSeam::failed();
        }
        if rn == 0 {
            break;
        }
        for i in 0..rn {
            let raw_r = r_buf[i];
            let rp = if has_last_r && raw_r == last_raw_r {
                last_rp
            } else {
                let found = row_lookup.get(raw_r);
                has_last_r = true;
                last_raw_r = raw_r;
                last_rp = found;
                found
            };
            if rp < 0 {
                continue;
            }
            let cp = col_lookup.get(c_buf[i]);
            if cp < 0 {
                continue;
            }
            let raw_val = v_buf[i];
            let val = if cast_f32 {
                f64::from(raw_val as f32)
            } else {
                raw_val
            };
            if !val.is_finite() {
                return RowGroupSeam::failed();
            }

            if cur_row_rp < 0 {
                cur_row_rp = rp;
                cur_row_cells.push(PendingCell::new(raw_r, rp, cp, val));
            } else if rp == cur_row_rp {
                let last_cell = cur_row_cells.last_mut().expect("non-empty row");
                if cp < last_cell.cp {
                    return RowGroupSeam::failed();
                }
                if cp == last_cell.cp {
                    last_cell.merge(val);
                } else {
                    cur_row_cells.push(PendingCell::new(raw_r, rp, cp, val));
                }
            } else if rp < cur_row_rp {
                return RowGroupSeam::failed();
            } else {
                // Finished cur_row_rp; either stash as head_cells or emit as interior row.
                if first_rp < 0 {
                    first_rp = cur_row_rp;
                    std::mem::swap(&mut head_cells, &mut cur_row_cells);
                } else {
                    for cell in cur_row_cells.drain(..) {
                        if !on_interior(cell) {
                            return RowGroupSeam::failed();
                        }
                    }
                }
                cur_row_rp = rp;
                cur_row_cells.push(PendingCell::new(raw_r, rp, cp, val));
            }
        }
    }

    if cur_row_rp < 0 {
        return RowGroupSeam::empty();
    }
    if first_rp < 0 {
        // Entire row group contained only one distinct matched row.
        RowGroupSeam {
            first_rp: cur_row_rp,
            last_rp: cur_row_rp,
            head_cells: cur_row_cells,
            tail_cells: Vec::new(),
            ok: true,
        }
    } else {
        RowGroupSeam {
            first_rp,
            last_rp: cur_row_rp,
            head_cells,
            tail_cells: cur_row_cells,
            ok: true,
        }
    }
}

struct SeamStitcher {
    carry_rp: i32,
    carry_cells: Vec<PendingCell>,
}

impl SeamStitcher {
    fn new() -> Self {
        Self {
            carry_rp: -1,
            carry_cells: Vec::new(),
        }
    }

    fn merge_same_row(&mut self, incoming: Vec<PendingCell>) -> bool {
        if incoming.is_empty() {
            return true;
        }
        let mut iter = incoming.into_iter();
        if let Some(first) = iter.next() {
            if let Some(last) = self.carry_cells.last_mut() {
                if first.cp < last.cp {
                    return false;
                }
                if first.cp == last.cp {
                    last.sum += first.sum;
                    last.nonzero |= first.nonzero;
                    last.dup = true;
                } else {
                    self.carry_cells.push(first);
                }
            } else {
                self.carry_cells.push(first);
            }
        }
        self.carry_cells.extend(iter);
        true
    }

    /// Advance the seam stitcher by one row group.
    ///
    /// Returns ``None`` if rows or columns are out of order; otherwise returns
    /// ``(cells_before_interior, emit_interior)`` where ``cells_before_interior`` must be
    /// emitted strictly before the row group's interior payload.
    fn step(&mut self, seam: RowGroupSeam) -> Option<(Vec<PendingCell>, bool)> {
        if !seam.ok {
            return None;
        }
        if seam.first_rp < 0 {
            return Some((Vec::new(), false));
        }
        if self.carry_rp >= 0 {
            if seam.first_rp < self.carry_rp {
                return None;
            }
            if seam.first_rp == self.carry_rp {
                if !self.merge_same_row(seam.head_cells) {
                    return None;
                }
                if seam.last_rp == seam.first_rp {
                    return Some((Vec::new(), false));
                }
                let before = std::mem::take(&mut self.carry_cells);
                self.carry_rp = seam.last_rp;
                self.carry_cells = seam.tail_cells;
                return Some((before, true));
            }
            let mut before = std::mem::take(&mut self.carry_cells);
            self.carry_rp = -1;
            if seam.last_rp == seam.first_rp {
                self.carry_rp = seam.first_rp;
                self.carry_cells = seam.head_cells;
                return Some((before, false));
            }
            before.extend(seam.head_cells);
            self.carry_rp = seam.last_rp;
            self.carry_cells = seam.tail_cells;
            return Some((before, true));
        }

        if seam.last_rp == seam.first_rp {
            self.carry_rp = seam.first_rp;
            self.carry_cells = seam.head_cells;
            Some((Vec::new(), false))
        } else {
            self.carry_rp = seam.last_rp;
            self.carry_cells = seam.tail_cells;
            Some((seam.head_cells, true))
        }
    }

    fn finish(&mut self) -> Vec<PendingCell> {
        if self.carry_rp >= 0 {
            self.carry_rp = -1;
            std::mem::take(&mut self.carry_cells)
        } else {
            Vec::new()
        }
    }
}

fn target_row_bounds(row_ids: &[i64]) -> Option<(i64, i64)> {
    let mut lo = i64::MAX;
    let mut hi = i64::MIN;
    for &r in row_ids {
        if r < lo {
            lo = r;
        }
        if r > hi {
            hi = r;
        }
    }
    if lo <= hi {
        Some((lo, hi))
    } else {
        None
    }
}

/// Execute ``f(use_par)`` inside a single bounded Rayon pool (built once per pass, not per chunk).
fn with_bounded_pool<T: Send>(max_threads: usize, f: impl FnOnce(bool) -> T + Send) -> T {
    let cur = rayon::current_num_threads().max(1);
    let target = max_threads.clamp(1, cur);
    if target <= 1 {
        return f(false);
    }
    if target >= cur {
        return f(true);
    }
    if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(target).build() {
        pool.install(|| f(true))
    } else {
        f(true)
    }
}

/// Parallel Rust Parquet covariate summary (replaces PyArrow `iter_batches` + serial accumulator).
#[pyfunction]
#[allow(clippy::type_complexity)]
#[pyo3(signature = (path, row_ids, outcome, covariate_ids, is_binary, max_threads = 16))]
pub(crate) fn parquet_covariate_summary<'py>(
    py: Python<'py>,
    path: String,
    row_ids: PyReadonlyArray1<'_, i64>,
    outcome: PyReadonlyArray1<'_, bool>,
    covariate_ids: PyReadonlyArray1<'_, i64>,
    is_binary: PyReadonlyArray1<'_, bool>,
    max_threads: usize,
) -> PyResult<
    Option<(
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )>,
> {
    let row_s = cow_slice(&row_ids);
    let out_s = cow_slice(&outcome);
    let col_s = cow_slice(&covariate_ids);
    let bin_s = cow_slice(&is_binary);
    let n_rows = row_s.len();
    let n_cols = col_s.len();
    if out_s.len() != n_rows {
        return Err(PyValueError::new_err(
            "outcome length does not match row_ids",
        ));
    }
    if bin_s.len() != n_cols {
        return Err(PyValueError::new_err(
            "is_binary length does not match covariate_ids",
        ));
    }
    if n_rows == 0 || n_cols == 0 {
        return Ok(Some((
            PyArray1::from_vec(py, vec![0_i64; n_cols]),
            PyArray1::from_vec(py, vec![0_i64; n_cols]),
            PyArray1::from_vec(py, vec![0.0_f64; n_cols]),
            PyArray1::from_vec(py, vec![0.0_f64; n_cols]),
            PyArray1::from_vec(py, vec![0.0_f64; n_cols]),
            PyArray1::from_vec(py, vec![0.0_f64; n_cols]),
        )));
    }

    let result = py.detach(|| {
        let (reader, cols) = open_covariate_parquet(&path)?;
        let meta = reader.metadata();
        let n_rgs = meta.num_row_groups();
        let row_lookup = FastLookup::try_from_ids(&row_s).ok()?;
        let col_lookup = FastLookup::try_from_ids(&col_s).ok()?;
        let (min_row, max_row) = target_row_bounds(&row_s)?;

        let active_rgs: Vec<usize> = (0..n_rgs)
            .filter(|&g| row_group_overlaps(meta, g, cols.row_idx, min_row, max_row))
            .collect();

        let mut c_pos = vec![0_i64; n_cols];
        let mut c_neg = vec![0_i64; n_cols];
        let mut t_pos = vec![0.0_f64; n_cols];
        let mut s_pos = vec![0.0_f64; n_cols];
        let mut t_neg = vec![0.0_f64; n_cols];
        let mut s_neg = vec![0.0_f64; n_cols];

        let mut stitcher = SeamStitcher::new();
        let bytes_per_rg = n_cols.saturating_mul(48).max(1);
        let mem_win = (256 * 1024 * 1024 / bytes_per_rg).max(1);
        let win = max_threads.clamp(1, 48).min(mem_win);

        let record_one = |cell: PendingCell,
                          cp_v: &mut [i64],
                          cn_v: &mut [i64],
                          tp_v: &mut [f64],
                          sp_v: &mut [f64],
                          tn_v: &mut [f64],
                          sn_v: &mut [f64]| {
            let col = cell.cp as usize;
            let v = canonical_cell_f64(cell, &bin_s);
            if out_s[cell.rp as usize] {
                if !bin_s[col] || v != 0.0 {
                    cp_v[col] += 1;
                }
                tp_v[col] += v;
                sp_v[col] += v * v;
            } else {
                if !bin_s[col] || v != 0.0 {
                    cn_v[col] += 1;
                }
                tn_v[col] += v;
                sn_v[col] += v * v;
            }
        };

        struct RgSum {
            seam: RowGroupSeam,
            c_pos: Vec<i64>,
            c_neg: Vec<i64>,
            t_pos: Vec<f64>,
            s_pos: Vec<f64>,
            t_neg: Vec<f64>,
            s_neg: Vec<f64>,
        }

        let scan_one = |&g: &usize| {
            let mut cp_l = vec![0_i64; n_cols];
            let mut cn_l = vec![0_i64; n_cols];
            let mut tp_l = vec![0.0_f64; n_cols];
            let mut sp_l = vec![0.0_f64; n_cols];
            let mut tn_l = vec![0.0_f64; n_cols];
            let mut sn_l = vec![0.0_f64; n_cols];
            let seam = scan_row_group_cells(
                &reader,
                g,
                cols,
                &row_lookup,
                &col_lookup,
                false,
                |cell| {
                    record_one(
                        cell, &mut cp_l, &mut cn_l, &mut tp_l, &mut sp_l, &mut tn_l, &mut sn_l,
                    );
                    true
                },
            );
            RgSum {
                seam,
                c_pos: cp_l,
                c_neg: cn_l,
                t_pos: tp_l,
                s_pos: sp_l,
                t_neg: tn_l,
                s_neg: sn_l,
            }
        };

        with_bounded_pool(win.min(active_rgs.len().max(1)), |use_par| -> Option<()> {
            for chunk in active_rgs.chunks(win) {
                let results: Vec<RgSum> = if use_par && chunk.len() > 1 {
                    chunk.par_iter().map(scan_one).collect()
                } else {
                    chunk.iter().map(scan_one).collect()
                };

                for rg_res in results {
                    let (before, has_interior) = stitcher.step(rg_res.seam)?;
                    for cell in before {
                        record_one(
                            cell, &mut c_pos, &mut c_neg, &mut t_pos, &mut s_pos, &mut t_neg,
                            &mut s_neg,
                        );
                    }
                    if has_interior {
                        for j in 0..n_cols {
                            c_pos[j] += rg_res.c_pos[j];
                            c_neg[j] += rg_res.c_neg[j];
                            t_pos[j] += rg_res.t_pos[j];
                            s_pos[j] += rg_res.s_pos[j];
                            t_neg[j] += rg_res.t_neg[j];
                            s_neg[j] += rg_res.s_neg[j];
                        }
                    }
                }
            }
            Some(())
        })?;

        for cell in stitcher.finish() {
            record_one(
                cell, &mut c_pos, &mut c_neg, &mut t_pos, &mut s_pos, &mut t_neg, &mut s_neg,
            );
        }
        Some((c_pos, c_neg, t_pos, s_pos, t_neg, s_neg))
    });

    Ok(result.map(|(cp, cn, tp, sp, tn, sn)| {
        (
            PyArray1::from_vec(py, cp),
            PyArray1::from_vec(py, cn),
            PyArray1::from_vec(py, tp),
            PyArray1::from_vec(py, sp),
            PyArray1::from_vec(py, tn),
            PyArray1::from_vec(py, sn),
        )
    }))
}

#[allow(clippy::type_complexity)]
struct SplitStats {
    present: Vec<i64>,
    nonzero: Vec<i64>,
    max_abs: Vec<f64>,
    all_ones: Vec<bool>,
    sum_sq: Vec<f64>,
    col_grad: Option<Vec<f64>>,
}

/// Fused single-pass parallel Parquet Pass 1 stats for all CV folds + full train simultaneously.
///
/// ``fold_of_row[rp]`` holds ``0..n_folds`` for rows held out in fold ``k``, or ``-1`` if not
/// assigned to a fold. Returns ``n_folds + 1`` tuples: indices ``0..n_folds`` are training stats
/// for fold ``k`` (rows where ``fold_of_row != k``), and index ``n_folds`` is full-train stats.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyo3(signature = (path, row_ids, fold_of_row, n_folds, covariate_ids, is_binary, absence_is_unknown, fold_residuals = None, max_threads = 16))]
pub(crate) fn parquet_multi_fold_stats<'py>(
    py: Python<'py>,
    path: String,
    row_ids: PyReadonlyArray1<'_, i64>,
    fold_of_row: PyReadonlyArray1<'_, i16>,
    n_folds: usize,
    covariate_ids: PyReadonlyArray1<'_, i64>,
    is_binary: PyReadonlyArray1<'_, bool>,
    absence_is_unknown: PyReadonlyArray1<'_, bool>,
    fold_residuals: Option<Vec<PyReadonlyArray1<'_, f64>>>,
    max_threads: usize,
) -> PyResult<
    Option<
        Vec<(
            Bound<'py, PyArray1<i64>>,
            Bound<'py, PyArray1<i64>>,
            Bound<'py, PyArray1<f64>>,
            Bound<'py, PyArray1<bool>>,
            Bound<'py, PyArray1<f64>>,
            Option<Bound<'py, PyArray1<f64>>>,
        )>,
    >,
> {
    let row_s = cow_slice(&row_ids);
    let fold_s = cow_slice(&fold_of_row);
    let col_s = cow_slice(&covariate_ids);
    let bin_s = cow_slice(&is_binary);
    let unk_s = cow_slice(&absence_is_unknown);
    let n_rows = row_s.len();
    let n_cols = col_s.len();
    if fold_s.len() != n_rows {
        return Err(PyValueError::new_err(
            "fold_of_row length does not match row_ids",
        ));
    }
    if bin_s.len() != n_cols || unk_s.len() != n_cols {
        return Err(PyValueError::new_err(
            "is_binary/absence_is_unknown length does not match covariate_ids",
        ));
    }
    // Validate fold assignments: every entry must be -1 or in 0..n_folds.
    // Bucket index `n_folds` holds rows with `fold_of_row == -1` (never held out).
    let mut bucket_of_row = vec![n_folds; n_rows];
    for (i, &f) in fold_s.iter().enumerate() {
        if f < -1 {
            return Err(PyValueError::new_err("fold_of_row value out of range"));
        }
        if f >= 0 {
            let fu = f as usize;
            if fu >= n_folds {
                return Err(PyValueError::new_err("fold_of_row value out of range"));
            }
            bucket_of_row[i] = fu;
        }
    }
    let n_buckets = n_folds + 1;

    let res_vecs: Option<Vec<Vec<f64>>> = match fold_residuals {
        Some(list) => {
            if list.len() != n_folds + 1 {
                return Err(PyValueError::new_err(
                    "fold_residuals must have length n_folds + 1",
                ));
            }
            let mut out = Vec::with_capacity(list.len());
            for arr in list {
                let s = cow_slice(&arr);
                if s.len() != n_rows {
                    return Err(PyValueError::new_err(
                        "each residual array must match row_ids length",
                    ));
                }
                out.push(s.into_owned());
            }
            Some(out)
        }
        None => None,
    };

    if n_rows == 0 || n_cols == 0 {
        let mut empty_out = Vec::with_capacity(n_folds + 1);
        for _ in 0..=n_folds {
            let g = res_vecs
                .as_ref()
                .map(|_| PyArray1::from_vec(py, vec![0.0_f64; n_cols]));
            empty_out.push((
                PyArray1::from_vec(py, vec![0_i64; n_cols]),
                PyArray1::from_vec(py, vec![0_i64; n_cols]),
                PyArray1::from_vec(py, vec![0.0_f64; n_cols]),
                PyArray1::from_vec(py, vec![true; n_cols]),
                PyArray1::from_vec(py, vec![0.0_f64; n_cols]),
                g,
            ));
        }
        return Ok(Some(empty_out));
    }

    let result: Option<Vec<SplitStats>> = py.detach(|| {
        let (reader, cols) = open_covariate_parquet(&path)?;
        let meta = reader.metadata();
        let n_rgs = meta.num_row_groups();
        let row_lookup = FastLookup::try_from_ids(&row_s).ok()?;
        let col_lookup = FastLookup::try_from_ids(&col_s).ok()?;
        let (min_row, max_row) = target_row_bounds(&row_s)?;

        let active_rgs: Vec<usize> = (0..n_rgs)
            .filter(|&g| row_group_overlaps(meta, g, cols.row_idx, min_row, max_row))
            .collect();

        let has_grad = res_vecs.is_some();
        let n_splits = n_folds + 1;

        // Per-bucket (held-out fold k, plus bucket n_folds for unassigned rows) flat storage.
        let mut b_present = vec![0_i64; n_buckets * n_cols];
        let mut b_nonzero = vec![0_i64; n_buckets * n_cols];
        let mut b_max_abs = vec![0.0_f64; n_buckets * n_cols];
        let mut b_all_ones = vec![true; n_buckets * n_cols];
        let mut b_sum_sq = vec![0.0_f64; n_buckets * n_cols];
        let mut s_grad = if has_grad {
            vec![0.0_f64; n_splits * n_cols]
        } else {
            Vec::new()
        };

        let record_cell = |cell: PendingCell,
                           bp: &mut [i64],
                           bn: &mut [i64],
                           bm: &mut [f64],
                           bo: &mut [bool],
                           bs: &mut [f64],
                           sg: &mut [f64]|
         -> bool {
            let col = cell.cp as usize;
            let rp = cell.rp as usize;
            let v_f32 = canonical_cell_f32(cell, &bin_s);
            let v = f64::from(v_f32);
            if !v.is_finite() {
                return false;
            }
            let b = bucket_of_row[rp];
            let idx = b * n_cols + col;
            if cell_is_present(cell, &bin_s, &unk_s) {
                bp[idx] += 1;
            }
            if v != 0.0 {
                bn[idx] += 1;
                let a = v.abs();
                if a > bm[idx] {
                    bm[idx] = a;
                }
                if v != 1.0 {
                    bo[idx] = false;
                }
                bs[idx] += v * v;
                if let Some(ref rvecs) = res_vecs {
                    for s in 0..n_splits {
                        let rv = rvecs[s][rp];
                        if rv != 0.0 {
                            sg[s * n_cols + col] += v * rv;
                        }
                    }
                }
            }
            true
        };

        struct RgStats {
            seam: RowGroupSeam,
            bp: Vec<i64>,
            bn: Vec<i64>,
            bm: Vec<f64>,
            bo: Vec<bool>,
            bs: Vec<f64>,
            sg: Vec<f64>,
        }

        let mut stitcher = SeamStitcher::new();
        let bytes_per_rg = n_cols
            .saturating_mul(n_buckets.saturating_mul(33) + if has_grad { n_splits * 8 } else { 0 })
            .max(1);
        let mem_win = (256 * 1024 * 1024 / bytes_per_rg).max(1);
        let win = max_threads.clamp(1, 48).min(mem_win);

        let scan_one = |&g: &usize| {
            let mut bp = vec![0_i64; n_buckets * n_cols];
            let mut bn = vec![0_i64; n_buckets * n_cols];
            let mut bm = vec![0.0_f64; n_buckets * n_cols];
            let mut bo = vec![true; n_buckets * n_cols];
            let mut bs = vec![0.0_f64; n_buckets * n_cols];
            let mut sg = if has_grad {
                vec![0.0_f64; n_splits * n_cols]
            } else {
                Vec::new()
            };
            let seam = scan_row_group_cells(
                &reader,
                g,
                cols,
                &row_lookup,
                &col_lookup,
                true,
                |cell| record_cell(cell, &mut bp, &mut bn, &mut bm, &mut bo, &mut bs, &mut sg),
            );
            RgStats {
                seam,
                bp,
                bn,
                bm,
                bo,
                bs,
                sg,
            }
        };

        with_bounded_pool(win.min(active_rgs.len().max(1)), |use_par| -> Option<()> {
            for chunk in active_rgs.chunks(win) {
                let results: Vec<RgStats> = if use_par && chunk.len() > 1 {
                    chunk.par_iter().map(scan_one).collect()
                } else {
                    chunk.iter().map(scan_one).collect()
                };

                for rg_res in results {
                    let (before, has_interior) = stitcher.step(rg_res.seam)?;
                    for cell in before {
                        if !record_cell(
                            cell,
                            &mut b_present,
                            &mut b_nonzero,
                            &mut b_max_abs,
                            &mut b_all_ones,
                            &mut b_sum_sq,
                            &mut s_grad,
                        ) {
                            return None;
                        }
                    }
                    if has_interior {
                        let len = n_buckets * n_cols;
                        for i in 0..len {
                            b_present[i] += rg_res.bp[i];
                            b_nonzero[i] += rg_res.bn[i];
                            if rg_res.bm[i] > b_max_abs[i] {
                                b_max_abs[i] = rg_res.bm[i];
                            }
                            b_all_ones[i] &= rg_res.bo[i];
                            b_sum_sq[i] += rg_res.bs[i];
                        }
                        if has_grad {
                            for (dst, &src) in s_grad.iter_mut().zip(rg_res.sg.iter()) {
                                *dst += src;
                            }
                        }
                    }
                }
            }
            Some(())
        })?;

        for cell in stitcher.finish() {
            if !record_cell(
                cell,
                &mut b_present,
                &mut b_nonzero,
                &mut b_max_abs,
                &mut b_all_ones,
                &mut b_sum_sq,
                &mut s_grad,
            ) {
                return None;
            }
        }

        // Reconstruct per-fold training stats (excluding held-out bucket k) and full-train stats.
        let mut tot_present = vec![0_i64; n_cols];
        let mut tot_nonzero = vec![0_i64; n_cols];
        let mut tot_max_abs = vec![0.0_f64; n_cols];
        let mut tot_all_ones = vec![true; n_cols];
        let mut tot_sum_sq = vec![0.0_f64; n_cols];
        for b in 0..n_buckets {
            let off = b * n_cols;
            for j in 0..n_cols {
                tot_present[j] += b_present[off + j];
                tot_nonzero[j] += b_nonzero[off + j];
                if b_max_abs[off + j] > tot_max_abs[j] {
                    tot_max_abs[j] = b_max_abs[off + j];
                }
                tot_all_ones[j] &= b_all_ones[off + j];
                tot_sum_sq[j] += b_sum_sq[off + j];
            }
        }

        let mut splits = Vec::with_capacity(n_splits);
        for k in 0..n_folds {
            let mut p = vec![0_i64; n_cols];
            let mut nz = vec![0_i64; n_cols];
            let mut ma = vec![0.0_f64; n_cols];
            let mut ao = vec![true; n_cols];
            let mut ss = vec![0.0_f64; n_cols];
            let k_off = k * n_cols;
            for j in 0..n_cols {
                p[j] = tot_present[j] - b_present[k_off + j];
                nz[j] = tot_nonzero[j] - b_nonzero[k_off + j];
            }
            for b in 0..n_buckets {
                if b == k {
                    continue;
                }
                let off = b * n_cols;
                for j in 0..n_cols {
                    if b_max_abs[off + j] > ma[j] {
                        ma[j] = b_max_abs[off + j];
                    }
                    ao[j] &= b_all_ones[off + j];
                    ss[j] += b_sum_sq[off + j];
                }
            }
            let cg = if has_grad {
                Some(s_grad[k * n_cols..(k + 1) * n_cols].to_vec())
            } else {
                None
            };
            splits.push(SplitStats {
                present: p,
                nonzero: nz,
                max_abs: ma,
                all_ones: ao,
                sum_sq: ss,
                col_grad: cg,
            });
        }

        let full_grad = if has_grad {
            Some(s_grad[n_folds * n_cols..(n_folds + 1) * n_cols].to_vec())
        } else {
            None
        };
        splits.push(SplitStats {
            present: tot_present,
            nonzero: tot_nonzero,
            max_abs: tot_max_abs,
            all_ones: tot_all_ones,
            sum_sq: tot_sum_sq,
            col_grad: full_grad,
        });
        Some(splits)
    });

    Ok(result.map(|splits| {
        splits
            .into_iter()
            .map(|s| {
                (
                    PyArray1::from_vec(py, s.present),
                    PyArray1::from_vec(py, s.nonzero),
                    PyArray1::from_vec(py, s.max_abs),
                    PyArray1::from_vec(py, s.all_ones),
                    PyArray1::from_vec(py, s.sum_sq),
                    s.col_grad.map(|g| PyArray1::from_vec(py, g)),
                )
            })
            .collect()
    }))
}

/// Parallel Rust Parquet Pass 2 -> finished `CscBandStreamer` ready for `take_band(b)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (path, row_ids, covariate_ids, is_binary, scale, col_nnz, col_is_indicator, band_starts, inv_order = None, spill_dir = None, max_threads = 8))]
pub(crate) fn parquet_stream_csc_bands(
    py: Python<'_>,
    path: String,
    row_ids: PyReadonlyArray1<'_, i64>,
    covariate_ids: PyReadonlyArray1<'_, i64>,
    is_binary: PyReadonlyArray1<'_, bool>,
    scale: PyReadonlyArray1<'_, f64>,
    col_nnz: PyReadonlyArray1<'_, i64>,
    col_is_indicator: PyReadonlyArray1<'_, bool>,
    band_starts: PyReadonlyArray1<'_, i64>,
    inv_order: Option<PyReadonlyArray1<'_, i32>>,
    spill_dir: Option<String>,
    max_threads: usize,
) -> PyResult<Option<CscBandStreamer>> {
    let row_s = cow_slice(&row_ids);
    let col_s = cow_slice(&covariate_ids);
    let bin_s = cow_slice(&is_binary);
    let scale_s = cow_slice(&scale);
    let nnz_s = cow_slice(&col_nnz);
    let ind_s = cow_slice(&col_is_indicator);
    let bstarts_s = cow_slice(&band_starts);
    let n_rows = row_s.len();
    let inv_vec = match inv_order {
        Some(ref arr) => {
            let s = cow_slice(arr);
            if s.len() != n_rows {
                return Err(PyValueError::new_err(
                    "inv_order length does not match row_ids",
                ));
            }
            Some(s.into_owned())
        }
        None => None,
    };

    let res: Result<Option<CscBandStreamer>, String> = py.detach(|| {
        let Some((reader, cols)) = open_covariate_parquet(&path) else {
            return Ok(None);
        };
        let mut streamer = CscBandStreamer::from_slices(
            &row_s,
            &col_s,
            &bin_s,
            &scale_s,
            &nnz_s,
            &ind_s,
            &bstarts_s,
            inv_vec,
            spill_dir.as_deref(),
        )?;
        let total_expected: i64 = nnz_s.iter().copied().sum();
        if total_expected == 0 || n_rows == 0 || col_s.is_empty() {
            streamer.finish_direct(true)?;
            return Ok(Some(streamer));
        }

        let meta = reader.metadata();
        let n_rgs = meta.num_row_groups();
        let Some((min_row, max_row)) = target_row_bounds(&row_s) else {
            streamer.finish_direct(true)?;
            return Ok(Some(streamer));
        };
        let active_rgs: Vec<usize> = (0..n_rgs)
            .filter(|&g| row_group_overlaps(meta, g, cols.row_idx, min_row, max_row))
            .collect();

        // Bound window concurrency so temporary per-RG spill/inmem buffers stay <= ~256 MB.
        let avg_rg_rows = if active_rgs.is_empty() {
            1usize
        } else {
            let tot_rg_rows: i64 = active_rgs
                .iter()
                .map(|&g| meta.row_group(g).num_rows())
                .sum();
            (tot_rg_rows as usize / active_rgs.len()).max(1)
        };
        let win = (32_000_000 / avg_rg_rows).clamp(1, max_threads.clamp(1, 32));
        let n_bands = streamer.n_bands();
        let mut stitcher = SeamStitcher::new();

        if n_bands == 1 {
            struct RgInMem {
                seam: RowGroupSeam,
                ind_entries: Vec<(i32, u32)>,
                val_entries: Vec<(i32, u32, f32)>,
            }
            let ok = with_bounded_pool(win.min(active_rgs.len().max(1)), |use_par| -> Result<bool, String> {
                for chunk in active_rgs.chunks(win) {
                    let row_lookup = streamer.row_lookup_ref();
                    let col_lookup = streamer.col_lookup_ref();
                    let is_bin = streamer.is_binary_ref();
                    let sc = streamer.scale_ref();
                    let col_ind = streamer.col_is_indicator_ref();
                    let col_lc = streamer.col_local_idx_ref();
                    let inv = streamer.inv_order_ref();

                    let scan_one = |&g: &usize| {
                        let mut ind_entries: Vec<(i32, u32)> = Vec::new();
                        let mut val_entries: Vec<(i32, u32, f32)> = Vec::new();
                        let seam = scan_row_group_cells(
                            &reader,
                            g,
                            cols,
                            row_lookup,
                            col_lookup,
                            true,
                            |cell| match CscBandStreamer::encode_entry(cell, is_bin, sc, inv) {
                                EncodedCell::Zero => true,
                                EncodedCell::NonFinite => false,
                                EncodedCell::Value(out_r, c_idx, v_s) => {
                                    let lc = col_lc[c_idx];
                                    if col_ind[c_idx] {
                                        ind_entries.push((out_r, lc));
                                    } else {
                                        val_entries.push((out_r, lc, v_s));
                                    }
                                    true
                                }
                            },
                        );
                        RgInMem {
                            seam,
                            ind_entries,
                            val_entries,
                        }
                    };

                    let batch: Vec<RgInMem> = if use_par && chunk.len() > 1 {
                        chunk.par_iter().map(scan_one).collect()
                    } else {
                        chunk.iter().map(scan_one).collect()
                    };

                    for rg_res in batch {
                        let Some((before, has_interior)) = stitcher.step(rg_res.seam) else {
                            return Ok(false);
                        };
                        for cell in before {
                            if !streamer.emit_cell_direct(cell)? {
                                return Ok(false);
                            }
                        }
                        if has_interior {
                            streamer
                                .scatter_inmem_entries(&rg_res.ind_entries, &rg_res.val_entries)?;
                        }
                    }
                }
                Ok(true)
            })?;
            if !ok {
                streamer.finish_direct(false)?;
                return Ok(None);
            }
        } else {
            struct RgSpill {
                seam: RowGroupSeam,
                ind_bufs: Vec<Vec<u8>>,
                val_bufs: Vec<Vec<u8>>,
            }
            let ok = with_bounded_pool(win.min(active_rgs.len().max(1)), |use_par| -> Result<bool, String> {
                for chunk in active_rgs.chunks(win) {
                    let row_lookup = streamer.row_lookup_ref();
                    let col_lookup = streamer.col_lookup_ref();
                    let is_bin = streamer.is_binary_ref();
                    let sc = streamer.scale_ref();
                    let col_ind = streamer.col_is_indicator_ref();
                    let col_band = streamer.col_to_band_ref();
                    let col_lc = streamer.col_local_idx_ref();
                    let inv = streamer.inv_order_ref();

                    let scan_one = |&g: &usize| {
                        let mut ind_bufs: Vec<Vec<u8>> = (0..n_bands).map(|_| Vec::new()).collect();
                        let mut val_bufs: Vec<Vec<u8>> = (0..n_bands).map(|_| Vec::new()).collect();
                        let seam = scan_row_group_cells(
                            &reader,
                            g,
                            cols,
                            row_lookup,
                            col_lookup,
                            true,
                            |cell| match CscBandStreamer::encode_entry(cell, is_bin, sc, inv) {
                                EncodedCell::Zero => true,
                                EncodedCell::NonFinite => false,
                                EncodedCell::Value(out_r, c_idx, v_s) => {
                                    let b = col_band[c_idx] as usize;
                                    let lc = col_lc[c_idx];
                                    if col_ind[c_idx] {
                                        ind_bufs[b].extend_from_slice(&out_r.to_le_bytes());
                                        ind_bufs[b].extend_from_slice(&lc.to_le_bytes());
                                    } else {
                                        val_bufs[b].extend_from_slice(&out_r.to_le_bytes());
                                        val_bufs[b].extend_from_slice(&lc.to_le_bytes());
                                        val_bufs[b].extend_from_slice(&v_s.to_le_bytes());
                                    }
                                    true
                                }
                            },
                        );
                        RgSpill {
                            seam,
                            ind_bufs,
                            val_bufs,
                        }
                    };

                    let batch: Vec<RgSpill> = if use_par && chunk.len() > 1 {
                        chunk.par_iter().map(scan_one).collect()
                    } else {
                        chunk.iter().map(scan_one).collect()
                    };

                    for rg_res in batch {
                        let Some((before, has_interior)) = stitcher.step(rg_res.seam) else {
                            return Ok(false);
                        };
                        for cell in before {
                            if !streamer.emit_cell_direct(cell)? {
                                return Ok(false);
                            }
                        }
                        if has_interior {
                            streamer.write_spill_buffers(&rg_res.ind_bufs, &rg_res.val_bufs)?;
                        }
                    }
                }
                Ok(true)
            })?;
            if !ok {
                streamer.finish_direct(false)?;
                return Ok(None);
            }
        }

        for cell in stitcher.finish() {
            if !streamer.emit_cell_direct(cell)? {
                streamer.finish_direct(false)?;
                return Ok(None);
            }
        }
        streamer.finish_direct(true)?;
        Ok(Some(streamer))
    });

    res.map_err(PyValueError::new_err)
}

/// Parallel Rust Parquet single-pass linear predictor ``X @ w`` over active covariates only.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (path, row_ids, covariate_ids, is_binary, scale, weights, max_threads = 16))]
pub(crate) fn parquet_linear_dot<'py>(
    py: Python<'py>,
    path: String,
    row_ids: PyReadonlyArray1<'_, i64>,
    covariate_ids: PyReadonlyArray1<'_, i64>,
    is_binary: PyReadonlyArray1<'_, bool>,
    scale: PyReadonlyArray1<'_, f64>,
    weights: PyReadonlyArray1<'_, f64>,
    max_threads: usize,
) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
    let row_s = cow_slice(&row_ids);
    let col_s = cow_slice(&covariate_ids);
    let bin_s = cow_slice(&is_binary);
    let scale_s = cow_slice(&scale);
    let w_s = cow_slice(&weights);
    let n_rows = row_s.len();
    let n_cols = col_s.len();
    if bin_s.len() != n_cols || scale_s.len() != n_cols || w_s.len() != n_cols {
        return Err(PyValueError::new_err(
            "is_binary, scale, and weights must match covariate_ids length",
        ));
    }
    if n_rows == 0 || n_cols == 0 {
        return Ok(Some(PyArray1::from_vec(py, vec![0.0_f64; n_rows])));
    }

    let result = py.detach(|| {
        let (reader, cols) = open_covariate_parquet(&path)?;
        let meta = reader.metadata();
        let n_rgs = meta.num_row_groups();
        let row_lookup = FastLookup::try_from_ids(&row_s).ok()?;
        let col_lookup = FastLookup::try_from_ids(&col_s).ok()?;
        let (min_row, max_row) = target_row_bounds(&row_s)?;

        let active_rgs: Vec<usize> = (0..n_rgs)
            .filter(|&g| row_group_overlaps(meta, g, cols.row_idx, min_row, max_row))
            .collect();

        let cell_contrib = |cell: PendingCell| -> Option<f64> {
            let col = cell.cp as usize;
            let v_raw = canonical_cell_f32(cell, &bin_s);
            if !v_raw.is_finite() {
                return None;
            }
            if v_raw == 0.0 {
                return Some(0.0);
            }
            let s = scale_s[col];
            let v_scaled = if s == 1.0 {
                v_raw
            } else {
                (f64::from(v_raw) / s) as f32
            };
            if !v_scaled.is_finite() {
                return None;
            }
            let contrib = f64::from(v_scaled) * w_s[col];
            if contrib.is_finite() {
                Some(contrib)
            } else {
                None
            }
        };

        struct RgDot {
            seam: RowGroupSeam,
            updates: Vec<(i32, f64)>,
        }

        let mut eta = vec![0.0_f64; n_rows];
        let mut stitcher = SeamStitcher::new();
        let win = max_threads.clamp(1, 48);

        let scan_one = |&g: &usize| {
            let mut updates: Vec<(i32, f64)> = Vec::new();
            let mut acc_rp = -1_i32;
            let mut acc_sum = 0.0_f64;
            let seam = scan_row_group_cells(
                &reader,
                g,
                cols,
                &row_lookup,
                &col_lookup,
                true,
                |cell| {
                    let Some(c) = cell_contrib(cell) else {
                        return false;
                    };
                    if c != 0.0 {
                        if cell.rp == acc_rp {
                            acc_sum += c;
                        } else {
                            if acc_rp >= 0 && acc_sum != 0.0 {
                                updates.push((acc_rp, acc_sum));
                            }
                            acc_rp = cell.rp;
                            acc_sum = c;
                        }
                    }
                    true
                },
            );
            if acc_rp >= 0 && acc_sum != 0.0 {
                updates.push((acc_rp, acc_sum));
            }
            RgDot { seam, updates }
        };

        with_bounded_pool(win.min(active_rgs.len().max(1)), |use_par| -> Option<()> {
            for chunk in active_rgs.chunks(win) {
                let results: Vec<RgDot> = if use_par && chunk.len() > 1 {
                    chunk.par_iter().map(scan_one).collect()
                } else {
                    chunk.iter().map(scan_one).collect()
                };

                for rg_res in results {
                    let (before, has_interior) = stitcher.step(rg_res.seam)?;
                    for cell in before {
                        eta[cell.rp as usize] += cell_contrib(cell)?;
                    }
                    if has_interior {
                        for &(rp, delta) in &rg_res.updates {
                            eta[rp as usize] += delta;
                        }
                    }
                }
            }
            Some(())
        })?;

        for cell in stitcher.finish() {
            eta[cell.rp as usize] += cell_contrib(cell)?;
        }
        Some(eta)
    });

    Ok(result.map(|v| PyArray1::from_vec(py, v)))
}

trait ParquetVal: CsrVal {
    fn read_val_batch(reader: &mut ValColReader, out: &mut Vec<Self>) -> Option<usize>;
}

impl ParquetVal for f32 {
    #[inline]
    fn read_val_batch(reader: &mut ValColReader, out: &mut Vec<Self>) -> Option<usize> {
        reader.read_batch_f32(out)
    }
}

impl ParquetVal for f64 {
    #[inline]
    fn read_val_batch(reader: &mut ValColReader, out: &mut Vec<Self>) -> Option<usize> {
        reader.read_batch(out)
    }
}

#[allow(clippy::too_many_arguments)]
fn count_rg_local_u32(
    reader: &SerializedFileReader<ConcurrentFile>,
    rg_idx: usize,
    cols: ParquetCols,
    row_lookup: &FastLookup,
    col_lookup: &FastLookup,
    all_cols_known: bool,
    local: &mut [u32],
    r_buf: &mut Vec<i64>,
    c_buf: &mut Vec<i64>,
) -> Option<SegMeta> {
    let rg = reader.get_row_group(rg_idx).ok()?;
    let mut r_col = IntColReader::from_reader(
        rg.get_column_reader(cols.row_idx).ok()?,
        cols.row_nullable,
    )?;
    let mut c_col = if all_cols_known {
        None
    } else {
        Some(IntColReader::from_reader(
            rg.get_column_reader(cols.col_idx).ok()?,
            cols.col_nullable,
        )?)
    };

    let mut prev = -1_i32;
    let mut first = -1_i32;
    let mut mono = true;
    let mut kept = 0usize;
    let mut has_last_r = false;
    let mut last_raw_r = 0_i64;
    let mut last_rp = -1_i32;

    loop {
        let rn = r_col.read_batch(r_buf)?;
        if let Some(ref mut cc) = c_col {
            let cn = cc.read_batch(c_buf)?;
            if rn != cn {
                return None;
            }
        }
        if rn == 0 {
            break;
        }
        if c_col.is_none() {
            for &raw_r in &r_buf[..rn] {
                let rp = if has_last_r && raw_r == last_raw_r {
                    last_rp
                } else {
                    let found = row_lookup.get(raw_r);
                    has_last_r = true;
                    last_raw_r = raw_r;
                    last_rp = found;
                    found
                };
                if rp < 0 {
                    continue;
                }
                local[rp as usize] += 1;
                if kept == 0 {
                    first = rp;
                } else if rp < prev {
                    mono = false;
                }
                prev = rp;
                kept += 1;
            }
        } else {
            for i in 0..rn {
                let raw_r = r_buf[i];
                let rp = if has_last_r && raw_r == last_raw_r {
                    last_rp
                } else {
                    let found = row_lookup.get(raw_r);
                    has_last_r = true;
                    last_raw_r = raw_r;
                    last_rp = found;
                    found
                };
                if rp < 0 || col_lookup.get(c_buf[i]) < 0 {
                    continue;
                }
                local[rp as usize] += 1;
                if kept == 0 {
                    first = rp;
                } else if rp < prev {
                    mono = false;
                }
                prev = rp;
                kept += 1;
            }
        }
    }

    Some(SegMeta {
        kept,
        monotone: mono,
        first_row: first,
        last_row: prev,
    })
}

fn count_rg_atomic(
    reader: &SerializedFileReader<ConcurrentFile>,
    rg_idx: usize,
    cols: ParquetCols,
    row_lookup: &FastLookup,
    col_lookup: &FastLookup,
    all_cols_known: bool,
    counts: &[AtomicUsize],
) -> Option<SegMeta> {
    let rg = reader.get_row_group(rg_idx).ok()?;
    let mut r_col = IntColReader::from_reader(
        rg.get_column_reader(cols.row_idx).ok()?,
        cols.row_nullable,
    )?;
    let mut c_col = if all_cols_known {
        None
    } else {
        Some(IntColReader::from_reader(
            rg.get_column_reader(cols.col_idx).ok()?,
            cols.col_nullable,
        )?)
    };

    let mut r_buf = Vec::with_capacity(RG_BATCH);
    let mut c_buf = if all_cols_known {
        Vec::new()
    } else {
        Vec::with_capacity(RG_BATCH)
    };
    let mut prev = -1_i32;
    let mut first = -1_i32;
    let mut mono = true;
    let mut kept = 0usize;
    let mut run_row = -1_i32;
    let mut run_cnt = 0usize;
    let mut has_last_r = false;
    let mut last_raw_r = 0_i64;
    let mut last_rp = -1_i32;

    loop {
        let rn = r_col.read_batch(&mut r_buf)?;
        if let Some(ref mut cc) = c_col {
            let cn = cc.read_batch(&mut c_buf)?;
            if rn != cn {
                return None;
            }
        }
        if rn == 0 {
            break;
        }
        if c_col.is_none() {
            for &raw_r in &r_buf[..rn] {
                let rp = if has_last_r && raw_r == last_raw_r {
                    last_rp
                } else {
                    let found = row_lookup.get(raw_r);
                    has_last_r = true;
                    last_raw_r = raw_r;
                    last_rp = found;
                    found
                };
                if rp < 0 {
                    continue;
                }
                if rp == run_row {
                    run_cnt += 1;
                } else {
                    if run_cnt > 0 {
                        counts[run_row as usize].fetch_add(run_cnt, Ordering::Relaxed);
                    }
                    run_row = rp;
                    run_cnt = 1;
                }
                if kept == 0 {
                    first = rp;
                } else if rp < prev {
                    mono = false;
                }
                prev = rp;
                kept += 1;
            }
        } else {
            for i in 0..rn {
                let raw_r = r_buf[i];
                let rp = if has_last_r && raw_r == last_raw_r {
                    last_rp
                } else {
                    let found = row_lookup.get(raw_r);
                    has_last_r = true;
                    last_raw_r = raw_r;
                    last_rp = found;
                    found
                };
                if rp < 0 || col_lookup.get(c_buf[i]) < 0 {
                    continue;
                }
                if rp == run_row {
                    run_cnt += 1;
                } else {
                    if run_cnt > 0 {
                        counts[run_row as usize].fetch_add(run_cnt, Ordering::Relaxed);
                    }
                    run_row = rp;
                    run_cnt = 1;
                }
                if kept == 0 {
                    first = rp;
                } else if rp < prev {
                    mono = false;
                }
                prev = rp;
                kept += 1;
            }
        }
    }
    if run_cnt > 0 {
        counts[run_row as usize].fetch_add(run_cnt, Ordering::Relaxed);
    }

    Some(SegMeta {
        kept,
        monotone: mono,
        first_row: first,
        last_row: prev,
    })
}

#[allow(clippy::too_many_arguments)]
fn parquet_fill_mono_typed<I: CsrIndex, V: ParquetVal>(
    reader: &SerializedFileReader<ConcurrentFile>,
    active_rgs: &[usize],
    metas: &[SegMeta],
    cols: ParquetCols,
    row_lookup: &FastLookup,
    col_lookup: &FastLookup,
    out_i: &mut [I],
    out_d: &mut [V],
) -> Option<()> {
    let mut tasks: Vec<(usize, &mut [I], &mut [V])> = Vec::with_capacity(active_rgs.len());
    let mut rem_i = out_i;
    let mut rem_d = out_d;
    for (&rg_idx, meta) in active_rgs.iter().zip(metas.iter()) {
        let (hi, ti) = rem_i.split_at_mut(meta.kept);
        let (hd, td) = rem_d.split_at_mut(meta.kept);
        rem_i = ti;
        rem_d = td;
        tasks.push((rg_idx, hi, hd));
    }

    tasks
        .into_par_iter()
        .try_for_each(|(rg_idx, slice_i, slice_d)| -> Result<(), ()> {
            let rg = reader.get_row_group(rg_idx).map_err(|_| ())?;
            let mut r_col = IntColReader::from_reader(
                rg.get_column_reader(cols.row_idx).map_err(|_| ())?,
                cols.row_nullable,
            )
            .ok_or(())?;
            let mut c_col = IntColReader::from_reader(
                rg.get_column_reader(cols.col_idx).map_err(|_| ())?,
                cols.col_nullable,
            )
            .ok_or(())?;
            let mut v_col = ValColReader::from_reader(
                rg.get_column_reader(cols.val_idx).map_err(|_| ())?,
                cols.val_nullable,
            )
            .ok_or(())?;

            let mut r_buf = Vec::with_capacity(RG_BATCH);
            let mut c_buf = Vec::with_capacity(RG_BATCH);
            let mut v_buf: Vec<V> = Vec::with_capacity(RG_BATCH);
            let mut dst = 0usize;
            let mut has_last_r = false;
            let mut last_raw_r = 0_i64;
            let mut last_rp = -1_i32;

            loop {
                let rn = r_col.read_batch(&mut r_buf).ok_or(())?;
                let cn = c_col.read_batch(&mut c_buf).ok_or(())?;
                let vn = V::read_val_batch(&mut v_col, &mut v_buf).ok_or(())?;
                if rn != cn || cn != vn {
                    return Err(());
                }
                if rn == 0 {
                    break;
                }
                for i in 0..rn {
                    let raw_r = r_buf[i];
                    let rp = if has_last_r && raw_r == last_raw_r {
                        last_rp
                    } else {
                        let found = row_lookup.get(raw_r);
                        has_last_r = true;
                        last_raw_r = raw_r;
                        last_rp = found;
                        found
                    };
                    if rp < 0 {
                        continue;
                    }
                    let cp = col_lookup.get(c_buf[i]);
                    if cp < 0 {
                        continue;
                    }
                    if dst >= slice_i.len() {
                        return Err(());
                    }
                    slice_i[dst] = I::from_i32(cp);
                    slice_d[dst] = v_buf[i];
                    dst += 1;
                }
            }
            if dst != slice_i.len() {
                return Err(());
            }
            Ok(())
        })
        .ok()
}

#[allow(clippy::too_many_arguments)]
fn parquet_fill_unsorted_typed<I: CsrIndex, V: ParquetVal>(
    reader: &SerializedFileReader<ConcurrentFile>,
    active_rgs: &[usize],
    metas: &[SegMeta],
    cols: ParquetCols,
    row_lookup: &FastLookup,
    col_lookup: &FastLookup,
    indptr: &[usize],
    out_i: &mut [I],
    out_d: &mut [V],
) -> Option<()> {
    let n_rows = indptr.len().saturating_sub(1);
    if n_rows == 0 || active_rgs.is_empty() {
        return Some(());
    }
    let mut fill_cursors = indptr[..n_rows].to_vec();

    const WAVE_RECORDS: usize = 4_000_000;
    let target = 64usize.min(n_rows);
    let rows_per_bucket = n_rows.div_ceil(target).next_power_of_two();
    let shift = rows_per_bucket.trailing_zeros();
    let n_buckets = ((n_rows - 1) >> shift) + 1;

    let mut w_start = 0usize;
    while w_start < active_rgs.len() {
        let mut w_end = w_start;
        let mut w_kept = 0usize;
        while w_end < active_rgs.len()
            && (w_end == w_start || w_kept + metas[w_end].kept <= WAVE_RECORDS)
        {
            w_kept += metas[w_end].kept;
            w_end += 1;
        }
        let wave_rgs = &active_rgs[w_start..w_end];
        let n_workers = crate::simd::mem_bound_workers(48).min(wave_rgs.len()).max(1);
        let rgs_per_worker = wave_rgs.len().div_ceil(n_workers);
        let mean = w_kept / (n_workers * n_buckets);
        let est_per_bucket = mean + mean / 6 + 32;

        // Stage 1: Parallel row-group decode & L1 DTLB-friendly 64-bucket partition.
        type WorkerBuckets<II, VV> = Vec<Vec<(u32, II, VV)>>;
        let worker_chunks: Vec<&[usize]> = wave_rgs.chunks(rgs_per_worker).collect();
        let worker_buckets_res: Result<Vec<WorkerBuckets<I, V>>, ()> = worker_chunks
            .into_par_iter()
            .map(|wrgs| -> Result<WorkerBuckets<I, V>, ()> {
                let mut buckets: WorkerBuckets<I, V> = (0..n_buckets)
                    .map(|_| Vec::with_capacity(est_per_bucket))
                    .collect();
                let mut r_buf = Vec::with_capacity(RG_BATCH);
                let mut c_buf = Vec::with_capacity(RG_BATCH);
                let mut v_buf: Vec<V> = Vec::with_capacity(RG_BATCH);

                for &rg_idx in wrgs {
                    let rg = reader.get_row_group(rg_idx).map_err(|_| ())?;
                    let mut r_col = IntColReader::from_reader(
                        rg.get_column_reader(cols.row_idx).map_err(|_| ())?,
                        cols.row_nullable,
                    )
                    .ok_or(())?;
                    let mut c_col = IntColReader::from_reader(
                        rg.get_column_reader(cols.col_idx).map_err(|_| ())?,
                        cols.col_nullable,
                    )
                    .ok_or(())?;
                    let mut v_col = ValColReader::from_reader(
                        rg.get_column_reader(cols.val_idx).map_err(|_| ())?,
                        cols.val_nullable,
                    )
                    .ok_or(())?;

                    loop {
                        let rn = r_col.read_batch(&mut r_buf).ok_or(())?;
                        let cn = c_col.read_batch(&mut c_buf).ok_or(())?;
                        let vn = V::read_val_batch(&mut v_col, &mut v_buf).ok_or(())?;
                        if rn != cn || cn != vn {
                            return Err(());
                        }
                        if rn == 0 {
                            break;
                        }
                        for i in 0..rn {
                            let rp = row_lookup.get(r_buf[i]);
                            if rp < 0 {
                                continue;
                            }
                            let cp = col_lookup.get(c_buf[i]);
                            if cp < 0 {
                                continue;
                            }
                            let b = (rp as usize) >> shift;
                            buckets[b].push((rp as u32, I::from_i32(cp), v_buf[i]));
                        }
                    }
                }
                Ok(buckets)
            })
            .collect();
        let worker_buckets = worker_buckets_res.ok()?;

        // Stage 2: Parallel L2-resident scatter into disjoint row-bucket output slices.
        type BucketTask<'a, II, VV> = (usize, usize, &'a mut [usize], &'a mut [II], &'a mut [VV]);
        let mut tasks: Vec<BucketTask<'_, I, V>> = Vec::with_capacity(n_buckets);
        let mut rem_f: &mut [usize] = &mut fill_cursors;
        let mut rem_i: &mut [I] = out_i;
        let mut rem_d: &mut [V] = out_d;
        for b in 0..n_buckets {
            let r0 = b << shift;
            let r1 = ((b + 1) << shift).min(n_rows);
            let span = indptr[r1] - indptr[r0];
            let (hf, tf) = rem_f.split_at_mut(r1 - r0);
            let (hi, ti) = rem_i.split_at_mut(span);
            let (hd, td) = rem_d.split_at_mut(span);
            rem_f = tf;
            rem_i = ti;
            rem_d = td;
            tasks.push((b, r0, hf, hi, hd));
        }

        tasks
            .into_par_iter()
            .try_for_each(|(b, r0, fill_s, idx_s, dat_s)| -> Result<(), ()> {
                let base_off = indptr[r0];
                for wb in &worker_buckets {
                    for &(rp_u32, cp, val) in &wb[b] {
                        let rp = rp_u32 as usize;
                        let r_loc = rp - r0;
                        let dst = fill_s[r_loc];
                        if dst >= indptr[rp + 1] {
                            return Err(());
                        }
                        fill_s[r_loc] = dst + 1;
                        let off = dst - base_off;
                        idx_s[off] = cp;
                        dat_s[off] = val;
                    }
                }
                Ok(())
            })
            .ok()?;

        w_start = w_end;
    }

    // Verify exact fill count (guards against invalid `all_cols_known=True` claims).
    for r in 0..n_rows {
        if fill_cursors[r] != indptr[r + 1] {
            return None;
        }
    }
    Some(())
}

/// Parallel zero-PyArrow Rust Parquet -> canonical CSR builder.
///
/// Decodes Parquet row groups concurrently via lock-free `pread` (Unix) or independent handles
/// (Windows), prunes non-overlapping row groups using statistics, and uses zero-lock local
/// histograms + 64-bucket cache-blocked parallel scatter + zero-malloc in-place canonicalization.
/// Returns `None` cleanly on any unsupported schema, null value, directory dataset, or error
/// so Python falls back to `CsrStreamBuilder` / PyArrow.
#[pyfunction]
#[pyo3(signature = (path, row_ids, covariate_ids, is_binary, all_cols_known, as_float32 = false))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn parquet_build_csr(
    py: Python<'_>,
    path: &str,
    row_ids: PyReadonlyArray1<'_, i64>,
    covariate_ids: PyReadonlyArray1<'_, i64>,
    is_binary: PyReadonlyArray1<'_, bool>,
    all_cols_known: bool,
    as_float32: bool,
) -> PyResult<Option<(Py<PyAny>, Py<PyAny>, Py<PyAny>)>> {
    let row_ids_s = cow_slice(&row_ids);
    let col_ids_s = cow_slice(&covariate_ids);
    let is_binary_s = cow_slice(&is_binary);
    let n_rows = row_ids_s.len();
    let n_cols = col_ids_s.len();
    if is_binary_s.len() != n_cols {
        return Err(PyValueError::new_err(
            "is_binary length does not match covariate_ids",
        ));
    }

    let path_owned = path.to_string();
    let built = py.detach(|| -> Option<(Vec<usize>, CsrIndices, CsrData, bool)> {
        let (reader, cols) = open_covariate_parquet(&path_owned)?;
        let meta = reader.metadata();
        let file_rows = meta.file_metadata().num_rows();
        if file_rows < 0 || file_rows as usize > i64::MAX as usize {
            return None;
        }
        if n_rows == 0 || n_cols == 0 || file_rows == 0 {
            let use_i32 = n_cols <= i32::MAX as usize;
            return Some((
                vec![0usize; n_rows + 1],
                CsrIndices::new(use_i32, 0),
                CsrData::new(as_float32, 0),
                use_i32,
            ));
        }

        let mut min_row = i64::MAX;
        let mut max_row = i64::MIN;
        for &r in row_ids_s.iter() {
            if r < min_row {
                min_row = r;
            }
            if r > max_row {
                max_row = r;
            }
        }
        let n_rg = meta.num_row_groups();
        let active_rgs: Vec<usize> = (0..n_rg)
            .filter(|&g| {
                let col_meta = meta.row_group(g).column(cols.row_idx);
                if cols.row_nullable {
                    match col_meta.statistics().and_then(|s| s.null_count_opt()) {
                        Some(0) => {}
                        _ => return true,
                    }
                }
                row_group_overlaps(meta, g, cols.row_idx, min_row, max_row)
            })
            .collect();

        if active_rgs.is_empty() {
            let use_i32 = n_cols <= i32::MAX as usize;
            return Some((
                vec![0usize; n_rows + 1],
                CsrIndices::new(use_i32, 0),
                CsrData::new(as_float32, 0),
                use_i32,
            ));
        }

        let active_rows: usize = active_rgs
            .iter()
            .map(|&g| meta.row_group(g).num_rows().max(0) as usize)
            .sum();

        let row_lookup = FastLookup::from_ids(&row_ids_s);
        let col_lookup = FastLookup::from_ids(&col_ids_s);

        let mut counts: Vec<AtomicUsize> = (0..n_rows).map(|_| AtomicUsize::new(0)).collect();
        let max_hist_workers = local_hist_workers(n_rows);
        let use_local = max_hist_workers >= 2
            && active_rgs.len() >= 2
            && active_rows <= u32::MAX as usize
            && (n_rows <= 65_536 || active_rows >= n_rows * 2);

        let metas: Vec<SegMeta> = if use_local {
            let n_workers = max_hist_workers.min(active_rgs.len());
            let rgs_per = active_rgs.len().div_ceil(n_workers);
            let chunks: Vec<&[usize]> = active_rgs.chunks(rgs_per).collect();
            let results: Result<Vec<(Vec<u32>, Vec<SegMeta>)>, ()> = chunks
                .into_par_iter()
                .map(|rg_slice| -> Result<(Vec<u32>, Vec<SegMeta>), ()> {
                    let mut local = vec![0u32; n_rows];
                    let mut r_buf = Vec::with_capacity(RG_BATCH);
                    let mut c_buf = if all_cols_known {
                        Vec::new()
                    } else {
                        Vec::with_capacity(RG_BATCH)
                    };
                    let mut chunk_metas = Vec::with_capacity(rg_slice.len());
                    for &g in rg_slice {
                        let m = count_rg_local_u32(
                            &reader,
                            g,
                            cols,
                            &row_lookup,
                            &col_lookup,
                            all_cols_known,
                            &mut local,
                            &mut r_buf,
                            &mut c_buf,
                        )
                        .ok_or(())?;
                        chunk_metas.push(m);
                    }
                    Ok((local, chunk_metas))
                })
                .collect();
            let pairs = results.ok()?;
            let mut partials: Vec<Vec<u32>> = Vec::with_capacity(pairs.len());
            let mut all_metas: Vec<SegMeta> = Vec::with_capacity(active_rgs.len());
            for (p, ms) in pairs {
                partials.push(p);
                all_metas.extend(ms);
            }
            reduce_u32_histograms_into(&partials, &mut counts);
            all_metas
        } else if active_rgs.len() > 1 {
            let counts_ref: &[AtomicUsize] = &counts;
            let res: Result<Vec<SegMeta>, ()> = active_rgs
                .par_iter()
                .map(|&g| {
                    count_rg_atomic(
                        &reader,
                        g,
                        cols,
                        &row_lookup,
                        &col_lookup,
                        all_cols_known,
                        counts_ref,
                    )
                    .ok_or(())
                })
                .collect();
            res.ok()?
        } else {
            let counts_ref: &[AtomicUsize] = &counts;
            let m = count_rg_atomic(
                &reader,
                active_rgs[0],
                cols,
                &row_lookup,
                &col_lookup,
                all_cols_known,
                counts_ref,
            )?;
            vec![m]
        };

        let mut global_mono = true;
        let mut prev_last = -1_i32;
        for m in &metas {
            if m.kept == 0 {
                continue;
            }
            if !m.monotone || m.first_row < prev_last {
                global_mono = false;
                break;
            }
            prev_last = m.last_row;
        }

        let mut indptr = vec![0usize; n_rows + 1];
        let mut acc = 0usize;
        for (r, slot) in counts.iter_mut().enumerate() {
            acc += *slot.get_mut();
            indptr[r + 1] = acc;
        }
        drop(counts);
        let nnz = acc;
        if nnz > i64::MAX as usize {
            return None;
        }
        let use_i32 = nnz.max(n_cols) <= i32::MAX as usize;
        if nnz == 0 {
            return Some((
                indptr,
                CsrIndices::new(use_i32, 0),
                CsrData::new(as_float32, 0),
                use_i32,
            ));
        }

        let mut indices = CsrIndices::new(use_i32, nnz);
        let mut data = CsrData::new(as_float32, nnz);

        if global_mono {
            match (&mut indices, &mut data) {
                (CsrIndices::I32(iv), CsrData::F32(dv)) => parquet_fill_mono_typed(
                    &reader,
                    &active_rgs,
                    &metas,
                    cols,
                    &row_lookup,
                    &col_lookup,
                    iv,
                    dv,
                )?,
                (CsrIndices::I32(iv), CsrData::F64(dv)) => parquet_fill_mono_typed(
                    &reader,
                    &active_rgs,
                    &metas,
                    cols,
                    &row_lookup,
                    &col_lookup,
                    iv,
                    dv,
                )?,
                (CsrIndices::I64(iv), CsrData::F32(dv)) => parquet_fill_mono_typed(
                    &reader,
                    &active_rgs,
                    &metas,
                    cols,
                    &row_lookup,
                    &col_lookup,
                    iv,
                    dv,
                )?,
                (CsrIndices::I64(iv), CsrData::F64(dv)) => parquet_fill_mono_typed(
                    &reader,
                    &active_rgs,
                    &metas,
                    cols,
                    &row_lookup,
                    &col_lookup,
                    iv,
                    dv,
                )?,
            }
        } else {
            match (&mut indices, &mut data) {
                (CsrIndices::I32(iv), CsrData::F32(dv)) => parquet_fill_unsorted_typed(
                    &reader,
                    &active_rgs,
                    &metas,
                    cols,
                    &row_lookup,
                    &col_lookup,
                    &indptr,
                    iv,
                    dv,
                )?,
                (CsrIndices::I32(iv), CsrData::F64(dv)) => parquet_fill_unsorted_typed(
                    &reader,
                    &active_rgs,
                    &metas,
                    cols,
                    &row_lookup,
                    &col_lookup,
                    &indptr,
                    iv,
                    dv,
                )?,
                (CsrIndices::I64(iv), CsrData::F32(dv)) => parquet_fill_unsorted_typed(
                    &reader,
                    &active_rgs,
                    &metas,
                    cols,
                    &row_lookup,
                    &col_lookup,
                    &indptr,
                    iv,
                    dv,
                )?,
                (CsrIndices::I64(iv), CsrData::F64(dv)) => parquet_fill_unsorted_typed(
                    &reader,
                    &active_rgs,
                    &metas,
                    cols,
                    &row_lookup,
                    &col_lookup,
                    &indptr,
                    iv,
                    dv,
                )?,
            }
        }

        let (new_indptr, new_indices, new_data) =
            canonicalize_csr_buffers(indptr, indices, data, &is_binary_s, use_i32);
        Some((new_indptr, new_indices, new_data, use_i32))
    });

    match built {
        Some((indptr, indices, data, use_i32)) => {
            if data.is_empty() {
                Ok(Some(finish_csr_empty(py, n_rows, n_cols, as_float32)))
            } else {
                Ok(Some(finish_csr_output_typed(
                    py, indptr, indices, data, use_i32,
                )))
            }
        }
        None => Ok(None),
    }
}
