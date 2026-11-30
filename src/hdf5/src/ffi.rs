// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// Minimal Rust binding to HDF5's C library (https://www.hdfgroup.org/solutions/hdf5/), for writing
// the orbital files (see hdf5/export.rs). Hand-written against the small, stable public C API rather
// than through a Rust HDF5 crate, in the same spirit as xc/ffi.rs's libxc binding and the BLAS/MPI
// shims: only the dozen or so calls actually needed are declared, nothing else is pulled in.
//
// Everything is a plain integer handle (`hid_t`, an `int64_t` since HDF5 1.10) or a pointer, so
// there is no struct layout to keep in sync with the headers. Two HDF5 quirks are handled here so
// that callers never see them:
//   - Predefined types (`H5T_IEEE_F64LE`, ...) are macros over exported global variables
//     (`H5T_IEEE_F64LE_g`) that are only valid once `H5open()` has run; `init()` does that.
//   - `H5Dcreate`/`H5Acreate` are macros over versioned functions; the `...2` ones are named
//     explicitly, which every HDF5 from 1.8 on (including 2.x) provides.
//
// Scope: writing whole files, and reading back the numeric attributes and datasets a restart needs
// (no strings: the restart data is all `i64`/`f64`). Data layout: HDF5 is row-major, the
// caller passes `dims` in that convention and the buffer flat in that order. A column-major
// `n x m` matrix (what the rest of this crate holds) written with dims `[m, n]` therefore lands
// as `m` contiguous rows of length `n`, i.e. one column per row -- e.g. MO coefficients, one
// orbital's AO block after another, exactly as Molcas lays out `MO_VECTORS`.
//
// The library is built without thread safety on most systems (a segfault, not an error, if two
// threads call in at once, as parallel tests do), so every public
// entry point here takes one process-wide lock. The export itself runs on the driver's main
// thread, on the root rank only; the lock is a guard against misuse, not a design element.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::path::Path;
use std::sync::{Mutex, MutexGuard, Once};

type Hid = i64;
type Herr = c_int;
type Hsize = u64;

// Values from H5Fpublic.h / H5Ppublic.h / H5Epublic.h / H5Spublic.h / H5Tpublic.h; all unchanged
// between HDF5 1.10 and 2.x.
const H5F_ACC_RDONLY: c_uint = 0x0000;
const H5F_ACC_RDWR: c_uint = 0x0001;
const H5F_ACC_TRUNC: c_uint = 0x0002;
const H5P_DEFAULT: Hid = 0;
const H5E_DEFAULT: Hid = 0;
const H5S_SCALAR: c_int = 0;
const H5S_SELECT_SET: c_int = 0;
const H5T_STR_NULLPAD: c_int = 1;
const H5T_CSET_ASCII: c_int = 0;

unsafe extern "C" {
    fn H5open() -> Herr;
    fn H5Eset_auto2(stack: Hid, func: *const c_void, client_data: *mut c_void) -> Herr;

    static H5T_IEEE_F64LE_g: Hid;
    static H5T_STD_I64LE_g: Hid;
    static H5T_NATIVE_DOUBLE_g: Hid;
    static H5T_NATIVE_INT64_g: Hid;
    static H5T_C_S1_g: Hid;
    static H5P_CLS_DATASET_CREATE_ID_g: Hid;

    fn H5Pcreate(class: Hid) -> Hid;
    fn H5Pset_chunk(plist: Hid, ndims: c_int, dims: *const Hsize) -> Herr;
    fn H5Pclose(plist: Hid) -> Herr;

    fn H5Fcreate(name: *const c_char, flags: c_uint, fcpl: Hid, fapl: Hid) -> Hid;
    fn H5Fopen(name: *const c_char, flags: c_uint, fapl: Hid) -> Hid;
    fn H5Fclose(file: Hid) -> Herr;

    fn H5Screate(class: c_int) -> Hid;
    fn H5Screate_simple(rank: c_int, dims: *const Hsize, maxdims: *const Hsize) -> Hid;
    fn H5Sclose(space: Hid) -> Herr;
    fn H5Sselect_hyperslab(space: Hid, op: c_int, start: *const Hsize, stride: *const Hsize, count: *const Hsize, block: *const Hsize) -> Herr;
    fn H5Sget_simple_extent_ndims(space: Hid) -> c_int;
    fn H5Sget_simple_extent_dims(space: Hid, dims: *mut Hsize, maxdims: *mut Hsize) -> c_int;

    fn H5Tcopy(dtype: Hid) -> Hid;
    fn H5Tset_size(dtype: Hid, size: usize) -> Herr;
    fn H5Tset_strpad(dtype: Hid, pad: c_int) -> Herr;
    fn H5Tset_cset(dtype: Hid, cset: c_int) -> Herr;
    fn H5Tclose(dtype: Hid) -> Herr;

    fn H5Dcreate2(loc: Hid, name: *const c_char, dtype: Hid, space: Hid, lcpl: Hid, dcpl: Hid, dapl: Hid) -> Hid;
    fn H5Dwrite(dset: Hid, mem_type: Hid, mem_space: Hid, file_space: Hid, xfer: Hid, buf: *const c_void) -> Herr;
    fn H5Dopen2(loc: Hid, name: *const c_char, dapl: Hid) -> Hid;
    fn H5Dget_space(dset: Hid) -> Hid;
    fn H5Dget_type(dset: Hid) -> Hid;
    fn H5Tget_size(dtype: Hid) -> usize;
    fn H5Tis_variable_str(dtype: Hid) -> c_int;
    fn H5Dread(dset: Hid, mem_type: Hid, mem_space: Hid, file_space: Hid, xfer: Hid, buf: *mut c_void) -> Herr;
    fn H5Dclose(dset: Hid) -> Herr;

    fn H5Acreate2(loc: Hid, name: *const c_char, dtype: Hid, space: Hid, acpl: Hid, aapl: Hid) -> Hid;
    fn H5Awrite(attr: Hid, mem_type: Hid, buf: *const c_void) -> Herr;
    fn H5Aopen(loc: Hid, name: *const c_char, aapl: Hid) -> Hid;
    fn H5Aexists(loc: Hid, name: *const c_char) -> c_int;
    fn H5Aget_space(attr: Hid) -> Hid;
    fn H5Aread(attr: Hid, mem_type: Hid, buf: *mut c_void) -> Herr;
    fn H5Aget_type(attr: Hid) -> Hid;
    fn H5Aclose(attr: Hid) -> Herr;

    fn H5Lexists(loc: Hid, name: *const c_char, lapl: Hid) -> c_int;
}

/// One-time setup: make the predefined-type globals valid, and stop the library printing its own
/// error stack to stderr (every failure is reported through a `Result` instead).
fn init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| unsafe {
        H5open();
        H5Eset_auto2(H5E_DEFAULT, std::ptr::null(), std::ptr::null_mut());
    });
}

/// A dataset open for writing in blocks (`H5File::chunked_dataset_f64`); closed when dropped. `dset` is only `None`
/// while being dropped.
pub struct H5Dataset<'f> {
    dset: Option<Owned>,
    name: String,
    dims: Vec<u64>,
    _file: &'f H5File,
}

impl Drop for H5Dataset<'_> {
    fn drop(&mut self) {
        let _guard = lock();
        self.dset.take();
    }
}

impl H5Dataset<'_> {
    /// Writes the block of row-major extent `count` at `offset`; `data` is flat in that order.
    pub fn write_block(&self, offset: &[u64], count: &[u64], data: &[f64]) -> Result<(), String> {
        let _guard = lock();
        let name = &self.name;
        let len: u64 = count.iter().product();
        if offset.len() != self.dims.len() || count.len() != self.dims.len() || offset.iter().zip(count).zip(&self.dims).any(|((&o, &c), &d)| o + c > d) {
            return Err(format!("HDF5: block {count:?} at {offset:?} is outside dataset '{name}' of dims {:?}", self.dims));
        }
        if len != data.len() as u64 {
            return Err(format!("HDF5: block {count:?} of dataset '{name}' has {len} elements but {} were given", data.len()));
        }
        let dset = self.dset.as_ref().expect("open until dropped").id;
        let file_space = Owned::new(unsafe { H5Dget_space(dset) }, H5Sclose, "read the dataset's dataspace")?;
        check(
            unsafe { H5Sselect_hyperslab(file_space.id, H5S_SELECT_SET, offset.as_ptr(), std::ptr::null(), count.as_ptr(), std::ptr::null()) },
            &format!("selecting a block of dataset '{name}'"),
        )?;
        let memory_space = space(Some(count))?;
        let kind = kind_f64();
        check(
            unsafe { H5Dwrite(dset, kind.mem_type, memory_space.id, file_space.id, H5P_DEFAULT, data.as_ptr().cast()) },
            &format!("writing a block of dataset '{name}'"),
        )
    }
}

/// Serializes every call into libhdf5 in this process (see the header comment). Not re-entrant:
/// taken only by the public entry points, never by the private helpers they call. A poisoned lock
/// (a panic while holding it) is still usable -- the library keeps no state of ours to corrupt.
fn lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A handle that is closed when dropped, so no early return can leak one.
struct Owned {
    id: Hid,
    close: unsafe extern "C" fn(Hid) -> Herr,
}

impl Owned {
    fn new(id: Hid, close: unsafe extern "C" fn(Hid) -> Herr, what: &str) -> Result<Owned, String> {
        if id < 0 { Err(format!("HDF5: could not {what}")) } else { Ok(Owned { id, close }) }
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        unsafe { (self.close)(self.id) };
    }
}

fn check(status: Herr, what: &str) -> Result<(), String> {
    if status < 0 { Err(format!("HDF5: {what} failed")) } else { Ok(()) }
}

fn c_name(name: &str) -> Result<CString, String> {
    CString::new(name).map_err(|_| format!("HDF5: name '{name}' contains a NUL byte"))
}

/// An open file: created for writing (truncating any existing one), or an existing one opened. `file` is only `None`
/// after `close`, which has already closed it.
pub struct H5File {
    file: Option<Owned>,
}

impl Drop for H5File {
    fn drop(&mut self) {
        let _guard = lock();
        self.file.take();
    }
}

/// What a write is of: the type as stored in the file, the matching in-memory type, and (for
/// fixed-width strings) the type handle that has to stay alive for the duration of the call.
struct Kind {
    file_type: Hid,
    mem_type: Hid,
    _own: Option<Owned>,
}

fn kind_f64() -> Kind {
    Kind { file_type: unsafe { H5T_IEEE_F64LE_g }, mem_type: unsafe { H5T_NATIVE_DOUBLE_g }, _own: None }
}

fn kind_i64() -> Kind {
    Kind { file_type: unsafe { H5T_STD_I64LE_g }, mem_type: unsafe { H5T_NATIVE_INT64_g }, _own: None }
}

/// Fixed-width, NUL-padded ASCII string of `width` bytes: what Molcas's own files use for labels.
fn kind_ascii(width: usize) -> Result<Kind, String> {
    let dtype = Owned::new(unsafe { H5Tcopy(H5T_C_S1_g) }, H5Tclose, "create string type")?;
    check(unsafe { H5Tset_size(dtype.id, width) }, "H5Tset_size")?;
    check(unsafe { H5Tset_strpad(dtype.id, H5T_STR_NULLPAD) }, "H5Tset_strpad")?;
    check(unsafe { H5Tset_cset(dtype.id, H5T_CSET_ASCII) }, "H5Tset_cset")?;
    Ok(Kind { file_type: dtype.id, mem_type: dtype.id, _own: Some(dtype) })
}

/// `values` packed into one `width`-wide, NUL-padded slot each.
fn pack_ascii(values: &[&str], width: usize) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; values.len() * width];
    for (slot, v) in buf.chunks_exact_mut(width).zip(values) {
        if !v.is_ascii() || v.len() > width {
            return Err(format!("HDF5: string '{v}' is not ASCII of at most {width} bytes"));
        }
        slot[..v.len()].copy_from_slice(v.as_bytes());
    }
    Ok(buf)
}

/// A dataspace: scalar for `None`, otherwise a simple one of the given row-major dimensions.
fn space(dims: Option<&[u64]>) -> Result<Owned, String> {
    match dims {
        None => Owned::new(unsafe { H5Screate(H5S_SCALAR) }, H5Sclose, "create scalar dataspace"),
        Some(d) => Owned::new(
            unsafe { H5Screate_simple(d.len() as c_int, d.as_ptr(), std::ptr::null()) },
            H5Sclose,
            "create dataspace",
        ),
    }
}

/// The dimensions of a simple dataspace and its total element count (a scalar has none and one).
fn extent(space: &Owned, what: &str) -> Result<(Vec<u64>, usize), String> {
    let rank = unsafe { H5Sget_simple_extent_ndims(space.id) };
    if rank < 0 {
        return Err(format!("HDF5: cannot determine the shape of '{what}'"));
    }
    let mut dims = vec![0u64; rank as usize];
    if rank > 0 {
        check(unsafe { H5Sget_simple_extent_dims(space.id, dims.as_mut_ptr(), std::ptr::null_mut()) }, "reading dimensions")?;
    }
    let len = dims.iter().product::<u64>() as usize;
    Ok((dims, len))
}

impl H5File {
    /// Creates the file at `path` for writing, truncating any existing one.
    pub fn create(path: &Path) -> Result<H5File, String> {
        let _guard = lock();
        init();
        let name = c_name(&path.to_string_lossy())?;
        let file = Owned::new(
            unsafe { H5Fcreate(name.as_ptr(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT) },
            H5Fclose,
            &format!("create file {}", path.display()),
        )?;
        Ok(H5File { file: Some(file) })
    }

    /// Closes the file and reports whether that succeeded. Merely dropping it also closes, but
    /// can't tell you a final flush to disk failed -- call this for anything that matters.
    pub fn close(mut self) -> Result<(), String> {
        let status = {
            let _guard = lock();
            let file = self.file.take().expect("file is open until close");
            let id = file.id;
            std::mem::forget(file);
            unsafe { H5Fclose(id) }
        };
        check(status, "closing the file (flushing to disk)")
    }

    /// Opens an existing file for reading.
    pub fn open(path: &Path) -> Result<H5File, String> {
        let _guard = lock();
        init();
        let name = c_name(&path.to_string_lossy())?;
        let file = Owned::new(
            unsafe { H5Fopen(name.as_ptr(), H5F_ACC_RDONLY, H5P_DEFAULT) },
            H5Fclose,
            &format!("open file {}", path.display()),
        )?;
        Ok(H5File { file: Some(file) })
    }

    /// Opens an existing file for reading and writing (datasets and attributes added to what it holds).
    pub fn open_rw(path: &Path) -> Result<H5File, String> {
        let _guard = lock();
        init();
        let name = c_name(&path.to_string_lossy())?;
        let file = Owned::new(
            unsafe { H5Fopen(name.as_ptr(), H5F_ACC_RDWR, H5P_DEFAULT) },
            H5Fclose,
            &format!("open file {} for writing", path.display()),
        )?;
        Ok(H5File { file: Some(file) })
    }

    /// Whether the file's root has the attribute `name`.
    pub fn has_attr(&self, name: &str) -> bool {
        let _guard = lock();
        c_name(name).map(|n| unsafe { H5Aexists(self.id(), n.as_ptr()) } > 0).unwrap_or(false)
    }

    /// Whether the file has the dataset `name`.
    pub fn has_dataset(&self, name: &str) -> bool {
        let _guard = lock();
        c_name(name).map(|n| unsafe { H5Lexists(self.id(), n.as_ptr(), H5P_DEFAULT) } > 0).unwrap_or(false)
    }

    /// An `i64` attribute, scalar or array, as a flat vector.
    pub fn read_attr_i64(&self, name: &str) -> Result<Vec<i64>, String> {
        self.read_attr(name, unsafe { H5T_NATIVE_INT64_g })
    }

    /// An `f64` attribute, scalar or array, as a flat vector.
    pub fn read_attr_f64(&self, name: &str) -> Result<Vec<f64>, String> {
        self.read_attr(name, unsafe { H5T_NATIVE_DOUBLE_g })
    }

    /// An `f64` dataset: its row-major dimensions, and its data flat in that order.
    pub fn read_dataset_f64(&self, name: &str) -> Result<(Vec<u64>, Vec<f64>), String> {
        self.read_dataset(name, unsafe { H5T_NATIVE_DOUBLE_g })
    }

    /// An `i64` dataset: its row-major dimensions, and its data flat in that order.
    pub fn read_dataset_i64(&self, name: &str) -> Result<(Vec<u64>, Vec<i64>), String> {
        self.read_dataset(name, unsafe { H5T_NATIVE_INT64_g })
    }

    /// The block of row-major extent `count` at `offset` of an `f64` dataset, flat in that order (a chunk never written
    /// reads as zero).
    pub fn read_block_f64(&self, name: &str, offset: &[u64], count: &[u64]) -> Result<Vec<f64>, String> {
        let _guard = lock();
        let cname = c_name(name)?;
        let dset = Owned::new(unsafe { H5Dopen2(self.id(), cname.as_ptr(), H5P_DEFAULT) }, H5Dclose, &format!("open dataset '{name}'"))?;
        let file_space = Owned::new(unsafe { H5Dget_space(dset.id) }, H5Sclose, "read the dataset's dataspace")?;
        let (dims, _) = extent(&file_space, name)?;
        if offset.len() != dims.len() || count.len() != dims.len() || offset.iter().zip(count).zip(&dims).any(|((&o, &c), &d)| o + c > d) {
            return Err(format!("HDF5: block {count:?} at {offset:?} is outside dataset '{name}' of dims {dims:?}"));
        }
        check(
            unsafe { H5Sselect_hyperslab(file_space.id, H5S_SELECT_SET, offset.as_ptr(), std::ptr::null(), count.as_ptr(), std::ptr::null()) },
            &format!("selecting a block of dataset '{name}'"),
        )?;
        let memory_space = space(Some(count))?;
        let mut data = vec![0.0; count.iter().product::<u64>() as usize];
        check(
            unsafe { H5Dread(dset.id, H5T_NATIVE_DOUBLE_g, memory_space.id, file_space.id, H5P_DEFAULT, data.as_mut_ptr().cast()) },
            &format!("reading a block of dataset '{name}'"),
        )?;
        Ok(data)
    }

    /// A scalar fixed-width ASCII attribute, its padding (NULs or spaces) removed.
    pub fn read_attr_ascii(&self, name: &str) -> Result<String, String> {
        let _guard = lock();
        let cname = c_name(name)?;
        let attr = Owned::new(unsafe { H5Aopen(self.id(), cname.as_ptr(), H5P_DEFAULT) }, H5Aclose, &format!("open attribute '{name}'"))?;
        let file_type = Owned::new(unsafe { H5Aget_type(attr.id) }, H5Tclose, &format!("read the type of attribute '{name}'"))?;
        if unsafe { H5Tis_variable_str(file_type.id) } > 0 {
            return Err(format!("HDF5: attribute '{name}' holds a variable-length string; write it as fixed-width ASCII"));
        }
        let width = unsafe { H5Tget_size(file_type.id) };
        if width == 0 {
            return Err(format!("HDF5: attribute '{name}' is not a string"));
        }
        let mem = kind_ascii(width)?;
        let mut buf = vec![0u8; width];
        check(unsafe { H5Aread(attr.id, mem.mem_type, buf.as_mut_ptr().cast()) }, &format!("reading attribute '{name}'"))?;
        let text = std::str::from_utf8(&buf).map_err(|_| format!("HDF5: attribute '{name}' is not ASCII"))?;
        Ok(text.trim_end_matches(['\0', ' ']).to_string())
    }

    fn read_attr<T: Default + Clone>(&self, name: &str, mem_type: Hid) -> Result<Vec<T>, String> {
        let _guard = lock();
        let cname = c_name(name)?;
        let attr = Owned::new(unsafe { H5Aopen(self.id(), cname.as_ptr(), H5P_DEFAULT) }, H5Aclose, &format!("open attribute '{name}'"))?;
        let sp = Owned::new(unsafe { H5Aget_space(attr.id) }, H5Sclose, "read the attribute's dataspace")?;
        let (_, len) = extent(&sp, name)?;
        let mut data = vec![T::default(); len];
        check(unsafe { H5Aread(attr.id, mem_type, data.as_mut_ptr().cast()) }, &format!("reading attribute '{name}'"))?;
        Ok(data)
    }

    fn read_dataset<T: Default + Clone>(&self, name: &str, mem_type: Hid) -> Result<(Vec<u64>, Vec<T>), String> {
        let _guard = lock();
        let cname = c_name(name)?;
        let dset = Owned::new(unsafe { H5Dopen2(self.id(), cname.as_ptr(), H5P_DEFAULT) }, H5Dclose, &format!("open dataset '{name}'"))?;
        let sp = Owned::new(unsafe { H5Dget_space(dset.id) }, H5Sclose, "read the dataset's dataspace")?;
        let (dims, len) = extent(&sp, name)?;
        let mut data = vec![T::default(); len];
        check(
            unsafe { H5Dread(dset.id, mem_type, 0, 0, H5P_DEFAULT, data.as_mut_ptr().cast()) },
            &format!("reading dataset '{name}'"),
        )?;
        Ok((dims, data))
    }

    fn id(&self) -> Hid {
        self.file.as_ref().expect("file is open until close").id
    }

    fn write_dataset(&self, name: &str, dims: &[u64], kind: Kind, len: usize, buf: *const c_void) -> Result<(), String> {
        let expected: u64 = dims.iter().product();
        if expected != len as u64 {
            return Err(format!("HDF5: dataset '{name}' has dims {dims:?} ({expected} elements) but {len} were given"));
        }
        let cname = c_name(name)?;
        let sp = space(Some(dims))?;
        let dset = Owned::new(
            unsafe { H5Dcreate2(self.id(), cname.as_ptr(), kind.file_type, sp.id, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT) },
            H5Dclose,
            &format!("create dataset '{name}'"),
        )?;
        check(unsafe { H5Dwrite(dset.id, kind.mem_type, 0, 0, H5P_DEFAULT, buf) }, &format!("writing dataset '{name}'"))
    }

    fn write_attr(&self, name: &str, dims: Option<&[u64]>, kind: Kind, buf: *const c_void) -> Result<(), String> {
        let cname = c_name(name)?;
        let sp = space(dims)?;
        let attr = Owned::new(
            unsafe { H5Acreate2(self.id(), cname.as_ptr(), kind.file_type, sp.id, H5P_DEFAULT, H5P_DEFAULT) },
            H5Aclose,
            &format!("create attribute '{name}'"),
        )?;
        check(unsafe { H5Awrite(attr.id, kind.mem_type, buf) }, &format!("writing attribute '{name}'"))
    }

    /// An `f64` dataset of row-major `dims`, stored in chunks of `chunk` and filled block by block
    /// (`H5Dataset::write_block`). A chunk never written takes no space in the file and reads as zero, which is how a
    /// dataset only partly filled (the upper triangle of a state-pair array) stays the size of what it holds.
    pub fn chunked_dataset_f64(&self, name: &str, dims: &[u64], chunk: &[u64]) -> Result<H5Dataset<'_>, String> {
        let _guard = lock();
        if chunk.len() != dims.len() || chunk.iter().zip(dims).any(|(&c, &d)| c == 0 || c > d) {
            return Err(format!("HDF5: dataset '{name}': chunk {chunk:?} does not fit dims {dims:?}"));
        }
        let cname = c_name(name)?;
        let sp = space(Some(dims))?;
        let plist = Owned::new(unsafe { H5Pcreate(H5P_CLS_DATASET_CREATE_ID_g) }, H5Pclose, "create a dataset property list")?;
        check(unsafe { H5Pset_chunk(plist.id, chunk.len() as c_int, chunk.as_ptr()) }, &format!("chunking dataset '{name}'"))?;
        let kind = kind_f64();
        let dset = Owned::new(
            unsafe { H5Dcreate2(self.id(), cname.as_ptr(), kind.file_type, sp.id, H5P_DEFAULT, plist.id, H5P_DEFAULT) },
            H5Dclose,
            &format!("create dataset '{name}'"),
        )?;
        Ok(H5Dataset { dset: Some(dset), name: name.to_string(), dims: dims.to_vec(), _file: self })
    }

    /// `f64` dataset of row-major `dims`; `data` is flat in that order.
    pub fn dataset_f64(&self, name: &str, dims: &[u64], data: &[f64]) -> Result<(), String> {
        let _guard = lock();
        self.write_dataset(name, dims, kind_f64(), data.len(), data.as_ptr().cast())
    }

    /// `i64` dataset of row-major `dims`; `data` is flat in that order.
    pub fn dataset_i64(&self, name: &str, dims: &[u64], data: &[i64]) -> Result<(), String> {
        let _guard = lock();
        self.write_dataset(name, dims, kind_i64(), data.len(), data.as_ptr().cast())
    }

    /// A one-dimensional dataset of fixed-width ASCII strings, each with its padding (NULs or
    /// spaces) removed. Variable-length strings (what h5py writes for Python `str` by default) are
    /// refused with a message saying so, rather than misread.
    pub fn read_dataset_ascii(&self, name: &str) -> Result<Vec<String>, String> {
        let _guard = lock();
        let cname = c_name(name)?;
        let dset = Owned::new(unsafe { H5Dopen2(self.id(), cname.as_ptr(), H5P_DEFAULT) }, H5Dclose, &format!("open dataset '{name}'"))?;
        let file_type = Owned::new(unsafe { H5Dget_type(dset.id) }, H5Tclose, &format!("read the type of dataset '{name}'"))?;
        if unsafe { H5Tis_variable_str(file_type.id) } > 0 {
            return Err(format!(
                "HDF5: dataset '{name}' holds variable-length strings; write it as fixed-width ASCII (e.g. numpy dtype 'S1')"
            ));
        }
        let width = unsafe { H5Tget_size(file_type.id) };
        if width == 0 {
            return Err(format!("HDF5: dataset '{name}' is not a string dataset"));
        }
        let sp = Owned::new(unsafe { H5Dget_space(dset.id) }, H5Sclose, "read the dataset's dataspace")?;
        let (_, len) = extent(&sp, name)?;
        let mem = kind_ascii(width)?;
        let mut buf = vec![0u8; len * width];
        check(unsafe { H5Dread(dset.id, mem.mem_type, 0, 0, H5P_DEFAULT, buf.as_mut_ptr().cast()) }, &format!("reading dataset '{name}'"))?;
        buf.chunks_exact(width)
            .map(|slot| {
                let text = std::str::from_utf8(slot).map_err(|_| format!("HDF5: dataset '{name}' is not ASCII"))?;
                Ok(text.trim_end_matches(['\0', ' ']).to_string())
            })
            .collect()
    }

    /// One-dimensional dataset of fixed-width (`width` bytes), NUL-padded ASCII strings.
    pub fn dataset_ascii(&self, name: &str, width: usize, values: &[&str]) -> Result<(), String> {
        let _guard = lock();
        let packed = pack_ascii(values, width)?;
        self.write_dataset(name, &[values.len() as u64], kind_ascii(width)?, values.len(), packed.as_ptr().cast())
    }

    /// A scalar `f64` attribute.
    pub fn attr_f64(&self, name: &str, value: f64) -> Result<(), String> {
        let _guard = lock();
        self.write_attr(name, None, kind_f64(), (&value as *const f64).cast())
    }

    /// A scalar `i64` attribute.
    pub fn attr_i64(&self, name: &str, value: i64) -> Result<(), String> {
        let _guard = lock();
        self.write_attr(name, None, kind_i64(), (&value as *const i64).cast())
    }

    /// One-dimensional `i64` attribute (an array, even of one element -- not the same as a scalar).
    pub fn attr_i64_array(&self, name: &str, values: &[i64]) -> Result<(), String> {
        let _guard = lock();
        self.write_attr(name, Some(&[values.len() as u64]), kind_i64(), values.as_ptr().cast())
    }

    /// One-dimensional `f64` attribute.
    pub fn attr_f64_array(&self, name: &str, values: &[f64]) -> Result<(), String> {
        let _guard = lock();
        self.write_attr(name, Some(&[values.len() as u64]), kind_f64(), values.as_ptr().cast())
    }

    /// Scalar fixed-width ASCII string attribute.
    pub fn attr_ascii(&self, name: &str, width: usize, value: &str) -> Result<(), String> {
        let _guard = lock();
        let packed = pack_ascii(&[value], width)?;
        self.write_attr(name, None, kind_ascii(width)?, packed.as_ptr().cast())
    }

    /// One-dimensional fixed-width ASCII string attribute.
    pub fn attr_ascii_array(&self, name: &str, width: usize, values: &[&str]) -> Result<(), String> {
        let _guard = lock();
        let packed = pack_ascii(values, width)?;
        self.write_attr(name, Some(&[values.len() as u64]), kind_ascii(width)?, packed.as_ptr().cast())
    }
}

/// Tests that create or open HDF5 files must not run concurrently with tests that spawn a reader
/// (`python3`, `h5dump`): HDF5 does not open files close-on-exec, so a child spawned while another
/// test has a file open inherits it and keeps its `flock` alive after that test closed it, and the
/// next open of the file fails. Every test that touches an HDF5 file holds this for its whole body.
/// (The driver spawns no children, so it is not affected.)
#[cfg(test)]
pub fn serialize_hdf5_tests() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn temp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("facett_h5_ffi_{}_{}.h5", std::process::id(), name))
    }

    /// `h5dump` output for `path`, or `None` where the tool isn't installed (the test then only
    /// checks that writing succeeded).
    fn dump(path: &Path) -> Option<String> {
        let out = Command::new("h5dump").env("HDF5_USE_FILE_LOCKING", "FALSE").arg(path).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
    }

    #[test]
    fn writes_every_kind_of_value_the_orbital_files_need() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let path = temp("kinds");
        let f = H5File::create(&path).unwrap();
        f.attr_i64("NSYM", 1).unwrap();
        f.attr_i64_array("NBAS", &[7]).unwrap();
        f.attr_f64("POTNUC", 9.5).unwrap();
        f.attr_ascii("MOLCAS_MODULE", 3, "SCF").unwrap();
        f.attr_ascii_array("IRREP_LABELS", 3, &["a"]).unwrap();
        f.dataset_f64("MO_ENERGIES", &[3], &[-1.5, 0.25, 2.0]).unwrap();
        // 2 rows x 3 columns, row-major.
        f.dataset_f64("CENTER_COORDINATES", &[2, 3], &[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]).unwrap();
        f.dataset_i64("BASIS_FUNCTION_IDS", &[2, 4], &[1, 1, 0, 0, 1, 2, -2, 3]).unwrap();
        f.dataset_ascii("CENTER_LABELS", 6, &["H1", "X1"]).unwrap();
        f.close().unwrap();

        assert!(std::fs::metadata(&path).unwrap().len() > 0);
        if let Some(out) = dump(&path) {
            // Types and shapes, as Molcas's own files (and so pegamoid) expect them.
            assert!(out.contains("ATTRIBUTE \"NBAS\"") && out.contains("DATASPACE  SIMPLE { ( 1 ) / ( 1 ) }"), "{out}");
            assert!(out.contains("ATTRIBUTE \"NSYM\"") && out.contains("H5T_STD_I64LE") && out.contains("DATASPACE  SCALAR"), "{out}");
            assert!(out.contains("DATASET \"CENTER_COORDINATES\"") && out.contains("( 2, 3 )"), "{out}");
            assert!(out.contains("(1,0): 1.0, 2.0, 3.0") || out.contains("(1,0): 1, 2, 3"), "{out}");
            assert!(out.contains("STRSIZE 6;") && out.contains("H5T_STR_NULLPAD") && out.contains("\"X1"), "{out}");
            assert!(out.contains("(1,0): 1, 2, -2, 3"), "{out}");
        }
        std::fs::remove_file(&path).ok();
    }

    /// Reads a file back the way pegamoid does (see its read_h5_basis/read_h5_MO): `NBAS` must be
    /// an array (it slices and sums it), labels come back as bytes to `.decode('ascii')`, and
    /// numeric datasets must have the shapes given. Skipped where python3/h5py isn't installed.
    #[test]
    fn h5py_reads_the_file_the_way_pegamoid_does() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let path = temp("h5py");
        let f = H5File::create(&path).unwrap();
        f.attr_i64("NSYM", 1).unwrap();
        f.attr_i64_array("NBAS", &[3]).unwrap();
        f.attr_ascii_array("IRREP_LABELS", 3, &["a"]).unwrap();
        f.attr_ascii("MOLCAS_MODULE", 3, "SCF").unwrap();
        f.attr_f64("POTNUC", 9.5).unwrap();
        f.dataset_ascii("CENTER_LABELS", 6, &["H1", "X1"]).unwrap();
        f.dataset_f64("CENTER_COORDINATES", &[2, 3], &[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]).unwrap();
        f.dataset_i64("BASIS_FUNCTION_IDS", &[2, 4], &[1, 1, 0, 0, 1, 2, -2, 3]).unwrap();
        // Flat, one orbital's AO block after another, as MO_VECTORS is read (`mo_cf[j:j+b]`).
        f.dataset_f64("MO_VECTORS", &[6], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        f.close().unwrap();

        let script = r#"
import sys
try:
    import h5py
except ImportError:
    sys.exit(3)
f = h5py.File(sys.argv[1], 'r')
assert f.attrs['NSYM'] == 1
assert list(f.attrs['NBAS']) == [3] and sum(f.attrs['NBAS']) == 3
assert [i.decode('ascii').strip() for i in f.attrs['IRREP_LABELS']] == ['a']
assert f.attrs['MOLCAS_MODULE'].decode('ascii') == 'SCF'
assert f.attrs['POTNUC'] == 9.5
assert [str(l.decode('ascii')).strip() for l in f['CENTER_LABELS'][:]] == ['H1', 'X1']
assert f['CENTER_COORDINATES'][:].shape == (2, 3) and list(f['CENTER_COORDINATES'][1]) == [1.0, 2.0, 3.0]
assert f['BASIS_FUNCTION_IDS'][:].tolist() == [[1, 1, 0, 0], [1, 2, -2, 3]]
assert list(f['MO_VECTORS'][3:6]) == [4.0, 5.0, 6.0]
"#;
        // No file locking for the reader -- see hdf5/export.rs's test helper for why.
        match Command::new("python3").env("HDF5_USE_FILE_LOCKING", "FALSE").arg("-c").arg(script).arg(&path).output() {
            Ok(out) if out.status.code() == Some(3) => {} // no h5py
            Ok(out) => assert!(out.status.success(), "h5py could not read the file as pegamoid does:\n{}", String::from_utf8_lossy(&out.stderr)),
            Err(_) => {} // no python3
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn reads_back_what_was_written_with_its_shape() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let path = temp("readback");
        let f = H5File::create(&path).unwrap();
        f.attr_i64("N_AO", 7).unwrap();
        f.attr_i64_array("NBAS", &[7, 3]).unwrap();
        f.attr_f64("ENERGY", -74.5).unwrap();
        f.dataset_f64("MO_VECTORS", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        f.dataset_i64("IDS", &[3], &[-1, 0, 42]).unwrap();
        f.close().unwrap();

        let f = H5File::open(&path).unwrap();
        assert_eq!(f.read_attr_i64("N_AO").unwrap(), vec![7]);
        assert_eq!(f.read_attr_i64("NBAS").unwrap(), vec![7, 3]);
        assert_eq!(f.read_attr_f64("ENERGY").unwrap(), vec![-74.5]);
        assert_eq!(f.read_dataset_f64("MO_VECTORS").unwrap(), (vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        assert_eq!(f.read_dataset_i64("IDS").unwrap(), (vec![3], vec![-1, 0, 42]));
        assert!(f.has_attr("N_AO") && !f.has_attr("NOPE"));
        assert!(f.has_dataset("IDS") && !f.has_dataset("NOPE"));
        // Asking for something that isn't there is an error, not garbage.
        assert!(f.read_attr_i64("NOPE").is_err() && f.read_dataset_f64("NOPE").is_err());
        drop(f);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn opening_a_missing_or_non_hdf5_file_is_an_error() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        assert!(H5File::open(Path::new("/nonexistent-directory/x.h5")).is_err());
        let path = temp("not_hdf5");
        std::fs::write(&path, b"this is not an HDF5 file").unwrap();
        assert!(H5File::open(&path).is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn rejects_mismatched_sizes_and_bad_strings_instead_of_writing_garbage() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let path = temp("errors");
        let f = H5File::create(&path).unwrap();
        assert!(f.dataset_f64("A", &[2, 3], &[1.0; 5]).unwrap_err().contains("6"));
        assert!(f.dataset_ascii("B", 3, &["toolong"]).is_err());
        assert!(f.dataset_ascii("C", 8, &["café"]).is_err(), "non-ASCII");
        assert!(f.attr_f64("bad\0name", 1.0).is_err());
        drop(f);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn reports_a_file_that_cannot_be_created() {
        let _serial = crate::ffi::serialize_hdf5_tests();
        let err = H5File::create(Path::new("/nonexistent-directory/x.h5")).err().unwrap();
        assert!(err.contains("could not create file"), "{err}");
    }
}
