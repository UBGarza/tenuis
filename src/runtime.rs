//! Loading ONNX Runtime, checking its version and owning its environment.

use crate::{Error, sys};
use std::ffi::CStr;
use std::fmt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

/// The oldest runtime tenuis accepts. Kept apart from the bindings' `ORT_API_VERSION`,
/// so regenerating the bindings from newer headers doesn't raise it.
const MIN_VERSION: &str = "1.32.0";
const MIN_MAJOR_MINOR: (u32, u32) = (1, 32);
const MIN_API_VERSION: u32 = 32;

/// The ONNX Runtime C API function table.
#[derive(Clone, Copy)]
pub(crate) struct Api {
    /// Points into the runtime library, which is never unloaded once this exists.
    /// Don't turn it into a reference: the table may be shorter than `OrtApi`, which
    /// describes the version the bindings came from.
    table: *const sys::OrtApi,
}

// SAFETY: the table is immutable static data in a library that stays loaded.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

/// Lists the C API functions tenuis calls. `Api::new` checks that each is present, and
/// `ort!` compiles only for functions listed here.
macro_rules! required_functions {
    ($($name:ident,)*) => {
        #[allow(non_upper_case_globals)]
        pub(crate) mod required {
            $(pub(crate) const $name: () = {
                // The function must exist in the version requested from GetApi, or the
                // read in `ort!` could be past the end of the runtime's table.
                // The second name is the last function of MIN_API_VERSION.
                assert!(
                    std::mem::offset_of!(crate::sys::OrtApi, $name)
                        <= std::mem::offset_of!(crate::sys::OrtApi, EpDevice_GetMemoryCapacity)
                );
            };)*
        }

        impl Api {
            /// Fails with the name of the first function missing from the table.
            ///
            /// # Safety
            /// `table` must come from `GetApi(MIN_API_VERSION)` of a library that stays
            /// loaded for as long as the result is used.
            unsafe fn new(table: *const sys::OrtApi) -> Result<Api, &'static str> {
                $(
                    // SAFETY: the table covers every function of MIN_API_VERSION, and
                    // `required` checks that this is one of them.
                    if unsafe { (&raw const (*table).$name).read() }.is_none() {
                        return Err(stringify!($name));
                    }
                )*
                Ok(Api { table })
            }
        }
    };
}

required_functions! {
    AllocatorFree,
    CastTypeInfoToTensorInfo,
    CreateEnv,
    CreateSession,
    CreateSessionOptions,
    CreateTensorAsOrtValue,
    DisableTelemetryEvents,
    GetAllocatorWithDefaultOptions,
    GetDimensions,
    GetDimensionsCount,
    GetErrorMessage,
    GetTensorElementType,
    GetTensorMutableData,
    GetTensorTypeAndShape,
    ReleaseEnv,
    ReleaseSession,
    ReleaseSessionOptions,
    ReleaseStatus,
    ReleaseTensorTypeAndShapeInfo,
    ReleaseTypeInfo,
    ReleaseValue,
    Run,
    SessionGetInputCount,
    SessionGetInputName,
    SessionGetInputTypeInfo,
    SessionGetOutputCount,
    SessionGetOutputName,
    SessionGetOutputTypeInfo,
    SetIntraOpNumThreads,
}

/// Calls a C API function: `ort!(api, CreateEnv(level, id, &mut env))`. Without arguments,
/// gives the function itself: `ort!(api, ReleaseValue)`. Needs `unsafe`, because a call must
/// meet that function's contract in the C header.
macro_rules! ort {
    ($api:expr, $name:ident) => {{
        const _: () = $crate::runtime::required::$name;
        (&raw const (*$api.table()).$name)
            .read()
            .expect("checked in Api::new")
    }};
    ($api:expr, $name:ident($($arg:expr),* $(,)?)) => {
        ort!($api, $name)($($arg),*)
    };
}
pub(crate) use ort;

impl Api {
    pub(crate) fn table(&self) -> *const sys::OrtApi {
        self.table
    }

    /// Turns a status from the C API into a result, and releases it.
    ///
    /// # Safety
    /// `status` must be null or an unreleased status returned by this runtime.
    pub(crate) unsafe fn check(&self, status: sys::OrtStatusPtr) -> Result<(), Error> {
        if status.is_null() {
            return Ok(());
        }
        // SAFETY: the status is valid until released, and its message lives as long.
        let message = unsafe {
            let message = CStr::from_ptr(ort!(self, GetErrorMessage(status)))
                .to_string_lossy()
                .into_owned();
            ort!(self, ReleaseStatus(status));
            message
        };
        Err(Error::Ort { message })
    }
}

/// A loaded ONNX Runtime library and its environment. Clones share both.
///
/// A process can use one runtime library. Once a load succeeds the library stays loaded
/// until the process ends, and loading a different path fails.
#[derive(Clone)]
pub struct Runtime(Arc<Inner>);

struct Inner {
    api: Api,
    env: *mut sys::OrtEnv,
    version: String,
    path: PathBuf,
}

// SAFETY: the environment is only passed to CreateSession, which takes it as const, and
// released once, in `drop`. ONNX Runtime guards its creation and release with a mutex.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

/// The library this process uses. It's never unloaded: ONNX Runtime has thread pools and
/// static destructors that aren't safe to unload.
struct Loaded {
    canonical: PathBuf,
    path: PathBuf,
    version: String,
    api: Api,
    current: Weak<Inner>,
}

static LOADED: Mutex<Option<Loaded>> = Mutex::new(None);

/// Every change under the lock is a single assignment, so the value is sound even if a
/// thread panicked while holding it.
fn lock_loaded() -> MutexGuard<'static, Option<Loaded>> {
    LOADED.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Runtime {
    /// Loads the ONNX Runtime library at `path`, which must be absolute. Needs version
    /// 1.32.0 or newer.
    ///
    /// Loading a library runs its code, so only pass a path you trust.
    ///
    /// # Telemetry
    ///
    /// Microsoft's official builds have telemetry on by default. tenuis turns it off:
    ///
    /// - It calls ONNX Runtime's `DisableTelemetryEvents` on every platform.
    /// - On Linux and macOS it also sets the environment variable `ORT_DISABLE_TELEMETRY`
    ///   to `1` before the first load, unless the variable already exists. An existing value
    ///   is kept, and one that ONNX Runtime doesn't read as true (such as `0`) leaves the
    ///   upload running for events that `DisableTelemetryEvents` doesn't cover. Changing the
    ///   environment isn't safe while another thread reads it through C code. To avoid
    ///   that, set the variable yourself at the start of `main`.
    pub fn load(path: impl AsRef<Path>) -> Result<Runtime, Error> {
        let requested = path.as_ref();
        if !requested.is_absolute() {
            return Err(Error::RuntimePathNotAbsolute {
                path: requested.to_path_buf(),
            });
        }
        let load_error = |reason: String| Error::RuntimeLoad {
            path: requested.to_path_buf(),
            reason,
        };
        let canonical = requested
            .canonicalize()
            .map_err(|e| load_error(e.to_string()))?;
        if !canonical.is_file() {
            return Err(load_error("not a file".into()));
        }

        let mut loaded = lock_loaded();
        if loaded.is_none() {
            // Normalizes the separators. The canonical path isn't used for loading,
            // because on Windows it has a `\\?\` prefix.
            let path = std::path::absolute(requested).map_err(|e| load_error(e.to_string()))?;
            let (api, version) = load_library(&path)?;
            *loaded = Some(Loaded {
                canonical: canonical.clone(),
                path,
                version,
                api,
                current: Weak::new(),
            });
        }
        let library = loaded.as_mut().expect("set above");
        if library.canonical != canonical {
            return Err(Error::RuntimeAlreadyLoaded {
                loaded: library.path.clone(),
                requested: requested.to_path_buf(),
            });
        }
        if let Some(inner) = library.current.upgrade() {
            return Ok(Runtime(inner));
        }
        let inner = Arc::new(Inner {
            api: library.api,
            env: create_env(&library.api)?,
            version: library.version.clone(),
            path: library.path.clone(),
        });
        library.current = Arc::downgrade(&inner);
        Ok(Runtime(inner))
    }

    /// The version the library reports, such as `1.32.0`.
    pub fn version(&self) -> &str {
        &self.0.version
    }

    /// The path the library was first loaded from.
    pub fn path(&self) -> &Path {
        &self.0.path
    }

    pub(crate) fn api(&self) -> &Api {
        &self.0.api
    }

    pub(crate) fn env(&self) -> *mut sys::OrtEnv {
        self.0.env
    }
}

impl fmt::Debug for Runtime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Runtime")
            .field("version", &self.0.version)
            .field("path", &self.0.path)
            .finish()
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        // Held so that a concurrent `load` can't create an environment during the release.
        let _loaded = lock_loaded();
        // SAFETY: `env` came from CreateEnv and is released only here. Sessions hold a
        // `Runtime`, so none is left.
        unsafe { ort!(self.api, ReleaseEnv(self.env)) };
    }
}

/// Loads and checks the library. On success it's never unloaded.
fn load_library(path: &Path) -> Result<(Api, String), Error> {
    let load_error = |reason: String| Error::RuntimeLoad {
        path: path.to_path_buf(),
        reason,
    };
    let too_old = |found: String| Error::RuntimeTooOld {
        path: path.to_path_buf(),
        found,
        minimum: MIN_VERSION,
    };

    disable_telemetry_in_environment();
    let library = open(path).map_err(|e| load_error(e.to_string()))?;

    // SAFETY: this is the symbol's signature in the C header.
    let get_api_base = unsafe {
        library.get::<unsafe extern "C" fn() -> *const sys::OrtApiBase>(b"OrtGetApiBase\0")
    }
    .map_err(|e| load_error(e.to_string()))?;
    // SAFETY: the function takes no arguments.
    let base = unsafe { get_api_base() };
    if base.is_null() {
        return Err(load_error("OrtGetApiBase returned null".into()));
    }
    // SAFETY: OrtApiBase is the part of the C API that is the same in every version.
    let base = unsafe { &*base };
    let (Some(get_version), Some(get_api)) = (base.GetVersionString, base.GetApi) else {
        return Err(load_error("OrtApiBase is incomplete".into()));
    };
    // SAFETY: returns a static null-terminated string.
    let version = unsafe { get_version() };
    if version.is_null() {
        return Err(load_error("the library reports no version".into()));
    }
    // SAFETY: as above, and it isn't null.
    let version = unsafe { CStr::from_ptr(version) }
        .to_string_lossy()
        .into_owned();

    // Checked before GetApi, because ONNX Runtime prints to the console when it refuses.
    if major_minor(&version).is_some_and(|found| found < MIN_MAJOR_MINOR) {
        return Err(too_old(version));
    }
    // SAFETY: any version number is allowed; unsupported ones give null.
    let table = unsafe { get_api(MIN_API_VERSION) };
    if table.is_null() {
        return Err(too_old(version));
    }
    // SAFETY: the table is for MIN_API_VERSION, and the library is kept loaded below.
    let api = unsafe { Api::new(table) }
        .map_err(|name| load_error(format!("the library doesn't provide {name}")))?;
    std::mem::forget(library);
    Ok((api, version))
}

/// `(1, 32)` for `1.32.0`, or `None` if the string has another form.
fn major_minor(version: &str) -> Option<(u32, u32)> {
    let mut parts = version.split('.');
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

#[cfg(windows)]
fn open(path: &Path) -> Result<libloading::Library, libloading::Error> {
    use libloading::os::windows::{
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, Library,
    };
    // The runtime's own dependencies come from its folder or System32, never from the
    // working directory or PATH.
    let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;
    // Windows adds `.dll` to a name without a dot, and so could load another file than the
    // one that was checked. A trailing dot prevents that.
    let mut path = path.as_os_str().to_owned();
    let has_dot = Path::new(&path)
        .file_name()
        .is_some_and(|name| name.as_encoded_bytes().contains(&b'.'));
    if !has_dot {
        path.push(".");
    }
    // SAFETY: loading runs the library's code; `Runtime::load` documents that the caller
    // must trust the path.
    unsafe { Library::load_with_flags(path, flags) }.map(Into::into)
}

#[cfg(unix)]
fn open(path: &Path) -> Result<libloading::Library, libloading::Error> {
    use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};
    // SAFETY: loading runs the library's code; `Runtime::load` documents that the caller
    // must trust the path.
    unsafe { Library::open(Some(path), RTLD_NOW | RTLD_LOCAL) }.map(Into::into)
}

/// Official Linux and macOS builds upload telemetry, and only this variable stops them
/// before their first event. The Windows build doesn't read it.
fn disable_telemetry_in_environment() {
    #[cfg(unix)]
    {
        const VARIABLE: &str = "ORT_DISABLE_TELEMETRY";
        if std::env::var_os(VARIABLE).is_none() {
            // SAFETY: not guaranteed here. Another thread may be reading the environment
            // through C code; `Runtime::load` documents how the application avoids that.
            unsafe { std::env::set_var(VARIABLE, "1") };
        }
    }
}

/// Creates the environment with telemetry events turned off.
fn create_env(api: &Api) -> Result<*mut sys::OrtEnv, Error> {
    let mut env = ptr::null_mut();
    // SAFETY: the name is null-terminated and copied, and `env` is valid for writing.
    // On success `env` is ours to use and release.
    unsafe {
        api.check(ort!(
            api,
            CreateEnv(
                sys::OrtLoggingLevel_ORT_LOGGING_LEVEL_WARNING,
                c"tenuis".as_ptr(),
                &mut env,
            )
        ))?;
        if let Err(e) = api.check(ort!(api, DisableTelemetryEvents(env))) {
            ort!(api, ReleaseEnv(env));
            return Err(e);
        }
    }
    Ok(env)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_major_and_minor_version() {
        assert_eq!(major_minor("1.32.0"), Some((1, 32)));
        assert_eq!(major_minor("1.33.0-dev"), Some((1, 33)));
        assert_eq!(major_minor("2.0"), Some((2, 0)));
        assert_eq!(major_minor("nightly"), None);
        assert!(major_minor("1.9.1") < Some(MIN_MAJOR_MINOR));
    }
}
