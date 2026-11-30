//! Observational loaded-module discovery and bounded image parsing.
//!
//! A [`LoadedModule`] is copied metadata and does not keep an image loaded.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use bytemuck::{pod_read_unaligned, Pod, Zeroable};
use thiserror::Error;

use crate::memory::{
    Access, Address, AddressRange, DirectMemoryAccess, DirectMemoryScope, MemoryError,
};

pub use crate::memory::ModuleId;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImageFormat {
    Pe,
    MachO64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SectionKind {
    Code,
    ReadOnlyData,
    Data,
    UninitializedData,
    Other,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Section {
    pub name: String,
    pub range: AddressRange,
    pub access: Access,
    pub kind: SectionKind,
}

impl Section {
    pub const fn is_executable(&self) -> bool {
        self.access.contains(Access::EXECUTE)
    }
}

/// Copied metadata for an image observed in a point-in-time snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoadedModule {
    pub id: ModuleId,
    pub path: PathBuf,
    /// Envelope beginning at the image header and ending at its highest
    /// mapped segment. On macOS this may contain gaps between segments.
    pub image: AddressRange,
    /// Exact mapped extents attributed to this image at snapshot time.
    pub mapped_ranges: Vec<AddressRange>,
    pub format: ImageFormat,
    pub sections: Vec<Section>,
}

impl LoadedModule {
    pub const fn base(&self) -> Address {
        self.image.start()
    }

    pub fn basename(&self) -> Option<&OsStr> {
        self.path.file_name()
    }

    pub fn contains_address(&self, address: Address) -> bool {
        self.mapped_ranges
            .iter()
            .any(|range| range.contains(address))
    }

    pub fn contains_range(&self, range: AddressRange) -> bool {
        self.mapped_ranges
            .iter()
            .any(|mapped| mapped.contains_range(range))
    }

    pub fn section(&self, name: &str) -> Option<&Section> {
        self.sections.iter().find(|section| section.name == name)
    }

    pub fn scan_all_scoped<M: DirectMemoryAccess + ?Sized>(
        &self,
        scope: &DirectMemoryScope<'_, M>,
        section: &Section,
        pattern: &str,
        offset: i64,
        limits: ModuleLimits,
    ) -> Result<Vec<Address>, ModuleError> {
        self.require_section(section)?;
        scan_section(section, pattern, offset, limits, |address, bytes| {
            scope.read_bytes_into(address, bytes)
        })
    }

    fn require_section(&self, section: &Section) -> Result<(), ModuleError> {
        if self.contains_range(section.range) && self.sections.contains(section) {
            Ok(())
        } else {
            Err(ModuleError::SectionNotInModule {
                name: section.name.clone(),
                range: section.range,
            })
        }
    }
}

/// Owned input returned by an observational platform enumerator.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModuleCandidate {
    pub id: ModuleId,
    pub path: PathBuf,
    pub image: AddressRange,
    /// Runtime slide for Mach-O virtual addresses. PE candidates use zero.
    pub slide: i64,
}

/// Enumerates already-loaded images without acquiring loader references.
pub trait ModuleSnapshotSource {
    fn loaded_module_candidates(
        &self,
        max_modules: usize,
    ) -> Result<Vec<ModuleCandidate>, ModuleError>;
}

/// Observes the images currently loaded in this process.
///
/// Enumeration is observational: it does not load images, acquire loader
/// references, or keep returned images resident. Consequently, a snapshot is
/// copied metadata only and callers must revalidate memory before using it.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessModuleSource;

impl ModuleSnapshotSource for ProcessModuleSource {
    fn loaded_module_candidates(
        &self,
        max_modules: usize,
    ) -> Result<Vec<ModuleCandidate>, ModuleError> {
        platform_modules::loaded_module_candidates(max_modules)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModuleLimits {
    pub max_modules: usize,
    pub max_sections: usize,
    pub max_header_bytes: usize,
    pub max_load_command_bytes: usize,
    pub max_section_bytes: usize,
    pub max_pattern_bytes: usize,
    pub max_results: usize,
}

impl Default for ModuleLimits {
    fn default() -> Self {
        Self {
            max_modules: 1_024,
            max_sections: 4_096,
            max_header_bytes: 1 << 20,
            max_load_command_bytes: 1 << 20,
            max_section_bytes: 64 << 20,
            max_pattern_bytes: 1 << 20,
            max_results: 16_384,
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ModuleMap {
    modules: Vec<LoadedModule>,
}

impl ModuleMap {
    pub fn modules(&self) -> &[LoadedModule] {
        &self.modules
    }

    pub fn find_by_path(&self, path: &Path) -> Option<&LoadedModule> {
        self.modules
            .iter()
            .find(|module| paths_match(&module.path, path))
    }

    /// Finds a unique basename, reporting ambiguity instead of guessing.
    pub fn find_by_basename(&self, name: &OsStr) -> Result<Option<&LoadedModule>, ModuleError> {
        let mut matches = self
            .modules
            .iter()
            .filter(|module| names_match(module.basename(), name));
        let first = matches.next();
        if first.is_some() && matches.next().is_some() {
            return Err(ModuleError::AmbiguousName {
                name: name.to_string_lossy().into_owned(),
            });
        }
        Ok(first)
    }

    pub fn snapshot_scoped<M, S>(
        scope: &DirectMemoryScope<'_, M>,
        source: &S,
        limits: ModuleLimits,
    ) -> Result<Self, ModuleError>
    where
        M: DirectMemoryAccess + ?Sized,
        S: ModuleSnapshotSource + ?Sized,
    {
        snapshot(source, limits, |address, bytes| {
            scope.read_bytes_into(address, bytes)
        })
    }
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ModuleError {
    #[error("memory access failed")]
    Memory(#[from] MemoryError),
    #[error("unsupported or invalid image magic {magic:#x}")]
    InvalidMagic { magic: u32 },
    #[error("image architecture {actual:#x} does not match this target")]
    ArchitectureMismatch { actual: u32 },
    #[error("malformed {context}")]
    Malformed { context: &'static str },
    #[error("{kind} count {actual} exceeds limit {limit}")]
    CountLimit {
        kind: &'static str,
        actual: usize,
        limit: usize,
    },
    #[error("{kind} byte count {actual} exceeds limit {limit}")]
    ByteLimit {
        kind: &'static str,
        actual: usize,
        limit: usize,
    },
    /// A header, section, or segment extends past the image extent holding it.
    #[error("range {range:?} is outside image extent {image:?}")]
    RangeOutsideImage {
        range: AddressRange,
        image: AddressRange,
    },
    #[error("section {name} at {range:?} does not belong to this module")]
    SectionNotInModule { name: String, range: AddressRange },
    #[error("module name {name} is ambiguous")]
    AmbiguousName { name: String },
    #[cfg(target_os = "windows")]
    #[error("module observation operation {operation} failed")]
    Windows {
        operation: &'static str,
        #[source]
        source: windows::core::Error,
    },
    #[cfg(target_os = "macos")]
    #[error("module observation operation {operation} failed with kern_return_t {code}")]
    Mach { operation: &'static str, code: i32 },
    #[error("loaded module observation is unsupported on this platform")]
    UnsupportedPlatform,
    #[error("loaded module list kept changing during enumeration")]
    ModuleListChanged,
    #[error("loaded image {index} changed while it was being observed")]
    ImageChanged { index: usize },
    #[error("loaded image {index} has no {field}")]
    MissingImageField { index: usize, field: &'static str },
    #[error("loaded image {index} reports a null base or zero size")]
    EmptyImage { index: usize },
    #[error("loaded image {index} path exceeds {limit} units")]
    PathLimit { index: usize, limit: usize },
    #[error("invalid pattern: {message}")]
    Pattern { message: String },
    #[error("match count exceeds limit {limit}")]
    ResultLimit { limit: usize },
    #[error("address arithmetic overflow")]
    AddressOverflow,
}

#[cfg(target_os = "windows")]
mod platform_modules {
    use std::ffi::{OsStr, OsString};
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::path::PathBuf;
    use std::ptr;

    use windows::Win32::Foundation::{HANDLE, HMODULE, MAX_PATH};
    use windows::Win32::Globalization::{CompareStringOrdinal, CSTR_EQUAL};
    use windows::Win32::System::ProcessStatus::{
        K32EnumProcessModules, K32GetModuleFileNameExW, K32GetModuleInformation, MODULEINFO,
    };
    use windows::Win32::System::Threading::GetCurrentProcess;

    use super::{Address, ModuleCandidate, ModuleError, ModuleId};

    const MAX_PATH_UNITS: usize = 32_768;
    const MAX_ENUMERATION_ATTEMPTS: usize = 3;

    pub(super) fn loaded_module_candidates(
        max_modules: usize,
    ) -> Result<Vec<ModuleCandidate>, ModuleError> {
        // SAFETY: GetCurrentProcess returns a non-owning pseudo-handle which
        // must not be closed.
        let process = unsafe { GetCurrentProcess() };
        enumerate_modules(process, max_modules)?
            .into_iter()
            .enumerate()
            .map(|(index, module)| candidate(process, module, index))
            .collect()
    }

    fn enumerate_modules(process: HANDLE, max_modules: usize) -> Result<Vec<HMODULE>, ModuleError> {
        let mut needed = 0;
        // SAFETY: a null buffer and zero size request only the required byte
        // count; `needed` is a valid output pointer.
        unsafe { K32EnumProcessModules(process, ptr::null_mut(), 0, &mut needed) }
            .ok()
            .map_err(windows_error("K32EnumProcessModules"))?;

        for _ in 0..MAX_ENUMERATION_ATTEMPTS {
            let count = module_count(needed);
            if count > max_modules {
                return Err(ModuleError::CountLimit {
                    kind: "module",
                    actual: count,
                    limit: max_modules,
                });
            }

            let mut modules = vec![HMODULE::default(); count];
            let supplied = u32::try_from(size_of_val(modules.as_slice()))
                .map_err(|_| ModuleError::AddressOverflow)?;
            let mut returned = 0;
            // SAFETY: `modules` has `supplied` writable bytes and `returned`
            // is a valid output pointer. The pseudo-handle remains valid.
            unsafe {
                K32EnumProcessModules(process, modules.as_mut_ptr(), supplied, &mut returned)
            }
            .ok()
            .map_err(windows_error("K32EnumProcessModules"))?;
            if returned <= supplied {
                modules.truncate(module_count(returned));
                return Ok(modules);
            }
            needed = returned;
        }
        Err(ModuleError::ModuleListChanged)
    }

    fn module_count(bytes: u32) -> usize {
        (bytes as usize).div_ceil(size_of::<HMODULE>())
    }

    fn candidate(
        process: HANDLE,
        module: HMODULE,
        index: usize,
    ) -> Result<ModuleCandidate, ModuleError> {
        let information = module_information(process, module)?;
        let base = Address::new(information.lpBaseOfDll as usize);
        if base.is_null() || information.SizeOfImage == 0 {
            return Err(ModuleError::EmptyImage { index });
        }
        let image = base.checked_range(information.SizeOfImage as usize)?;
        let path = module_path(process, module, index)?;

        // Detect unload/reload or handle reuse while the path was copied.
        if module_information(process, module)? != information {
            return Err(ModuleError::ImageChanged { index });
        }
        Ok(ModuleCandidate {
            id: ModuleId(base.get() as u64),
            path,
            image,
            slide: 0,
        })
    }

    fn module_information(process: HANDLE, module: HMODULE) -> Result<MODULEINFO, ModuleError> {
        let mut information = MODULEINFO::default();
        // SAFETY: `information` is a writable MODULEINFO of the size passed,
        // and `module` came from enumeration of `process`.
        unsafe {
            K32GetModuleInformation(
                process,
                module,
                &mut information,
                size_of::<MODULEINFO>() as u32,
            )
        }
        .ok()
        .map_err(windows_error("K32GetModuleInformation"))?;
        Ok(information)
    }

    fn module_path(process: HANDLE, module: HMODULE, index: usize) -> Result<PathBuf, ModuleError> {
        let mut capacity = MAX_PATH as usize;
        loop {
            let mut buffer = vec![0u16; capacity];
            // SAFETY: `module` came from enumeration of `process`, and the
            // wrapper passes `buffer`'s length as its capacity.
            let written = unsafe { K32GetModuleFileNameExW(process, module, &mut buffer) } as usize;
            if written == 0 {
                return Err(ModuleError::Windows {
                    operation: "K32GetModuleFileNameExW",
                    source: windows::core::Error::from_win32(),
                });
            }
            if written < capacity {
                buffer.truncate(written);
                return Ok(PathBuf::from(OsString::from_wide(&buffer)));
            }
            if capacity == MAX_PATH_UNITS {
                return Err(ModuleError::PathLimit {
                    index,
                    limit: MAX_PATH_UNITS,
                });
            }
            capacity = capacity.saturating_mul(2).min(MAX_PATH_UNITS);
        }
    }

    fn windows_error(operation: &'static str) -> impl FnOnce(windows::core::Error) -> ModuleError {
        move |source| ModuleError::Windows { operation, source }
    }

    pub(super) fn os_strings_match(first: &OsStr, second: &OsStr) -> bool {
        let first: Vec<u16> = first.encode_wide().collect();
        let second: Vec<u16> = second.encode_wide().collect();
        // SAFETY: both slices stay alive for the call, and the wrapper passes
        // their lengths.
        unsafe { CompareStringOrdinal(&first, &second, true) == CSTR_EQUAL }
    }
}

#[cfg(target_os = "macos")]
mod platform_modules {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    use std::path::PathBuf;

    use mach2::dyld::{
        _dyld_get_image_header, _dyld_get_image_name, _dyld_get_image_vmaddr_slide,
        _dyld_image_count,
    };
    use mach2::kern_return::KERN_SUCCESS;
    use mach2::traps::mach_task_self;
    use mach2::vm::mach_vm_read_overwrite;
    use mach2::vm_types::{mach_vm_address_t, mach_vm_size_t};

    use super::{
        macho_segments, read_macho_commands, Address, AddressRange, MemoryError, ModuleCandidate,
        ModuleError, ModuleId, ModuleLimits,
    };

    const MAX_PATH_BYTES: usize = 32_768;
    /// Path reads stop at multiples of this so no single read spans two pages
    /// (Apple pages are 4 KiB or 16 KiB).
    const PATH_CHUNK_BYTES: usize = 4_096;

    pub(super) fn loaded_module_candidates(
        max_modules: usize,
    ) -> Result<Vec<ModuleCandidate>, ModuleError> {
        // SAFETY: dyld exposes a process-global observational image table.
        let count = unsafe { _dyld_image_count() };
        if count as usize > max_modules {
            return Err(ModuleError::CountLimit {
                kind: "module",
                actual: count as usize,
                limit: max_modules,
            });
        }
        let candidates = (0..count).map(candidate).collect::<Result<Vec<_>, _>>()?;

        // Detect index-table growth/shrinkage during collection. Per-image
        // identity is checked separately in `candidate`.
        // SAFETY: as above; the result is only compared with `count`.
        if unsafe { _dyld_image_count() } != count {
            return Err(ModuleError::ModuleListChanged);
        }
        Ok(candidates)
    }

    fn candidate(dyld_index: u32) -> Result<ModuleCandidate, ModuleError> {
        let index = dyld_index as usize;
        let (base, name, slide) = observe(dyld_index);
        if base.is_null() {
            return Err(ModuleError::MissingImageField {
                index,
                field: "Mach-O header",
            });
        }
        if name.is_null() {
            return Err(ModuleError::MissingImageField {
                index,
                field: "path",
            });
        }
        let path = bounded_path(name, index)?;
        let image = image_range(base, slide)?;

        // A concurrent unload can shift dyld indices. Refuse to combine fields
        // from different images into one candidate.
        if observe(dyld_index) != (base, name, slide) {
            return Err(ModuleError::ImageChanged { index });
        }
        Ok(ModuleCandidate {
            id: ModuleId(base.get() as u64),
            path,
            image,
            slide,
        })
    }

    /// Returns dyld's header address, name address, and slide for an image.
    fn observe(dyld_index: u32) -> (Address, Address, i64) {
        // SAFETY: dyld bounds-checks the index, returning null or zero for an
        // image that is no longer present. The results are copied as plain
        // values and nothing is dereferenced here.
        unsafe {
            (
                Address::new(_dyld_get_image_header(dyld_index) as usize),
                Address::new(_dyld_get_image_name(dyld_index) as usize),
                _dyld_get_image_vmaddr_slide(dyld_index) as i64,
            )
        }
    }

    fn bounded_path(name: Address, index: usize) -> Result<PathBuf, ModuleError> {
        let mut bytes = Vec::new();
        while bytes.len() < MAX_PATH_BYTES {
            let address = name.checked_add(bytes.len())?;
            let page_remaining = PATH_CHUNK_BYTES - address.get() % PATH_CHUNK_BYTES;
            let mut chunk = vec![0u8; page_remaining.min(MAX_PATH_BYTES - bytes.len())];
            read_self(address, &mut chunk)?;
            if let Some(nul) = chunk.iter().position(|byte| *byte == 0) {
                bytes.extend_from_slice(&chunk[..nul]);
                return Ok(PathBuf::from(OsString::from_vec(bytes)));
            }
            bytes.extend_from_slice(&chunk);
        }
        Err(ModuleError::PathLimit {
            index,
            limit: MAX_PATH_BYTES,
        })
    }

    /// Spans the header through the end of the highest mapped segment.
    fn image_range(header: Address, slide: i64) -> Result<AddressRange, ModuleError> {
        let max_command_bytes = ModuleLimits::default().max_load_command_bytes;
        let (macho, commands) = read_macho_commands(&mut read_self, header, max_command_bytes)?;

        let mut image_end = header;
        let mut found_header_segment = false;
        for segment in macho_segments(&macho, &commands) {
            let Some(range) = segment?.mapped_range(slide)? else {
                continue;
            };
            if range.start() < header {
                return Err(ModuleError::Malformed {
                    context: "mapped Mach-O segment before header",
                });
            }
            found_header_segment |= range.start() == header;
            image_end = image_end.max(range.end());
        }
        if !found_header_segment {
            return Err(ModuleError::Malformed {
                context: "Mach-O image without a header segment",
            });
        }
        Ok(AddressRange::from_bounds(header, image_end)?)
    }

    fn read_self(address: Address, output: &mut [u8]) -> Result<(), ModuleError> {
        let source =
            mach_vm_address_t::try_from(address.get()).map_err(|_| ModuleError::AddressOverflow)?;
        let destination = mach_vm_address_t::try_from(output.as_mut_ptr() as usize)
            .map_err(|_| ModuleError::AddressOverflow)?;
        let size =
            mach_vm_size_t::try_from(output.len()).map_err(|_| ModuleError::AddressOverflow)?;
        let mut transferred = 0;
        // SAFETY: Mach contains invalid-source faults and writes at most
        // `size` bytes to the live caller-owned output buffer.
        let result = unsafe {
            mach_vm_read_overwrite(
                mach_task_self(),
                source,
                size,
                destination,
                &mut transferred,
            )
        };
        if result != KERN_SUCCESS {
            return Err(ModuleError::Mach {
                operation: "mach_vm_read_overwrite",
                code: result,
            });
        }
        if transferred != size {
            return Err(MemoryError::PartialRead {
                expected: output.len(),
                actual: transferred as usize,
            }
            .into());
        }
        Ok(())
    }

    pub(super) fn os_strings_match(first: &std::ffi::OsStr, second: &std::ffi::OsStr) -> bool {
        first == second
    }
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
mod platform_modules {
    use super::{ModuleCandidate, ModuleError};

    pub(super) fn loaded_module_candidates(
        _max_modules: usize,
    ) -> Result<Vec<ModuleCandidate>, ModuleError> {
        Err(ModuleError::UnsupportedPlatform)
    }

    pub(super) fn os_strings_match(first: &std::ffi::OsStr, second: &std::ffi::OsStr) -> bool {
        first == second
    }
}

fn snapshot<S, R>(source: &S, limits: ModuleLimits, mut read: R) -> Result<ModuleMap, ModuleError>
where
    S: ModuleSnapshotSource + ?Sized,
    R: FnMut(Address, &mut [u8]) -> Result<(), MemoryError>,
{
    let candidates = source.loaded_module_candidates(limits.max_modules)?;
    if candidates.len() > limits.max_modules {
        return Err(ModuleError::CountLimit {
            kind: "module",
            actual: candidates.len(),
            limit: limits.max_modules,
        });
    }
    let mut modules = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        modules.push(parse_candidate(&candidate, limits, &mut read)?);
    }
    Ok(ModuleMap { modules })
}

/// Parses a candidate's headers, refusing any read outside its image range.
fn parse_candidate<R>(
    candidate: &ModuleCandidate,
    limits: ModuleLimits,
    read: &mut R,
) -> Result<LoadedModule, ModuleError>
where
    R: FnMut(Address, &mut [u8]) -> Result<(), MemoryError>,
{
    let image = candidate.image;
    let mut read_image = |address: Address, output: &mut [u8]| -> Result<(), ModuleError> {
        require_within(address.checked_range(output.len())?, image)?;
        Ok(read(address, output)?)
    };

    let magic = u32::from_le_bytes(read_record(&mut read_image, image.start())?);
    match magic {
        MH_MAGIC_64 => parse_macho64(candidate, limits, &mut read_image),
        _ if magic as u16 == IMAGE_DOS_SIGNATURE => parse_pe(candidate, limits, &mut read_image),
        _ => Err(ModuleError::InvalidMagic { magic }),
    }
}

fn parse_pe<R>(
    candidate: &ModuleCandidate,
    limits: ModuleLimits,
    read: &mut R,
) -> Result<LoadedModule, ModuleError>
where
    R: FnMut(Address, &mut [u8]) -> Result<(), ModuleError>,
{
    let start = candidate.image.start();
    let dos: ImageDosHeader = read_record(read, start)?;
    let nt_offset = dos.e_lfanew as usize;
    if nt_offset > limits.max_header_bytes {
        return Err(ModuleError::ByteLimit {
            kind: "PE header offset",
            actual: nt_offset,
            limit: limits.max_header_bytes,
        });
    }

    let nt_address = start.checked_add(nt_offset)?;
    let nt: ImageNtHeadersPrefix = read_record(read, nt_address)?;
    if nt.signature != IMAGE_NT_SIGNATURE {
        return Err(ModuleError::Malformed {
            context: "PE signature",
        });
    }
    let file = nt.file_header;
    if Some(file.machine) != NATIVE_PE_MACHINE {
        return Err(ModuleError::ArchitectureMismatch {
            actual: file.machine.into(),
        });
    }
    let section_count = usize::from(file.number_of_sections);
    require_count("PE section", section_count, limits.max_sections)?;

    let optional_address = nt_address.checked_add(size_of::<ImageNtHeadersPrefix>())?;
    let optional_size = usize::from(file.size_of_optional_header);
    if optional_size < size_of::<ImageOptionalHeaderPrefix>() {
        return Err(ModuleError::Malformed {
            context: "PE optional-header size",
        });
    }
    let optional: ImageOptionalHeaderPrefix = read_record(read, optional_address)?;
    if optional.magic != NATIVE_PE_OPTIONAL_MAGIC {
        return Err(ModuleError::Malformed {
            context: "PE optional-header magic",
        });
    }
    let image = start.checked_range(optional.size_of_image as usize)?;
    if !candidate.image.contains_range(image) {
        return Err(ModuleError::Malformed {
            context: "PE image size",
        });
    }

    let table_size = section_count * size_of::<ImageSectionHeader>();
    if table_size > limits.max_header_bytes {
        return Err(ModuleError::ByteLimit {
            kind: "PE section table",
            actual: table_size,
            limit: limits.max_header_bytes,
        });
    }
    let table = read_bytes(
        read,
        optional_address.checked_add(optional_size)?,
        table_size,
    )?;
    let mut sections = Vec::with_capacity(section_count);
    for header in table
        .chunks_exact(size_of::<ImageSectionHeader>())
        .map(pod_read_unaligned::<ImageSectionHeader>)
    {
        let len = header.virtual_size.max(header.size_of_raw_data) as usize;
        if len == 0 {
            continue;
        }
        let range = start
            .checked_add(header.virtual_address as usize)?
            .checked_range(len)?;
        require_within(range, image)?;

        let access = access_from(header.characteristics, PE_SECTION_ACCESS);
        let kind = if header.characteristics & IMAGE_SCN_CNT_CODE != 0 {
            SectionKind::Code
        } else if header.characteristics & IMAGE_SCN_CNT_UNINITIALIZED_DATA != 0 {
            SectionKind::UninitializedData
        } else {
            data_kind(access)
        };
        sections.push(Section {
            name: fixed_name(&header.name),
            range,
            access,
            kind,
        });
    }

    Ok(LoadedModule {
        id: candidate.id,
        path: candidate.path.clone(),
        image,
        mapped_ranges: vec![image],
        format: ImageFormat::Pe,
        sections,
    })
}

fn parse_macho64<R>(
    candidate: &ModuleCandidate,
    limits: ModuleLimits,
    read: &mut R,
) -> Result<LoadedModule, ModuleError>
where
    R: FnMut(Address, &mut [u8]) -> Result<(), ModuleError>,
{
    let (header, commands) =
        read_macho_commands(read, candidate.image.start(), limits.max_load_command_bytes)?;
    if Some(header.cputype) != NATIVE_MACHO_CPU_TYPE {
        return Err(ModuleError::ArchitectureMismatch {
            actual: header.cputype,
        });
    }

    let mut sections = Vec::new();
    let mut mapped_ranges = Vec::new();
    let mut total_sections = 0usize;
    for segment in macho_segments(&header, &commands) {
        let segment = segment?;
        total_sections += segment.command.nsects as usize;
        require_count("Mach-O section", total_sections, limits.max_sections)?;

        let mapped = segment.mapped_range(candidate.slide)?;
        if let Some(range) = mapped {
            require_within(range, candidate.image)?;
            mapped_ranges.push(range);
        }

        let access = segment.access();
        for section in segment.sections() {
            let len = usize::try_from(section.size).map_err(|_| ModuleError::AddressOverflow)?;
            if len == 0 {
                continue;
            }
            let range = slid_address(section.addr, candidate.slide)?.checked_range(len)?;
            let segment_range = mapped.ok_or(ModuleError::Malformed {
                context: "Mach-O section in unmapped segment",
            })?;
            require_within(range, segment_range)?;

            let instructions = S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS;
            let kind = if section.flags & instructions != 0 || access.contains(Access::EXECUTE) {
                SectionKind::Code
            } else {
                data_kind(access)
            };
            sections.push(Section {
                name: fixed_name(&section.sectname),
                range,
                access,
                kind,
            });
        }
    }

    Ok(LoadedModule {
        id: candidate.id,
        path: candidate.path.clone(),
        image: candidate.image,
        mapped_ranges,
        format: ImageFormat::MachO64,
        sections,
    })
}

/// Reads a 64-bit Mach-O header and copies the load commands that follow it.
fn read_macho_commands<R>(
    read: &mut R,
    header_address: Address,
    max_command_bytes: usize,
) -> Result<(MachHeader64, Vec<u8>), ModuleError>
where
    R: FnMut(Address, &mut [u8]) -> Result<(), ModuleError>,
{
    let header: MachHeader64 = read_record(read, header_address)?;
    if header.magic != MH_MAGIC_64 {
        return Err(ModuleError::InvalidMagic {
            magic: header.magic,
        });
    }
    let command_bytes = header.sizeofcmds as usize;
    if command_bytes > max_command_bytes {
        return Err(ModuleError::ByteLimit {
            kind: "Mach-O load commands",
            actual: command_bytes,
            limit: max_command_bytes,
        });
    }
    let commands_address = header_address.checked_add(size_of::<MachHeader64>())?;
    let commands = read_bytes(read, commands_address, command_bytes)?;
    Ok((header, commands))
}

/// Decodes the `LC_SEGMENT_64` commands among a header's load commands.
fn macho_segments<'a>(
    header: &MachHeader64,
    commands: &'a [u8],
) -> impl Iterator<Item = Result<MachOSegment<'a>, ModuleError>> {
    let commands = LoadCommands {
        bytes: commands,
        remaining: header.ncmds,
    };
    commands.filter_map(|command| match command {
        Ok((command, record)) => {
            (command.cmd == LC_SEGMENT_64).then(|| MachOSegment::decode(record))
        }
        Err(error) => Some(Err(error)),
    })
}

/// Splits `remaining` load commands off `bytes`, which they must fill
/// exactly. Iteration stops after the first error.
struct LoadCommands<'a> {
    bytes: &'a [u8],
    remaining: u32,
}

impl<'a> Iterator for LoadCommands<'a> {
    type Item = Result<(LoadCommand, &'a [u8]), ModuleError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return (!self.bytes.is_empty()).then(|| {
                self.bytes = &[];
                Err(ModuleError::Malformed {
                    context: "Mach-O load-command byte count",
                })
            });
        }

        self.remaining -= 1;
        let command = self.split_command();
        if command.is_err() {
            self.remaining = 0;
            self.bytes = &[];
        }
        Some(command)
    }
}

impl<'a> LoadCommands<'a> {
    fn split_command(&mut self) -> Result<(LoadCommand, &'a [u8]), ModuleError> {
        let command: LoadCommand = record_at(self.bytes, "Mach-O load-command prefix")?;
        let size = command.cmdsize as usize;
        if size < size_of::<LoadCommand>() {
            return Err(ModuleError::Malformed {
                context: "Mach-O cmdsize",
            });
        }
        let Some((record, rest)) = self.bytes.split_at_checked(size) else {
            return Err(ModuleError::Malformed {
                context: "Mach-O command extent",
            });
        };
        self.bytes = rest;
        Ok((command, record))
    }
}

/// An `LC_SEGMENT_64` command and the section records that follow it.
struct MachOSegment<'a> {
    command: SegmentCommand64,
    section_records: &'a [u8],
}

impl<'a> MachOSegment<'a> {
    fn decode(record: &'a [u8]) -> Result<Self, ModuleError> {
        let command: SegmentCommand64 = record_at(record, "Mach-O segment_64")?;
        let section_bytes = (command.nsects as usize)
            .checked_mul(size_of::<Section64>())
            .ok_or(ModuleError::AddressOverflow)?;
        let section_records = record[size_of::<SegmentCommand64>()..]
            .get(..section_bytes)
            .ok_or(ModuleError::Malformed {
                context: "Mach-O section records",
            })?;
        Ok(Self {
            command,
            section_records,
        })
    }

    fn access(&self) -> Access {
        access_from(self.command.initprot, VM_PROT_ACCESS)
    }

    /// The slid extent this segment maps, or `None` for `__PAGEZERO` and other
    /// declarations without size or access that the image doesn't own.
    fn mapped_range(&self, slide: i64) -> Result<Option<AddressRange>, ModuleError> {
        if self.command.vmsize == 0 || self.access().is_empty() {
            return Ok(None);
        }
        let len = usize::try_from(self.command.vmsize).map_err(|_| ModuleError::AddressOverflow)?;
        let start = slid_address(self.command.vmaddr, slide)?;
        Ok(Some(start.checked_range(len)?))
    }

    fn sections(&self) -> impl Iterator<Item = Section64> + 'a {
        self.section_records
            .chunks_exact(size_of::<Section64>())
            .map(pod_read_unaligned)
    }
}

fn slid_address(address: u64, slide: i64) -> Result<Address, ModuleError> {
    let address = usize::try_from(address).map_err(|_| ModuleError::AddressOverflow)?;
    Ok(Address::new(address).checked_add_signed(slide)?)
}

/// Collects the [`Access`] bits whose format-specific flag is set.
fn access_from(flags: u32, mapping: [(u32, Access); 3]) -> Access {
    mapping
        .into_iter()
        .filter(|(flag, _)| flags & flag != 0)
        .map(|(_, access)| access)
        .collect()
}

/// Classifies a section the format doesn't mark as code by its access.
fn data_kind(access: Access) -> SectionKind {
    if access.contains(Access::WRITE) {
        SectionKind::Data
    } else if access.contains(Access::READ) {
        SectionKind::ReadOnlyData
    } else {
        SectionKind::Other
    }
}

fn scan_section<R>(
    section: &Section,
    pattern: &str,
    offset: i64,
    limits: ModuleLimits,
    mut read: R,
) -> Result<Vec<Address>, ModuleError>
where
    R: FnMut(Address, &mut [u8]) -> Result<(), MemoryError>,
{
    if pattern.split_ascii_whitespace().next().is_none() {
        return Err(ModuleError::Pattern {
            message: "pattern is empty".into(),
        });
    }
    let pattern = parse_pattern(pattern, limits.max_pattern_bytes)?;
    let bytes = copy_section(section, limits, &mut read)?;
    let mut results = Vec::new();
    for position in matching_positions(&bytes, &pattern) {
        if results.len() == limits.max_results {
            return Err(ModuleError::ResultLimit {
                limit: limits.max_results,
            });
        }
        results.push(match_address(section, position, offset)?);
    }
    Ok(results)
}

fn parse_pattern(pattern: &str, max_pattern_bytes: usize) -> Result<Vec<Option<u8>>, ModuleError> {
    if pattern.len() > max_pattern_bytes {
        return Err(ModuleError::ByteLimit {
            kind: "pattern",
            actual: pattern.len(),
            limit: max_pattern_bytes,
        });
    }
    let mut parsed = Vec::new();
    for token in pattern.split_ascii_whitespace() {
        if token == "?" {
            parsed.push(None);
        } else {
            let byte = u8::from_str_radix(token, 16).map_err(|_| ModuleError::Pattern {
                message: format!("{token:?} is not an 8-bit hexadecimal byte or ?"),
            })?;
            parsed.push(Some(byte));
        }
    }
    if parsed.is_empty() {
        Err(ModuleError::Pattern {
            message: "pattern is empty".into(),
        })
    } else {
        Ok(parsed)
    }
}

fn matching_positions<'a>(
    bytes: &'a [u8],
    pattern: &'a [Option<u8>],
) -> impl Iterator<Item = usize> + 'a {
    bytes
        .windows(pattern.len())
        .enumerate()
        .filter_map(|(position, window)| {
            pattern
                .iter()
                .zip(window)
                .all(|(expected, actual)| expected.is_none_or(|expected| expected == *actual))
                .then_some(position)
        })
}

fn copy_section<R>(
    section: &Section,
    limits: ModuleLimits,
    read: &mut R,
) -> Result<Vec<u8>, ModuleError>
where
    R: FnMut(Address, &mut [u8]) -> Result<(), MemoryError>,
{
    let len = section.range.len();
    if len > limits.max_section_bytes {
        return Err(ModuleError::ByteLimit {
            kind: "section",
            actual: len,
            limit: limits.max_section_bytes,
        });
    }
    let mut bytes = vec![0; len];
    read(section.range.start(), &mut bytes)?;
    Ok(bytes)
}

fn match_address(section: &Section, position: usize, offset: i64) -> Result<Address, ModuleError> {
    let raw_match = section.range.start().checked_add(position)?;
    let raw_match = u64::try_from(raw_match.get()).map_err(|_| ModuleError::AddressOverflow)?;
    let plan_start = scan_plan::apply_match_offset(raw_match, offset)
        .map_err(|_| ModuleError::AddressOverflow)?;
    usize::try_from(plan_start)
        .map(Address::new)
        .map_err(|_| ModuleError::AddressOverflow)
}

/// Reads one image record at `address`.
fn read_record<T: Pod, R>(read: &mut R, address: Address) -> Result<T, ModuleError>
where
    R: FnMut(Address, &mut [u8]) -> Result<(), ModuleError>,
{
    let mut record = T::zeroed();
    read(address, bytemuck::bytes_of_mut(&mut record))?;
    Ok(record)
}

/// Copies `len` bytes at `address`; an empty copy reads nothing.
fn read_bytes<R>(read: &mut R, address: Address, len: usize) -> Result<Vec<u8>, ModuleError>
where
    R: FnMut(Address, &mut [u8]) -> Result<(), ModuleError>,
{
    let mut bytes = vec![0; len];
    if len != 0 {
        read(address, &mut bytes)?;
    }
    Ok(bytes)
}

/// Decodes the record at the start of `bytes`, which must hold all of it.
fn record_at<T: Pod>(bytes: &[u8], context: &'static str) -> Result<T, ModuleError> {
    bytes
        .get(..size_of::<T>())
        .map(pod_read_unaligned)
        .ok_or(ModuleError::Malformed { context })
}

fn fixed_name(bytes: &[u8]) -> String {
    let end = bytes
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn names_match(candidate: Option<&OsStr>, requested: &OsStr) -> bool {
    let Some(candidate) = candidate else {
        return false;
    };
    platform_modules::os_strings_match(candidate, requested)
}

fn paths_match(candidate: &Path, requested: &Path) -> bool {
    platform_modules::os_strings_match(candidate.as_os_str(), requested.as_os_str())
}

fn require_count(kind: &'static str, actual: usize, limit: usize) -> Result<(), ModuleError> {
    if actual > limit {
        Err(ModuleError::CountLimit {
            kind,
            actual,
            limit,
        })
    } else {
        Ok(())
    }
}

fn require_within(range: AddressRange, image: AddressRange) -> Result<(), ModuleError> {
    if image.contains_range(range) {
        Ok(())
    } else {
        Err(ModuleError::RangeOutsideImage { range, image })
    }
}

// PE constants from `winnt.h`.

const IMAGE_DOS_SIGNATURE: u16 = 0x5a4d; // "MZ"
const IMAGE_NT_SIGNATURE: [u8; 4] = *b"PE\0\0";
const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
const IMAGE_SCN_CNT_UNINITIALIZED_DATA: u32 = 0x0000_0080;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

const PE_SECTION_ACCESS: [(u32, Access); 3] = [
    (IMAGE_SCN_MEM_READ, Access::READ),
    (IMAGE_SCN_MEM_WRITE, Access::WRITE),
    (IMAGE_SCN_MEM_EXECUTE, Access::EXECUTE),
];

/// `IMAGE_FILE_MACHINE_*` of PE images native to this target.
#[cfg(target_arch = "x86_64")]
const NATIVE_PE_MACHINE: Option<u16> = Some(0x8664); // AMD64
#[cfg(target_arch = "aarch64")]
const NATIVE_PE_MACHINE: Option<u16> = Some(0xaa64); // ARM64
#[cfg(target_arch = "x86")]
const NATIVE_PE_MACHINE: Option<u16> = Some(0x014c); // I386
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "x86")))]
const NATIVE_PE_MACHINE: Option<u16> = None;

/// `IMAGE_NT_OPTIONAL_HDR{64,32}_MAGIC` for this target's pointer width.
#[cfg(target_pointer_width = "64")]
const NATIVE_PE_OPTIONAL_MAGIC: u16 = 0x20b;
#[cfg(not(target_pointer_width = "64"))]
const NATIVE_PE_OPTIONAL_MAGIC: u16 = 0x10b;

// Mach-O constants from `<mach-o/loader.h>` and `<mach/vm_prot.h>`.

const MH_MAGIC_64: u32 = 0xfeed_facf;
const LC_SEGMENT_64: u32 = 0x19;
const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;
const VM_PROT_READ: u32 = 0x1;
const VM_PROT_WRITE: u32 = 0x2;
const VM_PROT_EXECUTE: u32 = 0x4;

const VM_PROT_ACCESS: [(u32, Access); 3] = [
    (VM_PROT_READ, Access::READ),
    (VM_PROT_WRITE, Access::WRITE),
    (VM_PROT_EXECUTE, Access::EXECUTE),
];

/// `CPU_TYPE_*` of Mach-O images native to this target.
#[cfg(target_arch = "x86_64")]
const NATIVE_MACHO_CPU_TYPE: Option<u32> = Some(0x0100_0007); // X86_64
#[cfg(target_arch = "aarch64")]
const NATIVE_MACHO_CPU_TYPE: Option<u32> = Some(0x0100_000c); // ARM64
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const NATIVE_MACHO_CPU_TYPE: Option<u32> = None;

// On-disk records, read with `bytemuck`. Fields with a leading underscore are
// layout only.

/// `IMAGE_DOS_HEADER`, of which only `e_lfanew` matters here.
#[repr(C)]
#[derive(Clone, Copy)]
struct ImageDosHeader {
    _dos_stub_header: [u8; 0x3c],
    e_lfanew: u32,
}

/// The signature and `IMAGE_FILE_HEADER` that start `IMAGE_NT_HEADERS`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ImageNtHeadersPrefix {
    signature: [u8; 4],
    file_header: ImageFileHeader,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ImageFileHeader {
    machine: u16,
    number_of_sections: u16,
    _time_date_stamp: u32,
    _pointer_to_symbol_table: u32,
    _number_of_symbols: u32,
    size_of_optional_header: u16,
    _characteristics: u16,
}

/// The start of `IMAGE_OPTIONAL_HEADER{32,64}`, which share this layout up to
/// and including `SizeOfImage`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ImageOptionalHeaderPrefix {
    magic: u16,
    _linker_and_layout: [u8; 54],
    size_of_image: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ImageSectionHeader {
    name: [u8; 8],
    virtual_size: u32,
    virtual_address: u32,
    size_of_raw_data: u32,
    _pointer_to_raw_data: u32,
    _pointer_to_relocations: u32,
    _pointer_to_linenumbers: u32,
    _number_of_relocations: u16,
    _number_of_linenumbers: u16,
    characteristics: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MachHeader64 {
    magic: u32,
    cputype: u32,
    _cpusubtype: u32,
    _filetype: u32,
    ncmds: u32,
    sizeofcmds: u32,
    _flags: u32,
    _reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LoadCommand {
    cmd: u32,
    cmdsize: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SegmentCommand64 {
    _cmd: u32,
    _cmdsize: u32,
    _segname: [u8; 16],
    vmaddr: u64,
    vmsize: u64,
    _fileoff: u64,
    _filesize: u64,
    _maxprot: u32,
    initprot: u32,
    nsects: u32,
    _flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Section64 {
    sectname: [u8; 16],
    _segname: [u8; 16],
    addr: u64,
    size: u64,
    _offset: u32,
    _align: u32,
    _reloff: u32,
    _nreloc: u32,
    flags: u32,
    _reserved: [u32; 3],
}

/// Marks image records as plain old data, asserting each has its format's
/// size (and so no padding).
macro_rules! pod_records {
    ($($record:ty = $size:literal),+ $(,)?) => {$(
        const _: () = assert!(size_of::<$record>() == $size);
        // SAFETY: the record is `#[repr(C)]`, built only from integers and
        // byte arrays (for which every bit pattern, zero included, is valid),
        // and the assertion above rules out padding.
        unsafe impl Zeroable for $record {}
        // SAFETY: as above.
        unsafe impl Pod for $record {}
    )+};
}

pod_records! {
    ImageDosHeader = 64,
    ImageNtHeadersPrefix = 24,
    ImageFileHeader = 20,
    ImageOptionalHeaderPrefix = 60,
    ImageSectionHeader = 40,
    MachHeader64 = 32,
    LoadCommand = 8,
    SegmentCommand64 = 72,
    Section64 = 80,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_u16(bytes: &mut [u8], offset: usize, value: u16) {
        bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    fn write_u32(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn write_u64(bytes: &mut [u8], offset: usize, value: u64) {
        bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    /// Reads from `bytes` as though it were mapped at its own address.
    fn reader(bytes: &[u8]) -> impl FnMut(Address, &mut [u8]) -> Result<(), MemoryError> + '_ {
        move |address, output| {
            let offset = address.get() - bytes.as_ptr() as usize;
            output.copy_from_slice(&bytes[offset..offset + output.len()]);
            Ok(())
        }
    }

    fn candidate_over(bytes: &[u8], id: u64, path: &str) -> ModuleCandidate {
        let base = Address::new(bytes.as_ptr() as usize);
        ModuleCandidate {
            id: ModuleId(id),
            path: PathBuf::from(path),
            image: base.checked_range(bytes.len()).unwrap(),
            slide: 0,
        }
    }

    /// Writes a native `mach_header_64` declaring `ncmds` load commands that
    /// fill `sizeofcmds` bytes.
    fn write_macho_header(bytes: &mut [u8], ncmds: u32, sizeofcmds: u32) {
        write_u32(bytes, 0, MH_MAGIC_64);
        write_u32(bytes, 4, NATIVE_MACHO_CPU_TYPE.unwrap());
        write_u32(bytes, 16, ncmds);
        write_u32(bytes, 20, sizeofcmds);
    }

    fn pe_fixture() -> (Vec<u8>, ModuleCandidate) {
        let mut bytes = vec![0u8; 0x1000];
        bytes[..2].copy_from_slice(b"MZ");
        write_u32(&mut bytes, 0x3c, 0x80);
        bytes[0x80..0x84].copy_from_slice(b"PE\0\0");
        write_u16(&mut bytes, 0x84, NATIVE_PE_MACHINE.unwrap());
        write_u16(&mut bytes, 0x86, 1);
        write_u16(&mut bytes, 0x94, 0x70);
        write_u16(&mut bytes, 0x98, NATIVE_PE_OPTIONAL_MAGIC);
        write_u32(&mut bytes, 0x98 + 56, 0x1000);
        let section = 0x98 + 0x70;
        bytes[section..section + 5].copy_from_slice(b".text");
        write_u32(&mut bytes, section + 8, 4);
        write_u32(&mut bytes, section + 12, 0x200);
        write_u32(&mut bytes, section + 16, 4);
        write_u32(
            &mut bytes,
            section + 36,
            IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_CNT_CODE,
        );
        bytes[0x200..0x204].copy_from_slice(&[0xaa, 0xbb, 0xaa, 0xbb]);
        let candidate = candidate_over(&bytes, 1, "fixture.dll");
        (bytes, candidate)
    }

    #[test]
    fn parses_bounded_pe_and_scans_all_matches() {
        let (bytes, candidate) = pe_fixture();
        let mut read = reader(&bytes);
        let module = parse_candidate(&candidate, ModuleLimits::default(), &mut read).unwrap();
        assert_eq!(module.sections[0].name, ".text");
        assert_eq!(module.sections[0].kind, SectionKind::Code);
        assert_eq!(module.sections[0].access, Access::READ | Access::EXECUTE);

        let found = scan_section(
            &module.sections[0],
            "aa bb",
            0,
            ModuleLimits::default(),
            &mut read,
        )
        .unwrap();
        assert_eq!(
            found,
            vec![
                candidate.image.start().checked_add(0x200).unwrap(),
                candidate.image.start().checked_add(0x202).unwrap()
            ]
        );
    }

    #[test]
    fn rejects_section_outside_pe_image() {
        let (mut bytes, candidate) = pe_fixture();
        write_u32(&mut bytes, 0x98 + 0x70 + 12, 0xfff);
        assert!(matches!(
            parse_candidate(&candidate, ModuleLimits::default(), &mut reader(&bytes)),
            Err(ModuleError::RangeOutsideImage { .. })
        ));
    }

    #[test]
    fn rejects_pe_header_read_outside_candidate() {
        let (bytes, mut candidate) = pe_fixture();
        candidate.image = candidate.image.start().checked_range(0x98).unwrap();
        assert!(matches!(
            parse_candidate(&candidate, ModuleLimits::default(), &mut reader(&bytes)),
            Err(ModuleError::RangeOutsideImage { .. })
        ));
    }

    #[test]
    fn parses_bounded_macho_section() {
        let mut bytes = vec![0u8; 0x1000];
        let base = bytes.as_ptr() as usize;
        write_macho_header(&mut bytes, 1, 152);
        write_u32(&mut bytes, 32, LC_SEGMENT_64);
        write_u32(&mut bytes, 36, 152);
        bytes[40..46].copy_from_slice(b"__TEXT");
        write_u64(&mut bytes, 56, base as u64);
        write_u64(&mut bytes, 64, 0x1000);
        write_u32(&mut bytes, 92, VM_PROT_READ | VM_PROT_EXECUTE);
        write_u32(&mut bytes, 96, 1);
        bytes[104..110].copy_from_slice(b"__text");
        write_u64(&mut bytes, 136, (base + 0x200) as u64);
        write_u64(&mut bytes, 144, 4);
        write_u32(
            &mut bytes,
            168,
            S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
        );
        let candidate = candidate_over(&bytes, 9, "fixture.dylib");

        let module =
            parse_candidate(&candidate, ModuleLimits::default(), &mut reader(&bytes)).unwrap();
        assert_eq!(module.format, ImageFormat::MachO64);
        assert_eq!(module.mapped_ranges, vec![candidate.image]);
        assert_eq!(module.sections[0].name, "__text");
        assert_eq!(
            module.sections[0].range,
            Address::new(base + 0x200).checked_range(4).unwrap()
        );
        assert!(module.sections[0].is_executable());
    }

    #[test]
    fn rejects_macho_command_extent() {
        let mut bytes = vec![0u8; 0x100];
        write_macho_header(&mut bytes, 1, 8);
        write_u32(&mut bytes, 32, LC_SEGMENT_64);
        write_u32(&mut bytes, 36, 72);
        let candidate = candidate_over(&bytes, 10, "broken.dylib");
        assert!(matches!(
            parse_candidate(&candidate, ModuleLimits::default(), &mut reader(&bytes)),
            Err(ModuleError::Malformed {
                context: "Mach-O command extent"
            })
        ));
    }

    #[test]
    fn macho_command_count_is_bounded_by_command_bytes() {
        let mut bytes = vec![0u8; 0x100];
        write_macho_header(&mut bytes, u32::MAX, 8);
        write_u32(&mut bytes, 32, 0x2);
        write_u32(&mut bytes, 36, 8);
        let candidate = candidate_over(&bytes, 12, "count.dylib");
        assert!(matches!(
            parse_candidate(&candidate, ModuleLimits::default(), &mut reader(&bytes)),
            Err(ModuleError::Malformed {
                context: "Mach-O load-command prefix"
            })
        ));
    }

    #[test]
    fn rejects_macho_bytes_after_last_command() {
        let mut bytes = vec![0u8; 0x100];
        write_macho_header(&mut bytes, 0, 8);
        let candidate = candidate_over(&bytes, 13, "trailing.dylib");
        assert!(matches!(
            parse_candidate(&candidate, ModuleLimits::default(), &mut reader(&bytes)),
            Err(ModuleError::Malformed {
                context: "Mach-O load-command byte count"
            })
        ));
    }

    #[test]
    fn enforces_cumulative_macho_section_limit() {
        let mut bytes = vec![0u8; 0x1000];
        let base = bytes.as_ptr() as usize;
        write_macho_header(&mut bytes, 2, 464);
        for (command, segment_start, section_start) in [
            (32usize, base, base + 0x200),
            (264, base + 0x800, base + 0xa00),
        ] {
            write_u32(&mut bytes, command, LC_SEGMENT_64);
            write_u32(&mut bytes, command + 4, 232);
            write_u64(&mut bytes, command + 24, segment_start as u64);
            write_u64(&mut bytes, command + 32, 0x800);
            write_u32(&mut bytes, command + 60, VM_PROT_READ | VM_PROT_EXECUTE);
            write_u32(&mut bytes, command + 64, 2);
            for (section, address) in [section_start, section_start + 0x100]
                .into_iter()
                .enumerate()
            {
                let record = command + 72 + section * 80;
                write_u64(&mut bytes, record + 32, address as u64);
                write_u64(&mut bytes, record + 40, 4);
            }
        }
        let candidate = candidate_over(&bytes, 11, "sections.dylib");
        let limits = ModuleLimits {
            max_sections: 2,
            ..ModuleLimits::default()
        };
        assert!(matches!(
            parse_candidate(&candidate, limits, &mut reader(&bytes)),
            Err(ModuleError::CountLimit {
                kind: "Mach-O section",
                actual: 4,
                limit: 2,
            })
        ));
    }

    #[test]
    fn enforces_result_limit_and_checked_offset() {
        let (bytes, candidate) = pe_fixture();
        let section = Section {
            name: ".text".into(),
            range: candidate
                .image
                .start()
                .checked_add(0x200)
                .unwrap()
                .checked_range(4)
                .unwrap(),
            access: Access::READ | Access::EXECUTE,
            kind: SectionKind::Code,
        };
        let limits = ModuleLimits {
            max_results: 1,
            ..ModuleLimits::default()
        };
        assert!(matches!(
            scan_section(&section, "aa bb", 0, limits, reader(&bytes)),
            Err(ModuleError::ResultLimit { limit: 1 })
        ));

        assert_eq!(
            match_address(&section, 2, -1).unwrap(),
            section.range.start().checked_add(1).unwrap()
        );
        assert!(matches!(
            match_address(&section, 0, i64::MIN),
            Err(ModuleError::AddressOverflow)
        ));
    }

    #[test]
    fn enforces_pattern_byte_limit_before_parsing() {
        let limits = ModuleLimits {
            max_pattern_bytes: 2,
            ..ModuleLimits::default()
        };
        let section = Section {
            name: ".text".into(),
            range: Address::new(0x1000).checked_range(4).unwrap(),
            access: Access::READ | Access::EXECUTE,
            kind: SectionKind::Code,
        };
        let mut read = |_address: Address, _output: &mut [u8]| Ok(());
        assert!(matches!(
            scan_section(&section, "aa bb", 0, limits, &mut read),
            Err(ModuleError::ByteLimit {
                kind: "pattern",
                actual: 5,
                limit: 2,
            })
        ));
    }

    struct Candidates(Vec<ModuleCandidate>);
    impl ModuleSnapshotSource for Candidates {
        fn loaded_module_candidates(&self, _: usize) -> Result<Vec<ModuleCandidate>, ModuleError> {
            Ok(self.0.clone())
        }
    }

    #[test]
    fn basename_lookup_reports_ambiguity() {
        let (bytes, first) = pe_fixture();
        let mut second = first.clone();
        second.id = ModuleId(2);
        second.path = PathBuf::from("other/fixture.dll");
        let source = Candidates(vec![first, second]);
        let map = snapshot(&source, ModuleLimits::default(), reader(&bytes)).unwrap();
        assert!(matches!(
            map.find_by_basename(OsStr::new("fixture.dll")),
            Err(ModuleError::AmbiguousName { .. })
        ));
    }

    #[test]
    fn module_lookup_excludes_image_envelope_gaps() {
        let image = Address::new(0x1000).checked_range(0x2000).unwrap();
        let module = LoadedModule {
            id: ModuleId(17),
            path: PathBuf::from("discontiguous.dylib"),
            image,
            mapped_ranges: vec![
                Address::new(0x1000).checked_range(0x100).unwrap(),
                Address::new(0x2000).checked_range(0x100).unwrap(),
            ],
            format: ImageFormat::MachO64,
            sections: Vec::new(),
        };
        assert!(module.contains_address(Address::new(0x1050)));
        assert!(!module.contains_address(Address::new(0x1800)));
    }

    #[cfg(any(target_os = "windows", target_os = "macos"))]
    #[test]
    fn process_source_observes_loaded_images() {
        let source = ProcessModuleSource;
        let candidates = source.loaded_module_candidates(4_096).unwrap();
        assert!(!candidates.is_empty());
        assert!(candidates.iter().all(|candidate| {
            !candidate.path.as_os_str().is_empty()
                && candidate.image.start().get() as u64 == candidate.id.0
        }));
    }

    #[cfg(any(target_os = "windows", target_os = "macos"))]
    #[test]
    fn process_source_honors_module_limit() {
        assert!(matches!(
            ProcessModuleSource.loaded_module_candidates(0),
            Err(ModuleError::CountLimit {
                kind: "module",
                limit: 0,
                ..
            })
        ));
    }
}
