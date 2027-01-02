//! PDF-to-image vision inspection.
//!
//! The renderer shells out to Poppler's `pdftoppm` and `pdfinfo` instead of
//! linking a C++ PDF library, so the Ubuntu 22.04 (glibc 2.35) AppImage stays
//! portable. A lightweight page-tree scan in Rust covers `inspect_pdf_info`
//! when `pdfinfo` is missing. Rendered pages live in an isolated temp folder
//! that is removed when the command ends, whether it succeeds or fails.

use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use base64::Engine as _;
use serde::{Serialize, Serializer};
use tokio::process::Command;

pub const DEFAULT_DPI: u32 = 150;
pub const MIN_DPI: u32 = 50;
pub const MAX_DPI: u32 = 300;
pub const DEFAULT_MAX_PAGES: usize = 10;
pub const MAX_PAGES: usize = 10;
const MAX_STAGED_BYTES: usize = 100 * 1024 * 1024;
const FALLBACK_READ_BYTES: u64 = 16 * 1024 * 1024;
const STAGING_DIR_NAME: &str = "mikrotitan-pdf-uploads";
const RENDER_DIR_PREFIX: &str = "mikrotitan-pdf-render-";

#[derive(Debug, thiserror::Error)]
pub enum PdfVisionError {
    #[error("{}", renderer_missing_message())]
    RendererMissing,
    #[error("{0}")]
    Message(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl Serialize for PdfVisionError {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

pub fn renderer_missing_message() -> String {
    "PDF-to-image vision needs poppler-utils (`pdftoppm`), which is not installed. On Ubuntu/Debian run `sudo apt install poppler-utils`, then try the PDF again or attach page images instead.".to_string()
}

/// The AppImage exports its bundled library and toolkit paths. A host Poppler
/// binary (`pdftoppm`/`pdfinfo`) that inherits them loads the AppImage's
/// glibc/cairo/glib instead of the distribution libraries it was linked
/// against and fails with a symbol lookup error before reading the PDF. Start
/// Poppler with the desktop's own environment so the host package works.
fn sanitize_poppler_env(command: &mut Command) {
    #[cfg(target_os = "linux")]
    for key in [
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "LD_AUDIT",
        "APPDIR",
        "APPIMAGE",
        "ARGV0",
        "OWD",
        "GIO_EXTRA_MODULES",
        "GDK_PIXBUF_MODULE_FILE",
        "GTK_PATH",
        "GTK_EXE_PREFIX",
        "GTK_DATA_PREFIX",
        "PYTHONHOME",
        "PYTHONPATH",
    ] {
        command.env_remove(key);
    }
}

fn poppler_command(program: &str) -> Command {
    let mut command = Command::new(program);
    sanitize_poppler_env(&mut command);
    command
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct PdfInfo {
    pub page_count: usize,
    pub title: Option<String>,
    /// True when `pdftoppm` can be started on this machine.
    pub renderer_available: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct PdfPageImage {
    pub page: usize,
    pub data_url: String,
    pub width: u32,
    pub height: u32,
    pub bytes: usize,
    pub dpi: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct StagedPdf {
    pub path: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LocalAttachment {
    pub name: String,
    pub data_url: String,
}

/// Resolve a Poppler program by proving it can start. Returns the structured
/// `RendererMissing` error when the executable is absent or not runnable.
async fn resolve_renderer(program: &str) -> Result<(), PdfVisionError> {
    match poppler_command(program)
        .arg("-v")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await
    {
        Ok(status) if status.success() => Ok(()),
        _ => Err(PdfVisionError::RendererMissing),
    }
}

/// An isolated temp directory that is always removed when it drops, including
/// on error paths and cancelled commands.
struct TempRenderDir {
    path: PathBuf,
}

impl TempRenderDir {
    fn new() -> Result<Self, PdfVisionError> {
        let path = std::env::temp_dir().join(format!(
            "{RENDER_DIR_PREFIX}{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for TempRenderDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Parse a user page selection (`"1-3, 5"`, `"all"`, or empty) into page
/// numbers. Pages are deduplicated in request order and capped to `max_pages`.
pub fn parse_page_range(
    spec: Option<&str>,
    page_count: usize,
    max_pages: usize,
) -> Result<Vec<usize>, PdfVisionError> {
    if page_count == 0 {
        return Err(PdfVisionError::Message(
            "That PDF has no pages to render.".into(),
        ));
    }
    let cap = max_pages.clamp(1, MAX_PAGES);
    let spec = spec.map(str::trim).unwrap_or("");
    if spec.is_empty() || spec.eq_ignore_ascii_case("all") {
        return Ok((1..=page_count.min(cap)).collect());
    }
    let mut pages = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for part in spec.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((start, end)) = part.split_once('-') {
            let start = parse_page_number(start, page_count)?;
            let end = parse_page_number(end, page_count)?;
            if end < start {
                return Err(PdfVisionError::Message(format!(
                    "The page range \"{part}\" ends before it starts. Use a range like 1-3, 5."
                )));
            }
            for page in start..=end {
                if seen.insert(page) {
                    if pages.len() >= cap {
                        return Ok(pages);
                    }
                    pages.push(page);
                }
            }
        } else {
            let page = parse_page_number(part, page_count)?;
            if seen.insert(page) {
                if pages.len() >= cap {
                    break;
                }
                pages.push(page);
            }
        }
    }
    if pages.is_empty() {
        return Err(PdfVisionError::Message(
            "Enter a page number or range, for example 1-3, 5.".into(),
        ));
    }
    Ok(pages)
}

fn parse_page_number(raw: &str, page_count: usize) -> Result<usize, PdfVisionError> {
    let trimmed = raw.trim();
    let page: usize = trimmed.parse().map_err(|_| {
        PdfVisionError::Message(format!(
            "\"{trimmed}\" is not a page number. Use numbers or ranges like 1-3, 5."
        ))
    })?;
    if page == 0 || page > page_count {
        return Err(PdfVisionError::Message(format!(
            "Page {page} is outside this {page_count}-page PDF."
        )));
    }
    Ok(page)
}

fn validate_pdf_header(path: &Path) -> Result<(), PdfVisionError> {
    let mut file = std::fs::File::open(path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            PdfVisionError::Message(format!("The PDF file was not found: {}", path.display()))
        } else {
            PdfVisionError::Io(err)
        }
    })?;
    let mut header = [0u8; 5];
    file.read_exact(&mut header)
        .map_err(|_| PdfVisionError::Message("That file is not a valid PDF.".into()))?;
    if &header != b"%PDF-" {
        return Err(PdfVisionError::Message(
            "That file is not a valid PDF (it has no %PDF- header).".into(),
        ));
    }
    Ok(())
}

/// Lightweight PDF header scan used when `pdfinfo` is unavailable or fails.
pub fn fallback_pdf_info(bytes: &[u8]) -> (usize, Option<String>) {
    let title = extract_pdf_title(bytes);
    let mut page_markers = 0usize;
    let mut index = 0usize;
    while index + 5 < bytes.len() {
        if &bytes[index..index + 5] == b"/Type" {
            let mut cursor = index + 5;
            if cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                    cursor += 1;
                }
                if bytes[cursor..].starts_with(b"/Page") {
                    let after = bytes.get(cursor + 5).copied().unwrap_or(b' ');
                    if !after.is_ascii_alphanumeric() {
                        page_markers += 1;
                    }
                }
            }
        }
        index += 1;
    }
    if page_markers > 0 {
        return (page_markers, title);
    }
    let mut count = 0usize;
    let mut index = 0usize;
    while index + 6 < bytes.len() {
        if &bytes[index..index + 6] == b"/Count" {
            let mut cursor = index + 6;
            while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                cursor += 1;
            }
            let start = cursor;
            while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                cursor += 1;
            }
            if cursor > start {
                if let Some(value) = std::str::from_utf8(&bytes[start..cursor])
                    .ok()
                    .and_then(|text| text.parse::<usize>().ok())
                {
                    count = count.max(value);
                }
            }
        }
        index += 1;
    }
    (count, title)
}

fn extract_pdf_title(bytes: &[u8]) -> Option<String> {
    let marker = b"/Title";
    let position = bytes.windows(marker.len()).position(|window| window == marker)?;
    let mut cursor = position + marker.len();
    while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
        cursor += 1;
    }
    if cursor >= bytes.len() {
        return None;
    }
    let raw = if bytes[cursor] == b'(' {
        let mut out = Vec::new();
        cursor += 1;
        let mut depth = 1usize;
        while cursor < bytes.len() && depth > 0 {
            match bytes[cursor] {
                b'\\' => {
                    cursor += 1;
                    if cursor < bytes.len() {
                        let escaped = match bytes[cursor] {
                            b'n' => b'\n',
                            b'r' => b'\r',
                            b't' => b'\t',
                            other => other,
                        };
                        out.push(escaped);
                        cursor += 1;
                    }
                }
                b'(' => {
                    depth += 1;
                    out.push(b'(');
                    cursor += 1;
                }
                b')' => {
                    depth -= 1;
                    if depth > 0 {
                        out.push(b')');
                    }
                    cursor += 1;
                }
                other => {
                    out.push(other);
                    cursor += 1;
                }
            }
        }
        out
    } else if bytes[cursor] == b'<' {
        cursor += 1;
        let mut hex = Vec::new();
        while cursor < bytes.len() && bytes[cursor] != b'>' {
            if bytes[cursor].is_ascii_hexdigit() {
                hex.push(bytes[cursor]);
            }
            cursor += 1;
        }
        let mut out = Vec::new();
        for pair in hex.chunks(2) {
            let text = std::str::from_utf8(pair).ok()?;
            let value = u8::from_str_radix(text, 16).ok()?;
            out.push(value);
        }
        out
    } else {
        return None;
    };
    let decoded = String::from_utf8_lossy(&raw);
    let trimmed = decoded.trim_matches('\0').trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn parse_pdfinfo(stdout: &str) -> Option<(usize, Option<String>)> {
    let mut pages = None;
    let mut title = None;
    for line in stdout.lines() {
        let line = line.trim();
        if let Some(value) = line.strip_prefix("Pages:") {
            pages = value.trim().parse::<usize>().ok();
        } else if let Some(value) = line.strip_prefix("Title:") {
            let value = value.trim();
            if !value.is_empty() {
                title = Some(value.to_string());
            }
        }
    }
    pages.map(|pages| (pages, title))
}

fn read_header_bytes(path: &Path) -> Result<Vec<u8>, PdfVisionError> {
    let file = std::fs::File::open(path)?;
    let mut buffer = Vec::new();
    file.take(FALLBACK_READ_BYTES).read_to_end(&mut buffer)?;
    Ok(buffer)
}

async fn inspect_pdf_file(pdf_path: &str) -> Result<PdfInfo, PdfVisionError> {
    let path = Path::new(pdf_path);
    validate_pdf_header(path)?;
    let renderer_available = resolve_renderer("pdftoppm").await.is_ok();
    let fallback = read_header_bytes(path).ok();
    let fallback_info = fallback
        .as_deref()
        .map(fallback_pdf_info)
        .unwrap_or((0, None));
    let mut info = None;
    if let Ok(output) = poppler_command("pdfinfo")
        .arg(pdf_path)
        .stdin(Stdio::null())
        .output()
        .await
    {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            info = parse_pdfinfo(&stdout);
        }
    }
    let (page_count, title) = match info {
        Some((pages, title)) if pages > 0 => {
            let title = title.filter(|value| !value.eq_ignore_ascii_case("none"));
            (pages, title.or(fallback_info.1))
        }
        _ => fallback_info,
    };
    if page_count == 0 {
        return Err(PdfVisionError::Message(
            "The PDF page count could not be read. Install poppler-utils (pdfinfo) or check that the file is complete."
                .into(),
        ));
    }
    Ok(PdfInfo {
        page_count,
        title: title.filter(|value| !value.trim().is_empty()),
        renderer_available,
    })
}

fn png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 24 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let width = u32::from_be_bytes(bytes[16..20].try_into().ok()?);
    let height = u32::from_be_bytes(bytes[20..24].try_into().ok()?);
    Some((width, height))
}

fn staging_dir() -> PathBuf {
    std::env::temp_dir().join(STAGING_DIR_NAME)
}

fn is_staged_pdf(path: &Path) -> bool {
    path.parent() == Some(staging_dir().as_path())
}

struct StagedFileCleanup {
    path: Option<PathBuf>,
}

impl StagedFileCleanup {
    fn for_input(path: &Path) -> Self {
        Self {
            path: if is_staged_pdf(path) {
                Some(path.to_path_buf())
            } else {
                None
            },
        }
    }
}

impl Drop for StagedFileCleanup {
    fn drop(&mut self) {
        if let Some(path) = &self.path {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn prune_staging_dir(directory: &Path) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    let cutoff = std::time::SystemTime::now()
        .checked_sub(std::time::Duration::from_secs(24 * 60 * 60));
    for entry in entries.flatten() {
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        if !metadata.is_file() {
            continue;
        }
        let stale = match (metadata.modified().ok(), cutoff) {
            (Some(modified), Some(cutoff)) => modified < cutoff,
            _ => false,
        };
        if stale {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn sanitize_upload_name(file_name: &str) -> String {
    let base = Path::new(file_name)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("document.pdf");
    let cleaned: String = base
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '_') {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let cleaned = cleaned.trim_matches('.');
    if cleaned.is_empty() {
        "document.pdf".into()
    } else if cleaned.to_ascii_lowercase().ends_with(".pdf") {
        cleaned.to_string()
    } else {
        format!("{cleaned}.pdf")
    }
}

/// Write a picked or dropped PDF's bytes to a private temp path so the path
/// based inspect/render commands can read it. Staged files are removed after a
/// render command uses them, or pruned after 24 hours.
#[tauri::command(rename_all = "snake_case")]
pub async fn stage_pdf_upload(file_name: String, data_base64: String) -> Result<StagedPdf, PdfVisionError> {
    let payload = data_base64
        .split_once(',')
        .map(|(_, rest)| rest)
        .unwrap_or(data_base64.as_str());
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|_| PdfVisionError::Message("That PDF could not be read.".into()))?;
    if bytes.len() > MAX_STAGED_BYTES {
        return Err(PdfVisionError::Message(
            "That PDF is larger than the 100 MB limit.".into(),
        ));
    }
    if !bytes.starts_with(b"%PDF-") {
        return Err(PdfVisionError::Message(
            "That file is not a valid PDF (it has no %PDF- header).".into(),
        ));
    }
    let directory = staging_dir();
    std::fs::create_dir_all(&directory)?;
    prune_staging_dir(&directory);
    let clean_name = sanitize_upload_name(&file_name);
    let path = directory.join(format!("{}-{}", uuid::Uuid::new_v4(), clean_name));
    tokio::fs::write(&path, &bytes).await?;
    Ok(StagedPdf {
        path: path.to_string_lossy().to_string(),
        name: file_name
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or("document.pdf")
            .to_string(),
    })
}

fn attachment_mime(path: &Path) -> Option<&'static str> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    match extension.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        "pdf" => Some("application/pdf"),
        _ => None,
    }
}

/// Read an image dropped on the window as a path, so the composer's Tauri
/// drag-drop handler can feed the same compression pipeline as the file picker.
#[tauri::command(rename_all = "snake_case")]
pub async fn read_attachment_file(path: String) -> Result<LocalAttachment, PdfVisionError> {
    let input = Path::new(&path);
    let mime = attachment_mime(input).ok_or_else(|| {
        PdfVisionError::Message("Drop an image (png, jpg, jpeg, webp, gif) or a PDF.".into())
    })?;
    let metadata = std::fs::metadata(input).map_err(|err| {
        PdfVisionError::Message(format!("Could not open {path}: {err}"))
    })?;
    if !metadata.is_file() {
        return Err(PdfVisionError::Message("That drop is not a file.".into()));
    }
    if metadata.len() > 64 * 1024 * 1024 {
        return Err(PdfVisionError::Message(
            "That image is larger than the 64 MB attachment limit.".into(),
        ));
    }
    let bytes = tokio::fs::read(input).await?;
    if mime == "application/pdf" && !bytes.starts_with(b"%PDF-") {
        return Err(PdfVisionError::Message(
            "That file is not a valid PDF (it has no %PDF- header).".into(),
        ));
    }
    let name = input
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("attachment")
        .to_string();
    Ok(LocalAttachment {
        name,
        data_url: format!(
            "data:{mime};base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&bytes)
        ),
    })
}

#[tauri::command(rename_all = "snake_case")]
pub async fn inspect_pdf_info(pdf_path: String) -> Result<PdfInfo, PdfVisionError> {
    inspect_pdf_file(&pdf_path).await
}

#[tauri::command(rename_all = "snake_case")]
pub async fn render_pdf_pages_to_images(
    pdf_path: String,
    page_range: Option<String>,
    dpi: Option<u32>,
    max_pages: Option<usize>,
) -> Result<Vec<PdfPageImage>, PdfVisionError> {
    let path = PathBuf::from(&pdf_path);
    let _staged_cleanup = StagedFileCleanup::for_input(&path);
    let info = inspect_pdf_file(&pdf_path).await?;
    let cap = max_pages.unwrap_or(DEFAULT_MAX_PAGES).clamp(1, MAX_PAGES);
    let pages = parse_page_range(page_range.as_deref(), info.page_count, cap)?;
    resolve_renderer("pdftoppm").await?;
    let dpi = dpi.unwrap_or(DEFAULT_DPI).clamp(MIN_DPI, MAX_DPI);
    let temp = TempRenderDir::new()?;
    let mut rendered = Vec::with_capacity(pages.len());
    for page in pages {
        let prefix = temp.path.join(format!("page-{page:03}"));
        let output = poppler_command("pdftoppm")
            .arg("-png")
            .arg("-r")
            .arg(dpi.to_string())
            .arg("-f")
            .arg(page.to_string())
            .arg("-l")
            .arg(page.to_string())
            .arg("-singlefile")
            .arg(&pdf_path)
            .arg(&prefix)
            .stdin(Stdio::null())
            .output()
            .await
            .map_err(|_| PdfVisionError::RendererMissing)?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let detail = stderr.trim();
            let message = if detail.is_empty() {
                format!("Could not render page {page} of that PDF.")
            } else {
                format!("Could not render page {page} of that PDF: {detail}")
            };
            return Err(PdfVisionError::Message(message));
        }
        let png_path = prefix.with_extension("png");
        let bytes = tokio::fs::read(&png_path).await.map_err(|err| {
            PdfVisionError::Message(format!("Could not read rendered page {page}: {err}"))
        })?;
        let (width, height) = png_dimensions(&bytes).ok_or_else(|| {
            PdfVisionError::Message(format!(
                "The renderer did not produce a valid PNG for page {page}."
            ))
        })?;
        let data_url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&bytes)
        );
        rendered.push(PdfPageImage {
            page,
            data_url,
            width,
            height,
            bytes: bytes.len(),
            dpi,
        });
    }
    // `temp` drops here and removes the rendered PNGs. Staged input cleanup
    // also runs on every return path.
    Ok(rendered)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_custom_page_ranges_in_request_order() {
        assert_eq!(
            parse_page_range(Some("1-3, 5"), 10, 10).unwrap(),
            vec![1, 2, 3, 5]
        );
        assert_eq!(
            parse_page_range(Some(" 7 , 2-3 "), 10, 10).unwrap(),
            vec![7, 2, 3]
        );
    }

    #[test]
    fn deduplicates_pages_and_caps_the_selection() {
        assert_eq!(
            parse_page_range(Some("2, 2, 1-3"), 10, 10).unwrap(),
            vec![2, 1, 3]
        );
        assert_eq!(
            parse_page_range(Some("1-8, 10"), 20, 5).unwrap(),
            vec![1, 2, 3, 4, 5]
        );
        assert_eq!(
            parse_page_range(Some("1-2, 1-3"), 10, 3).unwrap(),
            vec![1, 2, 3]
        );
        assert_eq!(parse_page_range(None, 50, 10).unwrap().len(), 10);
        assert_eq!(
            parse_page_range(Some("all"), 4, 10).unwrap(),
            vec![1, 2, 3, 4]
        );
    }

    #[test]
    fn rejects_bad_ranges_and_out_of_bounds_pages() {
        assert!(parse_page_range(Some("0"), 5, 10).is_err());
        assert!(parse_page_range(Some("9"), 5, 10).is_err());
        assert!(parse_page_range(Some("4-2"), 5, 10).is_err());
        assert!(parse_page_range(Some("x"), 5, 10).is_err());
        assert!(parse_page_range(None, 0, 10).is_err());
    }

    #[tokio::test]
    async fn missing_pdftoppm_reports_install_instructions() {
        let error = resolve_renderer("mikrotitan-missing-pdftoppm")
            .await
            .err()
            .expect("a missing renderer must fail");
        assert!(matches!(error, PdfVisionError::RendererMissing));
        let message = error.to_string();
        assert!(message.contains("poppler-utils"));
        assert!(message.contains("sudo apt install poppler-utils"));
        assert!(message.contains("pdftoppm"));
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn poppler_command_strips_appimage_library_path() {
        let mut command = Command::new("sh");
        command.env("LD_LIBRARY_PATH", "/tmp/.mount_Mikro/usr/lib");
        sanitize_poppler_env(&mut command);
        let output = command
            .arg("-c")
            .arg("printf %s \"${LD_LIBRARY_PATH:-}\"")
            .output()
            .await
            .expect("run sh");
        assert!(output.status.success());
        assert!(
            output.stdout.is_empty(),
            "host Poppler must not inherit the AppImage LD_LIBRARY_PATH"
        );
    }

    #[test]
    fn render_temp_directory_is_cleaned_up_on_drop() {
        let temp = TempRenderDir::new().expect("temp dir");
        let path = temp.path.clone();
        std::fs::write(path.join("page-001.png"), b"png").expect("write temp file");
        assert!(path.exists());
        drop(temp);
        assert!(!path.exists(), "the temp render directory must be removed");
    }

    #[test]
    fn staged_input_is_removed_by_the_cleanup_guard() {
        let directory = staging_dir();
        std::fs::create_dir_all(&directory).expect("staging dir");
        let path = directory.join(format!("{}-cleanup-test.pdf", uuid::Uuid::new_v4()));
        std::fs::write(&path, b"%PDF-1.4\n").expect("write staged file");
        assert!(is_staged_pdf(&path));
        {
            let _guard = StagedFileCleanup::for_input(&path);
            assert!(path.exists());
        }
        assert!(!path.exists(), "a staged input must be removed after render");
    }

    #[test]
    fn falls_back_to_pdf_header_scan_when_pdfinfo_is_unavailable() {
        let bytes = b"%PDF-1.4\n/Title (Quarterly Report)\n1 0 obj\n/Type /Page\nendobj\n2 0 obj\n/Type /Pages\n/Count 2\nendobj\n3 0 obj\n/Type /Page\nendobj\n";
        let (pages, title) = fallback_pdf_info(bytes);
        assert_eq!(pages, 2);
        assert_eq!(title.as_deref(), Some("Quarterly Report"));
        let (count_pages, _) = fallback_pdf_info(b"%PDF-1.4\n/Type /Pages\n/Count 7\n");
        assert_eq!(count_pages, 7);
    }

    #[test]
    fn parses_pdfinfo_output() {
        let (pages, title) =
            parse_pdfinfo("Title:          Design Doc\nPages:          12\nEncrypted:      no\n")
                .expect("parsed");
        assert_eq!(pages, 12);
        assert_eq!(title.as_deref(), Some("Design Doc"));
    }

    #[tokio::test]
    async fn inspect_rejects_non_pdf_files() {
        let path = std::env::temp_dir().join(format!(
            "mikrotitan-not-a-pdf-{}.pdf",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&path, b"hello").expect("write temp file");
        let error = inspect_pdf_file(path.to_string_lossy().as_ref())
            .await
            .err()
            .expect("non-PDF must fail");
        assert!(error.to_string().contains("not a valid PDF"));
        let _ = std::fs::remove_file(path);
    }

    fn simple_pdf(page_count: usize) -> String {
        let mut objects = Vec::new();
        let kids = (0..page_count)
            .map(|index| format!("{} 0 R", index + 3))
            .collect::<Vec<_>>()
            .join(" ");
        objects.push("<< /Type /Catalog /Pages 2 0 R >>".to_string());
        objects.push(format!(
            "<< /Type /Pages /Kids [{kids}] /Count {page_count} >>"
        ));
        for _ in 0..page_count {
            objects.push(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_string(),
            );
        }
        let mut out = String::from("%PDF-1.4\n");
        let mut offsets = Vec::new();
        for (index, body) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.push_str(&format!("{} 0 obj\n{body}\nendobj\n", index + 1));
        }
        let xref = out.len();
        out.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
        for offset in offsets {
            out.push_str(&format!("{offset:010} 00000 n \n"));
        }
        out.push_str(&format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        ));
        out
    }

    #[tokio::test]
    async fn renders_pdf_pages_with_pdftoppm_and_cleans_up() {
        if resolve_renderer("pdftoppm").await.is_err() {
            return;
        }
        let path = std::env::temp_dir().join(format!(
            "mikrotitan-render-test-{}.pdf",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&path, simple_pdf(2)).expect("write test pdf");
        let info = inspect_pdf_file(path.to_string_lossy().as_ref())
            .await
            .expect("inspect test pdf");
        assert_eq!(info.page_count, 2);
        assert!(info.renderer_available);
        let before: Vec<_> = std::fs::read_dir(std::env::temp_dir())
            .expect("temp dir")
            .flatten()
            .filter(|entry| {
                entry.file_name().to_string_lossy().starts_with(RENDER_DIR_PREFIX)
            })
            .map(|entry| entry.path())
            .collect();
        let pages = render_pdf_pages_to_images(
            path.to_string_lossy().to_string(),
            Some("2".into()),
            Some(72),
            Some(10),
        )
        .await
        .expect("render page 2");
        assert_eq!(pages.len(), 1);
        assert_eq!(pages[0].page, 2);
        assert!(pages[0].width > 0 && pages[0].height > 0);
        assert!(pages[0].data_url.starts_with("data:image/png;base64,"));
        let after: Vec<_> = std::fs::read_dir(std::env::temp_dir())
            .expect("temp dir")
            .flatten()
            .filter(|entry| {
                entry.file_name().to_string_lossy().starts_with(RENDER_DIR_PREFIX)
            })
            .map(|entry| entry.path())
            .collect();
        assert_eq!(before, after, "render temp directories must be cleaned up");
        let _ = std::fs::remove_file(path);
    }

    #[tokio::test]
    async fn stage_upload_validates_and_cleans_up() {
        let data = base64::engine::general_purpose::STANDARD.encode(b"%PDF-1.4\n/Type /Page\n");
        let staged = stage_pdf_upload("report.pdf".into(), data)
            .await
            .expect("stage pdf");
        assert!(Path::new(&staged.path).exists());
        assert_eq!(staged.name, "report.pdf");
        let _guard = StagedFileCleanup::for_input(Path::new(&staged.path));
        drop(_guard);
        assert!(!Path::new(&staged.path).exists());

        let bad = stage_pdf_upload("fake.pdf".into(), "aGVsbG8=".into()).await;
        assert!(bad.is_err());
    }
}
