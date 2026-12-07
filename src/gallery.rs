//! Thumbnail sidebar for a collection of pictures and videos from any folders (opened with
//! `HERDR_FILE_VIEWER_GALLERY`), like the sidebar of macOS Preview: the tree column becomes a
//! vertical strip of thumbnails, and the picked one shows large in the content pane.
//!
//! Works like [`crate::image_preview`]: `ffmpeg` makes small PNG thumbnails on a background
//! thread (cached on disk, keyed by path, modification time and size), and the event loop writes
//! them straight to the terminal over the tree column with the kitty graphics protocol, one image
//! id per visible slot. Names go on the row under each thumbnail (the picked one in reverse video),
//! written directly like the video seek bar, so they are blanked before every ratatui repaint and
//! written again afterwards.
//!
//! Drawing a picture blocks the loop while the terminal takes its data, so only a few small
//! thumbnails are drawn per tick, and none while input is waiting.

use crate::image_preview::{FFMPEG_PATHS, Fit, fit, place_sequence, png_size};
use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Rect;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::SystemTime;

/// Names a file listing the pictures and videos of a collection, one absolute path per line.
pub const GALLERY_ENV: &str = "HERDR_FILE_VIEWER_GALLERY";

/// Videos get a "▶ " in front of their name; their thumbnail is the first frame.
const VIDEO_EXTENSIONS: &[&str] = &["mp4", "mov", "m4v", "webm", "mkv"];
/// Kitty image ids of the strip slots: `ID_BASE + slot`. Apart from the preview's 4242..4244.
const ID_BASE: u32 = 5000;
/// At least this many thumbnails fit the strip's height (when it is tall enough).
const MIN_VISIBLE: u16 = 4;
const MIN_PICTURE_ROWS: u16 = 3;
/// The longest thumbnail edge in pixels, whatever the slot size.
const MAX_THUMB_PX: u32 = 480;
/// Pictures drawn per tick; the rest follow on the next ticks.
const DRAWS_PER_SYNC: usize = 3;

fn is_video(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| VIDEO_EXTENSIONS.iter().any(|x| e.eq_ignore_ascii_case(x)))
}

/// Read a collection list: one path per line, blank lines and files the preview can't show
/// skipped, order kept. Pictures and videos both stay, like in the content pane.
pub fn read_collection(list: &Path) -> Vec<PathBuf> {
    std::fs::read_to_string(list)
        .unwrap_or_default()
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(PathBuf::from)
        .filter(|p| crate::image_preview::is_previewable(p))
        .collect()
}

/// One visible slot: which file, where its thumbnail box is and the label row under it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slot {
    pub index: usize,
    pub picture: Rect,
    pub label: Rect,
}

/// Stack `count` thumbnails down `area` starting at item `scroll` (clamped to the last page).
/// A slot is as tall as a square of the column's width, but short enough for `MIN_VISIBLE` slots.
/// Returns the clamped scroll and the visible slots.
pub fn strip_layout(
    area: Rect,
    count: usize,
    cell: (u32, u32),
    scroll: usize,
) -> (usize, Vec<Slot>) {
    let pic_cols = area.width.max(1);
    let square = (u32::from(pic_cols) * cell.0).div_ceil(cell.1.max(1)) as u16;
    let fit_rows = (area.height / MIN_VISIBLE).saturating_sub(1);
    let pic_rows = square
        .min(fit_rows)
        .max(MIN_PICTURE_ROWS)
        .min(area.height.saturating_sub(1).max(1));
    let row_h = pic_rows + 1;
    let visible = usize::from(area.height / row_h).max(1);
    let scroll = scroll.min(count.saturating_sub(visible));
    let slots = (0..visible)
        .map(|r| (scroll + r, area.y + r as u16 * row_h))
        .take_while(|&(index, y)| index < count && y + row_h <= area.y + area.height)
        .map(|(index, y)| Slot {
            index,
            picture: Rect::new(area.x, y, pic_cols, pic_rows),
            label: Rect::new(area.x, y + pic_rows, pic_cols, 1),
        })
        .collect();
    (scroll, slots)
}

/// The scroll that keeps `picked` on screen, moving as little as possible from `scroll`.
pub fn follow(scroll: usize, picked: usize, visible: usize) -> usize {
    if picked < scroll {
        picked
    } else if picked >= scroll + visible.max(1) {
        picked + 1 - visible.max(1)
    } else {
        scroll
    }
}

/// The placement of a picture centered in `boxed`: its top-left cell and its size along one side.
pub fn centered(image: (u32, u32), boxed: Rect, cell: (u32, u32)) -> (Rect, Fit) {
    let placement = fit(image, (boxed.width, boxed.height), cell);
    let (img_w, img_h) = (u64::from(image.0), u64::from(image.1));
    let (cw, ch) = (u64::from(cell.0.max(1)), u64::from(cell.1.max(1)));
    let (cols, rows) = match placement {
        Fit::Rows(r) => (
            (u64::from(r) * ch * img_w).div_ceil(img_h * cw),
            u64::from(r),
        ),
        Fit::Cols(c) => (
            u64::from(c),
            (u64::from(c) * cw * img_h).div_ceil(img_w * ch),
        ),
    };
    let dx = u64::from(boxed.width).saturating_sub(cols) / 2;
    let dy = u64::from(boxed.height).saturating_sub(rows) / 2;
    let at = Rect::new(
        boxed.x + dx as u16,
        boxed.y + dy as u16,
        boxed.width,
        boxed.height,
    );
    (at, placement)
}

/// Fit `name` into `width` columns, centered; too long, it keeps its end (the file name) behind "…".
pub fn label_text(name: &str, width: u16) -> String {
    let width = usize::from(width);
    let chars: Vec<char> = name.chars().collect();
    let shown: String = if chars.len() <= width {
        name.to_string()
    } else {
        "\u{2026}".to_string()
            + &chars[chars.len() - width.saturating_sub(1)..]
                .iter()
                .collect::<String>()
    };
    let pad = width.saturating_sub(shown.chars().count());
    format!(
        "{}{}{}",
        " ".repeat(pad / 2),
        shown,
        " ".repeat(pad - pad / 2)
    )
}

/// The label under a thumbnail: `folder/file`, since a collection mixes folders; "▶ " marks a video.
pub fn slot_name(path: &Path) -> String {
    let mark = if is_video(path) { "\u{25b6} " } else { "" };
    let file = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    match path.parent().and_then(Path::file_name) {
        Some(folder) => format!("{mark}{}/{file}", folder.to_string_lossy()),
        None => format!("{mark}{file}"),
    }
}

/// A thumbnail: the file version and the longest edge it was made for.
type Key = (PathBuf, Option<SystemTime>, u32);

fn key_of(path: &Path, edge: u32) -> Key {
    let modified = std::fs::metadata(path).and_then(|m| m.modified()).ok();
    (path.to_path_buf(), modified, edge)
}

fn cache_file(key: &Key) -> Option<PathBuf> {
    let mut h = DefaultHasher::new();
    key.hash(&mut h);
    Some(
        crate::update::cache::cache_dir()?
            .join("thumbs")
            .join(format!("{:016x}.png", h.finish())),
    )
}

/// Make (or read back) one thumbnail. Symlinks are refused like in the preview.
fn thumbnail(key: &Key) -> Option<Vec<u8>> {
    let cached = cache_file(key);
    if let Some(bytes) = cached.as_ref().and_then(|f| std::fs::read(f).ok())
        && png_size(&bytes).is_some()
    {
        return Some(bytes);
    }
    if !std::fs::symlink_metadata(&key.0).ok()?.is_file() {
        return None;
    }
    let edge = key.2;
    let scale =
        format!("scale=w='min({edge},iw)':h='min({edge},ih)':force_original_aspect_ratio=decrease");
    let png = FFMPEG_PATHS.iter().find_map(|ffmpeg| {
        let mut cmd = Command::new(ffmpeg);
        cmd.args([
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-i",
        ])
        .arg(&key.0)
        .args(["-frames:v", "1", "-vf", &scale])
        .args(["-f", "image2pipe", "-c:v", "png", "-"])
        .stdin(Stdio::null())
        .stderr(Stdio::null());
        crate::proc::in_launch_dir(&mut cmd).output().ok()
    })?;
    let ok = png.status.success() && png_size(&png.stdout).is_some();
    if ok && let Some(file) = cached {
        let _ = file.parent().map(std::fs::create_dir_all);
        let _ = std::fs::write(file, &png.stdout);
    }
    ok.then_some(png.stdout)
}

/// The pictures on screen were drawn for these files, area, first item and cell size.
type Shown = (Vec<PathBuf>, Rect, usize, (u32, u32));

/// What a mouse event over the strip means.
#[derive(Debug, PartialEq, Eq)]
pub enum MouseOutcome {
    /// Not over the strip: the controller handles it as usual.
    Ignored,
    Consumed,
    /// Show this collection item large.
    Pick(usize),
}

/// What the strip should show: the files, the picked one, and the tree column's interior.
pub type Target = (Vec<PathBuf>, usize, Rect);

pub struct Gallery {
    jobs: Sender<Key>,
    results: Receiver<(Key, Option<Vec<u8>>)>,
    wanted: Option<Target>,
    scroll: usize,
    /// Follow the picked item only when it changed, so the wheel can scroll away from it.
    followed: Option<usize>,
    thumbs: HashMap<Key, Option<Vec<u8>>>,
    requested: HashSet<Key>,
    /// The pictures on screen were drawn for these files, area, first item and cell size.
    shown: Option<Shown>,
    /// The labels on screen were written for this layout and picked item.
    labeled: Option<(Vec<Slot>, usize)>,
    slots: Vec<Slot>,
    drawn: HashSet<usize>,
    ids_on_screen: Vec<u32>,
    labels_on_screen: Vec<Rect>,
    input_waiting: bool,
}

impl Default for Gallery {
    fn default() -> Self {
        Self::new()
    }
}

impl Gallery {
    pub fn new() -> Self {
        Self::with_worker(thumbnail)
    }

    fn with_worker(make: fn(&Key) -> Option<Vec<u8>>) -> Self {
        let (jobs, job_rx) = mpsc::channel::<Key>();
        let (result_tx, results) = mpsc::channel();
        std::thread::spawn(move || {
            while let Ok(key) = job_rx.recv() {
                let png = make(&key);
                if result_tx.send((key, png)).is_err() {
                    break;
                }
            }
        });
        Self {
            jobs,
            results,
            wanted: None,
            scroll: 0,
            followed: None,
            thumbs: HashMap::new(),
            requested: HashSet::new(),
            shown: None,
            labeled: None,
            slots: Vec::new(),
            drawn: HashSet::new(),
            ids_on_screen: Vec::new(),
            labels_on_screen: Vec::new(),
            input_waiting: false,
        }
    }

    /// What to show in the tree column, or `None` to remove the strip.
    pub fn set_target(&mut self, target: Option<Target>) {
        self.wanted = target;
    }

    pub fn set_input_waiting(&mut self, waiting: bool) {
        self.input_waiting = waiting;
    }

    /// Forget what is on screen after it was wiped, so the next sync draws everything again.
    pub fn invalidate(&mut self) {
        self.shown = None;
        self.labeled = None;
    }

    /// Whether thumbnails are still on their way or waiting to be drawn.
    pub fn busy(&self) -> bool {
        let Some((files, _, _)) = &self.wanted else {
            return false;
        };
        self.slots.iter().any(|s| {
            !self.drawn.contains(&s.index)
                && files.get(s.index).is_some_and(|f| {
                    self.thumbs.iter().any(|(k, v)| &k.0 == f && v.is_some())
                        || self.requested.iter().any(|k| &k.0 == f)
                })
        })
    }

    /// Blank the labels before ratatui repaints; [`sync`](Self::sync) writes them again.
    pub fn erase_labels(&mut self, out: &mut impl Write) -> io::Result<()> {
        self.labeled = None;
        if self.labels_on_screen.is_empty() {
            return Ok(());
        }
        for row in self.labels_on_screen.drain(..) {
            let blank = " ".repeat(usize::from(row.width));
            write!(
                out,
                "\x1b7\x1b[{};{}H\x1b[0m{blank}\x1b8",
                row.y + 1,
                row.x + 1
            )?;
        }
        out.flush()
    }

    fn clear_pictures(&mut self, out: &mut impl Write) -> io::Result<()> {
        for id in self.ids_on_screen.drain(..) {
            write!(out, "\x1b_Ga=d,d=I,i={id},q=2\x1b\\")?;
        }
        self.drawn.clear();
        Ok(())
    }

    fn thumb_edge(slot: &Slot, cell: (u32, u32)) -> u32 {
        (u32::from(slot.picture.width) * cell.0)
            .max(u32::from(slot.picture.height) * cell.1)
            .clamp(1, MAX_THUMB_PX)
    }

    /// Advance towards the wanted strip, writing to the terminal only when something changes.
    pub fn sync(&mut self, out: &mut impl Write, cell: (u32, u32)) -> io::Result<()> {
        for (key, png) in self.results.try_iter() {
            self.requested.remove(&key);
            self.thumbs.insert(key, png);
        }
        let Some((files, picked, rect)) = self.wanted.clone() else {
            if self.shown.take().is_some() || !self.ids_on_screen.is_empty() {
                self.clear_pictures(out)?;
                self.erase_labels(out)?;
                self.slots.clear();
                out.flush()?;
            }
            return Ok(());
        };
        let (_, all) = strip_layout(rect, files.len(), cell, 0);
        if self.followed != Some(picked) {
            self.followed = Some(picked);
            self.scroll = follow(self.scroll, picked, all.len());
        }
        let (scroll, slots) = strip_layout(rect, files.len(), cell, self.scroll);
        self.scroll = scroll;
        let now = (files.clone(), rect, scroll, cell);
        if self.shown.as_ref() != Some(&now) {
            self.clear_pictures(out)?;
            self.erase_labels(out)?;
            self.slots = slots;
            self.shown = Some(now);
        }
        if self.labeled.as_ref() != Some(&(self.slots.clone(), picked)) {
            self.erase_labels(out)?;
            for slot in &self.slots {
                let text = label_text(&slot_name(&files[slot.index]), slot.label.width);
                let style = if slot.index == picked { "7;1" } else { "2" };
                write!(
                    out,
                    "\x1b7\x1b[{};{}H\x1b[0;{style}m{text}\x1b[0m\x1b8",
                    slot.label.y + 1,
                    slot.label.x + 1
                )?;
                self.labels_on_screen.push(slot.label);
            }
            self.labeled = Some((self.slots.clone(), picked));
        }
        let mut draws = 0;
        for (n, slot) in self.slots.clone().iter().enumerate() {
            if self.drawn.contains(&slot.index) {
                continue;
            }
            let key = key_of(&files[slot.index], Self::thumb_edge(slot, cell));
            let Some(thumb) = self.thumbs.get(&key) else {
                if self.requested.insert(key.clone()) {
                    let _ = self.jobs.send(key);
                }
                continue;
            };
            let Some(png) = thumb.as_deref() else {
                self.drawn.insert(slot.index); // undecodable: the label stays alone
                continue;
            };
            if self.input_waiting || draws == DRAWS_PER_SYNC {
                continue;
            }
            let Some(size) = png_size(png) else { continue };
            let (at, placement) = centered(size, slot.picture, cell);
            let id = ID_BASE + n as u32;
            out.write_all(&place_sequence(png, at, placement, id, 0))?;
            self.ids_on_screen.push(id);
            self.drawn.insert(slot.index);
            draws += 1;
        }
        out.flush()
    }

    /// Wheel over the strip scrolls it; a click on a thumbnail or its name picks that item.
    pub fn handle_mouse(&mut self, ev: &MouseEvent) -> MouseOutcome {
        let Some((_, _, rect)) = &self.wanted else {
            return MouseOutcome::Ignored;
        };
        let within = |r: Rect| {
            ev.column >= r.x
                && ev.column < r.x + r.width
                && ev.row >= r.y
                && ev.row < r.y + r.height
        };
        if !within(*rect) {
            return MouseOutcome::Ignored;
        }
        match ev.kind {
            MouseEventKind::ScrollDown => {
                self.scroll += 1;
                MouseOutcome::Consumed
            }
            MouseEventKind::ScrollUp => {
                self.scroll = self.scroll.saturating_sub(1);
                MouseOutcome::Consumed
            }
            MouseEventKind::Down(MouseButton::Left) => self
                .slots
                .iter()
                .find(|s| {
                    within(Rect {
                        height: s.picture.height + 1,
                        ..s.picture
                    })
                })
                .map_or(MouseOutcome::Consumed, |s| MouseOutcome::Pick(s.index)),
            _ => MouseOutcome::Consumed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::KeyModifiers;

    const CELL: (u32, u32) = (10, 20);

    #[test]
    fn strip_stacks_slots_with_a_label_row_and_fits_at_least_four() {
        // 30 cols * 10 px = 300 px square = 15 rows, but 40 rows / 4 = 10 per slot → 9 + label
        let (scroll, slots) = strip_layout(Rect::new(1, 1, 30, 40), 10, CELL, 0);
        assert_eq!(scroll, 0);
        assert_eq!(slots.len(), 4);
        assert_eq!(slots[0].picture, Rect::new(1, 1, 30, 9));
        assert_eq!(slots[0].label, Rect::new(1, 10, 30, 1));
        assert_eq!(slots[1].picture.y, 11);
        assert!(slots.iter().all(|s| s.label.y < 41));
    }

    #[test]
    fn a_narrow_column_keeps_slots_square() {
        // 12 cols * 10 px = 120 px = 6 rows, smaller than the 4-per-height limit
        let (_, slots) = strip_layout(Rect::new(0, 0, 12, 60), 3, CELL, 0);
        assert_eq!(slots[0].picture.height, 6);
        assert_eq!(slots.len(), 3, "only as many slots as files");
    }

    #[test]
    fn scroll_is_clamped_and_follows_the_picked_item() {
        let (scroll, slots) = strip_layout(Rect::new(0, 0, 30, 40), 6, CELL, 99);
        assert_eq!(scroll, 2);
        assert_eq!(slots[0].index, 2);
        assert_eq!(follow(0, 5, 4), 2, "down past the bottom");
        assert_eq!(follow(3, 1, 4), 1, "up past the top");
        assert_eq!(follow(1, 3, 4), 1, "already visible: stay");
    }

    #[test]
    fn a_wide_picture_is_centered_vertically() {
        // 16:9 picture in a 30x9 box of 10x20 px cells: 300 px wide, 169 px high → 9 rows fit?
        let (at, placement) = centered((1600, 900), Rect::new(0, 0, 30, 15), CELL);
        assert_eq!(placement, Fit::Cols(30));
        assert_eq!(at.x, 0);
        assert_eq!(at.y, 3); // 300 px * 9/16 = 169 px = 9 rows → (15 - 9) / 2
    }

    #[test]
    fn labels_keep_the_file_name_end() {
        assert_eq!(label_text("a.png", 9), "  a.png  ");
        assert_eq!(
            label_text("lion/sheet_lion_v3.png", 10),
            "\u{2026}on_v3.png"
        );
        assert_eq!(slot_name(Path::new("/a/lion/x.png")), "lion/x.png");
        assert_eq!(slot_name(Path::new("/a/wan/S5a.MP4")), "\u{25b6} wan/S5a.MP4");
    }

    #[test]
    fn collection_list_keeps_order_pictures_and_videos() {
        let list = std::env::temp_dir().join(format!("gallery_list_{}.txt", std::process::id()));
        std::fs::write(&list, "/x/b/2.png\n\n/x/a/1.jpg\n/x/a/notes.txt\n/x/v/c.mp4\n").unwrap();
        let files = read_collection(&list);
        std::fs::remove_file(&list).unwrap();
        assert_eq!(
            files,
            [
                PathBuf::from("/x/b/2.png"),
                PathBuf::from("/x/a/1.jpg"),
                PathBuf::from("/x/v/c.mp4")
            ]
        );
    }

    fn fake_png(_: &Key) -> Option<Vec<u8>> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend_from_slice(&[0, 0, 0, 13]);
        bytes.extend_from_slice(b"IHDR");
        bytes.extend_from_slice(&100u32.to_be_bytes());
        bytes.extend_from_slice(&100u32.to_be_bytes());
        Some(bytes)
    }

    fn mouse(kind: MouseEventKind, column: u16, row: u16) -> MouseEvent {
        MouseEvent {
            kind,
            column,
            row,
            modifiers: KeyModifiers::NONE,
        }
    }

    fn sync_until_drawn(g: &mut Gallery, n: usize) -> String {
        let mut out = Vec::new();
        for _ in 0..200 {
            g.sync(&mut out, CELL).unwrap();
            if g.drawn.len() == n {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    #[test]
    fn strip_draws_thumbnails_marks_the_picked_one_and_picks_on_click() {
        let files = vec![
            PathBuf::from("/x/lion/v3.png"),
            PathBuf::from("/x/puma/v1.png"),
        ];
        let rect = Rect::new(1, 1, 30, 40);
        let mut g = Gallery::with_worker(fake_png);
        g.set_target(Some((files.clone(), 1, rect)));
        let text = sync_until_drawn(&mut g, 2);
        assert!(
            text.contains("i=5000,") && text.contains("i=5001,"),
            "both drawn"
        );
        assert!(text.contains("lion/v3.png") && text.contains("puma/v1.png"));
        assert!(
            text.contains("\x1b[0;7;1m"),
            "the picked label is highlighted"
        );
        assert!(!g.busy());

        // picking another item rewrites only the labels, not the pictures
        g.set_target(Some((files.clone(), 0, rect)));
        let mut out = Vec::new();
        g.sync(&mut out, CELL).unwrap();
        let text = String::from_utf8_lossy(&out);
        assert!(!text.contains("a=T,"), "no picture redrawn");
        assert!(text.contains("lion/v3.png"), "labels rewritten");

        let s = g.slots[1].clone();
        let click = mouse(
            MouseEventKind::Down(MouseButton::Left),
            s.label.x + 1,
            s.label.y,
        );
        assert_eq!(g.handle_mouse(&click), MouseOutcome::Pick(1));
        let wheel = |c| mouse(MouseEventKind::ScrollDown, c, 5);
        assert_eq!(g.handle_mouse(&wheel(2)), MouseOutcome::Consumed);
        assert_eq!(g.handle_mouse(&wheel(90)), MouseOutcome::Ignored);

        g.set_target(None);
        let mut out = Vec::new();
        g.sync(&mut out, CELL).unwrap();
        assert!(
            String::from_utf8_lossy(&out).contains("a=d,d=I,i=5000"),
            "pictures erased"
        );
    }
}
