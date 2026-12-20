//! ACE Studio-style piano roll: ruler and chords on top, vocal waveform track,
//! per-note expression icon toolbar (breathiness, vibrato, energy, attenuation,
//! pitch cents, tension), and editable piano roll below.

use std::collections::HashMap;
use std::sync::Arc;

use nih_plug_egui::egui::{self, Align2, Color32, CornerRadius, FontId, Key, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use vocalsynth_shared::api::{CurvePoint, Curves, NoteExpr};
use vocalsynth_shared::midi::MidiNote;
use vocalsynth_shared::song::{note_name, phrase_ranges};

use crate::playback::Track;
use crate::theme as t;

const KEYS_W: f32 = 84.0;
const RULER_H: f32 = 26.0;
const CHORDS_H: f32 = 24.0;
const WAVE_SINGLE_H: f32 = 86.0;
const WAVE_LANE_H: f32 = 44.0;
const WAVE_MAX_H: f32 = 180.0;
const TOOLBAR_H: f32 = 34.0;
const CURVE_LANE_H: f32 = 88.0;

/// Distinct color per parallel vocal track (waveforms, ghost notes, and track list).
pub fn track_color(i: usize) -> Color32 {
    const PALETTE: [Color32; 7] = [
        t::TEAL,                              // track 1: teal
        Color32::from_rgb(0xa8, 0x90, 0xff),  // track 2: violet
        Color32::from_rgb(0xf4, 0x72, 0xb6),  // track 3: pink
        Color32::from_rgb(0xfb, 0x92, 0x3c),  // track 4: orange
        Color32::from_rgb(0x38, 0xbd, 0xf8),  // track 5: sky blue
        Color32::from_rgb(0xa3, 0xe6, 0x35),  // track 6: lime
        Color32::from_rgb(0xfb, 0x71, 0x85),  // track 7: coral
    ];
    PALETTE[i % PALETTE.len()]
}
const MIN_PITCH: f32 = 24.0;
const MAX_PITCH: f32 = 108.0;
const RESIZE_HANDLE_PX: f32 = 9.0;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ExprTool {
    Breathiness,
    Vibrato,
    Energy,
    Attenuation,
    PitchCents,
    Tension,
}

impl ExprTool {
    const ALL: [Self; 6] = [
        Self::Breathiness,
        Self::Vibrato,
        Self::Energy,
        Self::Attenuation,
        Self::PitchCents,
        Self::Tension,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Breathiness => t!("Breathiness", "Aire"),
            Self::Vibrato => "Vibrato",
            Self::Energy => t!("Energy", "Intensidad"),
            Self::Attenuation => t!("Attenuation", "Atenuación"),
            Self::PitchCents => "Pitch",
            Self::Tension => t!("Tension", "Tensión"),
        }
    }

    fn range(self) -> (f32, f32, f32) {
        match self {
            Self::Breathiness => (-24.0, 24.0, 0.0),
            Self::Vibrato => (0.0, 1.0, 0.0),
            Self::Energy => (-24.0, 24.0, 0.0),
            Self::Attenuation => (-24.0, 0.0, 0.0),
            Self::PitchCents => (-100.0, 100.0, 0.0),
            Self::Tension => (-10.0, 10.0, 0.0),
        }
    }

    fn color(self) -> Color32 {
        match self {
            Self::Breathiness => t::TEAL,
            Self::Vibrato => Color32::from_rgb(0x38, 0xbd, 0xf8),
            Self::Energy => Color32::from_rgb(0xfb, 0x92, 0x3c),
            Self::Attenuation => Color32::from_rgb(0xf4, 0x72, 0xb6),
            Self::PitchCents => t::ACCENT_HI,
            Self::Tension => Color32::from_rgb(0xfb, 0x71, 0x85),
        }
    }

    fn get(self, e: NoteExpr) -> f32 {
        match self {
            Self::Breathiness => e.breathiness,
            Self::Vibrato => e.vibrato,
            Self::Energy => e.energy,
            Self::Attenuation => e.attenuation,
            Self::PitchCents => e.pitch_cents,
            Self::Tension => e.tension,
        }
    }

    fn set(self, e: &mut NoteExpr, v: f32) {
        match self {
            Self::Breathiness => e.breathiness = v,
            Self::Vibrato => e.vibrato = v,
            Self::Energy => e.energy = v,
            Self::Attenuation => e.attenuation = v,
            Self::PitchCents => e.pitch_cents = v,
            Self::Tension => e.tension = v,
        }
    }

    fn format(self, v: f32) -> String {
        match self {
            Self::Breathiness | Self::Energy | Self::Attenuation => format!("{v:+.1} dB"),
            Self::Vibrato => format!("{:.0}%", v * 100.0),
            Self::PitchCents => format!("{v:+.0} c"),
            Self::Tension => format!("{v:+.1}"),
        }
    }
}

#[derive(Clone, Copy)]
enum HitPart {
    LeftEdge,
    Body,
    RightEdge,
}

#[derive(Clone, Copy)]
enum Drag {
    Move { idx: usize, grab_beat_offset: f32, cur_start: f64, cur_midi: u8, dur: f64 },
    ResizeLeft { idx: usize, orig_end: f64, cur_start: f64, midi: u8 },
    ResizeRight { idx: usize, start: f64, cur_dur: f64, midi: u8 },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CurveKind {
    PitchCents,
    Breathiness,
    Energy,
    Tension,
}

impl CurveKind {
    const ALL: [Self; 4] = [Self::PitchCents, Self::Breathiness, Self::Energy, Self::Tension];

    fn label(self) -> &'static str {
        match self {
            Self::PitchCents => "Pitch (c)",
            Self::Breathiness => t!("Breath (dB)", "Aire (dB)"),
            Self::Energy => t!("Energy (dB)", "Energía (dB)"),
            Self::Tension => t!("Tension", "Tensión"),
        }
    }

    fn range(self) -> (f32, f32) {
        match self {
            Self::PitchCents => (-200.0, 200.0),
            Self::Breathiness | Self::Energy => (-24.0, 24.0),
            Self::Tension => (-10.0, 10.0),
        }
    }

    fn color(self) -> Color32 {
        match self {
            Self::PitchCents => t::ACCENT_HI,
            Self::Breathiness => t::TEAL,
            Self::Energy => Color32::from_rgb(0xfb, 0x92, 0x3c),
            Self::Tension => Color32::from_rgb(0xfb, 0x71, 0x85),
        }
    }

    pub fn points(self, c: &Curves) -> &[CurvePoint] {
        match self {
            Self::PitchCents => &c.pitch_cents,
            Self::Breathiness => &c.breathiness,
            Self::Energy => &c.energy,
            Self::Tension => &c.tension,
        }
    }

    pub fn points_mut(self, c: &mut Curves) -> &mut Vec<CurvePoint> {
        match self {
            Self::PitchCents => &mut c.pitch_cents,
            Self::Breathiness => &mut c.breathiness,
            Self::Energy => &mut c.energy,
            Self::Tension => &mut c.tension,
        }
    }
}

pub struct View {
    /// Last sidebar piano key sounded (so dragging does not retrigger it).
    pub last_key: Option<u8>,
    pub px_per_beat: f32,
    /// Beat at the left edge of the grid.
    pub x0: f32,
    /// MIDI note at the top edge.
    pub top_pitch: f32,
    pub row_h: f32,
    pub selected: Option<usize>,
    /// Active per-note expression tool in the icon toolbar.
    pub expr_tool: ExprTool,
    /// Show the bottom lane of drawable continuous curves.
    pub show_curves: bool,
    /// Active parameter in the continuous curves lane.
    pub curve_kind: CurveKind,
    /// Currently drawing a curve.
    drawing_curve: bool,
    /// Note being edited and its text; `true` while focus still needs to be requested.
    pub editing: Option<(usize, String, bool)>,
    drag: Option<Drag>,
    /// Piece being dragged: (lane, piece, press beat, offset in beats).
    clip_drag: Option<(usize, usize, f32, f32)>,
    /// Right-click context menu for a piece: (lane, piece, click second).
    piece_menu: Option<(usize, usize, f64)>,
    /// Piece edge being dragged: (lane, piece, left edge?, pointer second).
    edge_drag: Option<(usize, usize, bool, f64)>,
    fitted_epoch: Option<u64>,
    waves: HashMap<usize, Vec<f32>>,
    /// Fit all notes on the next frame ("Fit all").
    pub fit_all: bool,
    /// Zoom requested from buttons/keyboard: (horizontal factor, vertical factor).
    pub zoom_req: Option<(f32, f32)>,
}

impl View {
    /// Index of the note currently being dragged or resized, if any.
    pub fn dragging(&self) -> Option<usize> {
        self.drag.map(|d| match d {
            Drag::Move { idx, .. } | Drag::ResizeLeft { idx, .. } | Drag::ResizeRight { idx, .. } => idx,
        })
    }

    pub fn is_drawing_curve(&self) -> bool {
        self.drawing_curve
    }

    /// Whether a track's waveform block is currently being dragged.
    pub fn is_moving_clip(&self) -> bool {
        self.clip_drag.is_some() || self.edge_drag.is_some()
    }
}

impl Default for View {
    fn default() -> Self {
        Self {
            last_key: None,
            px_per_beat: 68.0,
            x0: -0.25,
            top_pitch: 76.0,
            row_h: 18.0,
            selected: None,
            expr_tool: ExprTool::Vibrato,
            show_curves: false,
            curve_kind: CurveKind::PitchCents,
            drawing_curve: false,
            editing: None,
            drag: None,
            clip_drag: None,
            piece_menu: None,
            edge_drag: None,
            fitted_epoch: None,
            waves: HashMap::new(),
            fit_all: false,
            zoom_req: None,
        }
    }
}

pub enum Event {
    Seek(f64),
    /// Switch active vocal track by clicking its waveform lane.
    SelectTrack(usize),
    /// New word for note i.
    SetToken(usize, String),
    /// Create a new note (start_s, duration_s, midi).
    AddNote(f64, f64, u8),
    /// Move or resize note i (idx, start_s, duration_s, midi).
    UpdateNote(usize, f64, f64, u8),
    /// Delete note i.
    DeleteNote(usize),
    /// Audition a note on piano (click, drag, or sidebar keyboard key).
    Audition(u8),
    /// Update per-note expression (breathiness, vibrato, energy, attenuation, pitch cents, tension).
    SetNoteExpr(usize, NoteExpr),
    /// Add/update a point on a continuous curve (pencil drawing).
    DrawCurvePoint(CurveKind, CurvePoint),
    /// Clear an entire continuous curve.
    ClearCurve(CurveKind),
    /// Curve pencil released -> trigger re-render.
    CommitCurve,
    /// Shift a piece of a lane's track in time (lane, piece, seconds).
    MovePiece(usize, usize, f64),
    /// Split the lane's track at the given second.
    CutAt(usize, f64),
    /// Join piece with the next one (lane, piece).
    JoinPiece(usize, usize),
    /// Drag a piece's edge to a second: hides or shows its notes (lane, piece, left?, second).
    PieceEdge(usize, usize, bool, f64),
    /// Show a hidden note of the active track again.
    ShowNote(usize),
    /// Delete an entire piece (lane, piece).
    DeletePiece(usize, usize),
}

/// A waveform lane at the top (one parallel vocal track).
pub struct WaveLane<'a> {
    pub name: &'a str,
    pub active: bool,
    pub muted: bool,
    pub track: Option<&'a Arc<Track>>,
    /// Portrait of the track's singer (if known).
    pub portrait: Option<egui::TextureId>,
    /// Short singer name ("Chiaki").
    pub singer: &'a str,
    /// Pieces of the track (empty if it has no notes).
    pub pieces: Vec<crate::state::Piece>,
}

pub struct Input<'a> {
    pub melody: &'a [MidiNote],
    pub exprs: &'a [NoteExpr],
    pub curves: &'a Curves,
    /// Melodies of other parallel tracks: `(track_index, notes)` for ghost notes.
    pub ghosts: &'a [(usize, Vec<MidiNote>)],
    pub tokens: &'a [String],
    /// Lyrics are still the placeholder ("la"): drawn dimmed.
    pub placeholder: bool,
    pub chords: &'a [(f64, f64, String)],
    pub bpm: f64,
    pub lanes: &'a [WaveLane<'a>],
    pub position_s: f32,
    pub seek_s: f32,
    /// Changes only when loading a MIDI or switching parts (to reframe without jumping during edits).
    pub view_epoch: u64,
    /// Currently held MIDI keys (bit n = note n): highlighted on the sidebar keyboard.
    pub held_keys: u128,
    /// Notes currently being recorded (start, provisional end, note) while the key is held.
    pub recording: &'a [(f64, f64, u8)],
    /// Currently singing: notes, syllables, expression, and curves are read-only (can still
    /// select, audition, and move the playhead).
    pub locked: bool,
}

/// Waveform peaks in 5 ms blocks.
const WAVE_BLOCK_S: f64 = 0.005;

fn peaks(track: &Track) -> Vec<f32> {
    let block = ((track.sample_rate as f64 * WAVE_BLOCK_S) as usize).max(1);
    track.samples.chunks(block).map(|c| c.iter().fold(0.0_f32, |m, s| m.max(s.abs()))).collect()
}

/// Draws a crisp vector icon for each per-note expression tool.
fn draw_tool_icon(p: &egui::Painter, rect: Rect, tool: ExprTool, color: Color32) {
    let c = rect.center();
    let s = rect.width().min(rect.height()) * 0.36;
    let st = Stroke::new(1.5_f32, color);
    match tool {
        ExprTool::Breathiness => {
            // Three wavy breath lines
            for dy in [-s * 0.55, 0.0, s * 0.55] {
                let pts = [
                    Pos2::new(c.x - s, c.y + dy),
                    Pos2::new(c.x - s * 0.3, c.y + dy - s * 0.25),
                    Pos2::new(c.x + s * 0.3, c.y + dy + s * 0.25),
                    Pos2::new(c.x + s, c.y + dy),
                ];
                p.add(egui::Shape::line(pts.to_vec(), st));
            }
        }
        ExprTool::Vibrato => {
            // Sine wave
            let pts: Vec<Pos2> = (0..=12)
                .map(|k| {
                    let t = k as f32 / 12.0;
                    let x = c.x - s + t * 2.0 * s;
                    let y = c.y - (t * std::f32::consts::TAU * 1.5).sin() * s * 0.55;
                    Pos2::new(x, y)
                })
                .collect();
            p.add(egui::Shape::line(pts, st));
        }
        ExprTool::Energy => {
            // Three ascending energy bars
            for (k, h) in [0.45_f32, 0.75, 1.0].iter().enumerate() {
                let x = c.x - s * 0.65 + k as f32 * s * 0.65;
                let top = c.y + s * 0.7 - h * s * 1.4;
                p.line_segment([Pos2::new(x, c.y + s * 0.7), Pos2::new(x, top)], Stroke::new(2.2_f32, color));
            }
        }
        ExprTool::Attenuation => {
            // Descending attenuation/fade ramp
            p.add(egui::Shape::convex_polygon(
                vec![
                    Pos2::new(c.x - s, c.y + s * 0.65),
                    Pos2::new(c.x - s, c.y - s * 0.65),
                    Pos2::new(c.x + s, c.y + s * 0.65),
                ],
                color.gamma_multiply(0.35),
                st,
            ));
        }
        ExprTool::PitchCents => {
            // Up/down pitch arrows
            p.line_segment([Pos2::new(c.x, c.y - s * 0.85), Pos2::new(c.x, c.y + s * 0.85)], st);
            p.line_segment([Pos2::new(c.x - s * 0.45, c.y - s * 0.35), Pos2::new(c.x, c.y - s * 0.85)], st);
            p.line_segment([Pos2::new(c.x + s * 0.45, c.y - s * 0.35), Pos2::new(c.x, c.y - s * 0.85)], st);
            p.line_segment([Pos2::new(c.x - s * 0.45, c.y + s * 0.35), Pos2::new(c.x, c.y + s * 0.85)], st);
            p.line_segment([Pos2::new(c.x + s * 0.45, c.y + s * 0.35), Pos2::new(c.x, c.y + s * 0.85)], st);
        }
        ExprTool::Tension => {
            // Sharp tension diamond
            let pts = vec![
                Pos2::new(c.x, c.y - s * 0.9),
                Pos2::new(c.x + s * 0.75, c.y),
                Pos2::new(c.x, c.y + s * 0.9),
                Pos2::new(c.x - s * 0.75, c.y),
            ];
            p.add(egui::Shape::convex_polygon(pts, color.gamma_multiply(0.25), st));
        }
    }
}

pub fn show(ui: &mut egui::Ui, view: &mut View, inp: &Input) -> Vec<Event> {
    let mut events = Vec::new();
    let rect = ui.available_rect_before_wrap();
    ui.allocate_rect(rect, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, t::BG);

    let spb = 60.0 / inp.bpm.max(1.0);
    let beat_of = |s: f64| (s / spb) as f32;

    // ACE Studio-style layout:
    // 1) Top header: bar ruler + chord strip
    // 2) Vocal waveform above (below header)
    // 3) Per-note expression icon toolbar (breathiness, vibrato, energy, attenuation, pitch cents, tension)
    // 4) Piano roll (keyboard + editable grid) below
    let header = Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.top() + RULER_H + CHORDS_H));
    let n_lanes = inp.lanes.len().max(1);
    let desired_wave_h = if n_lanes == 1 { WAVE_SINGLE_H } else { (n_lanes as f32 * WAVE_LANE_H).min(WAVE_MAX_H) };
    let wave_r = Rect::from_min_max(
        Pos2::new(rect.left(), header.bottom()),
        Pos2::new(rect.right(), (header.bottom() + desired_wave_h).min(rect.bottom() - 120.0).max(header.bottom())),
    );
    let toolbar_r = Rect::from_min_max(
        Pos2::new(rect.left(), wave_r.bottom() + 1.0),
        Pos2::new(rect.right(), (wave_r.bottom() + 1.0 + TOOLBAR_H).min(rect.bottom() - 60.0)),
    );
    let curve_h = if view.show_curves { CURVE_LANE_H } else { 0.0 };
    let grid_bottom = (rect.bottom() - curve_h).max(toolbar_r.bottom() + 60.0);
    let grid = Rect::from_min_max(Pos2::new(rect.left() + KEYS_W, toolbar_r.bottom() + 1.0), Pos2::new(rect.right(), grid_bottom));
    let keys = Rect::from_min_max(Pos2::new(rect.left(), grid.top()), Pos2::new(grid.left(), grid.bottom()));
    let curve_r = Rect::from_min_max(Pos2::new(rect.left(), grid.bottom() + 1.0), rect.max);

    let end_beat = beat_of(inp.melody.iter().map(|n| n.end()).fold(0.0, f64::max)).max(16.0);

    // Auto-fit only when `view_epoch` changes (when loading a MIDI or switching parts).
    let new_epoch = view.fitted_epoch != Some(inp.view_epoch);
    if new_epoch || view.fit_all {
        view.fitted_epoch = Some(inp.view_epoch);
        let fit_rows = std::mem::take(&mut view.fit_all);
        if !inp.melody.is_empty() {
            let lo = inp.melody.iter().map(|n| n.midi).min().unwrap_or(60) as f32;
            let hi = inp.melody.iter().map(|n| n.midi).max().unwrap_or(72) as f32;
            let mel_end = beat_of(inp.melody.iter().map(|n| n.end()).fold(0.0, f64::max)).max(4.0);
            view.px_per_beat = ((grid.width() - 40.0) / (mel_end + 1.0)).clamp(MIN_PPB, MAX_PPB);
            view.x0 = -0.5;
            if fit_rows {
                // also vertically: full note range with a whole-step margin top and bottom
                view.row_h = (grid.height() / (hi - lo + 5.0)).clamp(MIN_ROW_H, MAX_ROW_H);
            }
            let rows = (grid.height() / view.row_h).max(1.0);
            view.top_pitch = ((hi + lo) / 2.0 + rows / 2.0 + 0.5).clamp(MIN_PITCH + rows, MAX_PITCH);
        } else {
            let rows = (grid.height() / view.row_h).max(1.0);
            view.top_pitch = (66.0 + rows / 2.0).clamp(MIN_PITCH + rows, MAX_PITCH);
        }
        if new_epoch {
            view.selected = None;
            view.editing = None;
            view.drag = None;
        }
    }

    // Sanitize selection/edit state if the number of notes changed.
    if view.selected.is_some_and(|i| i >= inp.melody.len()) {
        view.selected = None;
    }
    if view.editing.as_ref().is_some_and(|(i, _, _)| *i >= inp.melody.len()) {
        view.editing = None;
    }
    if view.drag.is_some_and(|d| match d {
        Drag::Move { idx, .. } | Drag::ResizeLeft { idx, .. } | Drag::ResizeRight { idx, .. } => idx >= inp.melody.len(),
    }) {
        view.drag = None;
    }

    // --- Zoom requested by buttons / keyboard (anchored to the grid center) ---
    if let Some((fx, fy)) = view.zoom_req.take() {
        zoom_view(view, grid, grid.center(), fx, fy);
    }

    // --- Scroll and zoom (wheel / trackpad; Cmd+wheel or pinch = horizontal zoom,
    //     Option+wheel = vertical zoom) ---
    let hover = ui.rect_contains_pointer(grid.union(header).union(wave_r));
    if hover && view.editing.is_none() && view.drag.is_none() {
        let (scroll, zoom, cmd, alt, pointer) =
            ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta(), i.modifiers.command, i.modifiers.alt, i.pointer.hover_pos()));
        let px = pointer.map(|p| p.x).unwrap_or(grid.center().x);
        let anchor = view.x0 + (px - grid.left()) / view.px_per_beat;
        let mut factor = zoom;
        if alt && (scroll.y != 0.0 || scroll.x != 0.0) {
            let d = if scroll.y != 0.0 { scroll.y } else { scroll.x };
            zoom_view(view, grid, pointer.unwrap_or(grid.center()), 1.0, (d * 0.006).exp());
        } else if cmd && scroll.y != 0.0 {
            factor *= (scroll.y * 0.006).exp();
        } else {
            view.x0 -= scroll.x / view.px_per_beat;
            view.top_pitch += scroll.y / view.row_h;
        }
        if factor != 1.0 {
            view.px_per_beat = (view.px_per_beat * factor).clamp(MIN_PPB, MAX_PPB);
            view.x0 = anchor - (px - grid.left()) / view.px_per_beat;
        }
        let rows = (grid.height() / view.row_h).max(1.0);
        view.top_pitch = view.top_pitch.clamp(MIN_PITCH + rows, MAX_PITCH);
        view.x0 = view.x0.clamp(-4.0, end_beat + 16.0);
    }

    let x_of = |b: f32| grid.left() + (b - view.x0) * view.px_per_beat;
    let y_of = |p: f32| grid.top() + (view.top_pitch - p) * view.row_h;
    let beat_at = |x: f32| view.x0 + (x - grid.left()) / view.px_per_beat;
    let pitch_at = |y: f32| (view.top_pitch - (y - grid.top()) / view.row_h).ceil().clamp(MIN_PITCH, MAX_PITCH) as u8;
    let snap: f32 = if view.px_per_beat > 90.0 { 0.25 } else if view.px_per_beat > 45.0 { 0.5 } else { 1.0 };
    let snap_beat = |b: f32| ((b / snap).round() * snap).max(0.0);
    let snap_floor = |b: f32| ((b / snap).floor() * snap).max(0.0);

    let b0 = beat_at(grid.left()).floor() as i32;
    let b1 = beat_at(grid.right()).ceil() as i32;

    // --- 1) Header: time/bar ruler above and chords below ---
    painter.rect_filled(header, 0.0, t::PANEL);
    let ruler = Rect::from_min_max(Pos2::new(grid.left(), header.top()), Pos2::new(rect.right(), header.top() + RULER_H));
    let chords_bar = Rect::from_min_max(Pos2::new(grid.left(), ruler.bottom()), header.max);
    painter.text(Pos2::new(rect.left() + 10.0, ruler.center().y), Align2::LEFT_CENTER, t!("TIME", "TIEMPO"), FontId::proportional(9.5), t::TEXT_FAINT);
    let hp = painter.with_clip_rect(Rect::from_min_max(Pos2::new(grid.left(), header.top()), header.max));
    let show_secs = view.px_per_beat * 4.0 >= 95.0;
    for b in b0..=b1 {
        let x = x_of(b as f32);
        if b.rem_euclid(4) == 0 {
            hp.line_segment([Pos2::new(x, ruler.top() + 4.0), Pos2::new(x, ruler.bottom())], Stroke::new(1.0_f32, t::TEXT_FAINT));
            let bar_num = b.div_euclid(4) + 1;
            let lbl = if show_secs && b >= 0 {
                let secs = (b as f64 * spb).round() as i64;
                format!("{bar_num}  {}:{:02}", secs / 60, secs % 60)
            } else {
                format!("{bar_num}")
            };
            hp.text(Pos2::new(x + 4.0, ruler.top() + 4.0), Align2::LEFT_TOP, lbl, FontId::proportional(11.0), t::TEXT_DIM);
        } else {
            hp.line_segment([Pos2::new(x, ruler.bottom() - 6.0), Pos2::new(x, ruler.bottom())], Stroke::new(1.0_f32, t::TEXT_FAINT));
        }
    }
    painter.line_segment([Pos2::new(rect.left(), ruler.bottom()), Pos2::new(rect.right(), ruler.bottom())], Stroke::new(1.0_f32, t::BORDER));
    painter.text(Pos2::new(rect.left() + 10.0, chords_bar.center().y), Align2::LEFT_CENTER, t!("CHORDS", "ACORDES"), FontId::proportional(9.5), t::TEXT_FAINT);
    for (s, e, name) in inp.chords {
        let cr = Rect::from_min_max(
            Pos2::new(x_of(beat_of(*s)) + 1.0, chords_bar.top() + 3.0),
            Pos2::new(x_of(beat_of(*e)) - 2.0, chords_bar.bottom() - 3.0),
        );
        hp.rect_filled(cr, CornerRadius::same(5), t::TEAL.gamma_multiply(0.16));
        hp.rect_stroke(cr, CornerRadius::same(5), Stroke::new(1.0_f32, t::TEAL.gamma_multiply(0.45)), StrokeKind::Inside);
        hp.text(Pos2::new(cr.left() + 7.0, cr.center().y), Align2::LEFT_CENTER, name, FontId::proportional(12.0), t::TEAL);
    }
    painter.line_segment([Pos2::new(rect.left(), header.bottom()), Pos2::new(rect.right(), header.bottom())], Stroke::new(1.0_f32, t::BORDER));

    let ruler_resp = ui.interact(ruler, ui.id().with("ruler"), Sense::click_and_drag());
    if ruler_resp.clicked() || ruler_resp.dragged() {
        if let Some(p) = ruler_resp.interact_pointer_pos() {
            events.push(Event::Seek((beat_at(p.x).max(0.0) as f64 * spb).max(0.0)));
        }
    }
    if ruler_resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    // --- 2) Vocal track waveforms above (stacked ACE Studio-style lanes) ---
    painter.rect_filled(wave_r, 0.0, t::PANEL);
    // Drop waveform caches no longer in use
    let live_ptrs: Vec<usize> = inp.lanes.iter().filter_map(|l| l.track.map(|tr| Arc::as_ptr(tr) as usize)).collect();
    view.waves.retain(|k, _| live_ptrs.contains(k));

    let lane_h = wave_r.height() / n_lanes as f32;
    for (li, lane) in inp.lanes.iter().enumerate() {
        let ly0 = wave_r.top() + li as f32 * lane_h;
        let ly1 = ly0 + lane_h;
        let lane_r = Rect::from_min_max(Pos2::new(wave_r.left(), ly0), Pos2::new(wave_r.right(), ly1));
        let col = track_color(li);
        let wave_head = Rect::from_min_max(lane_r.min, Pos2::new(grid.left(), lane_r.bottom()));

        if lane.active {
            painter.rect_filled(wave_head, 0.0, col.gamma_multiply(0.12));
        }
        painter.rect_filled(
            Rect::from_min_max(wave_head.min, Pos2::new(wave_head.left() + 3.0, wave_head.bottom())),
            0.0,
            if lane.muted { t::TEXT_FAINT } else { col },
        );
        let head_resp = ui.interact(wave_head, ui.id().with(("wave-head", li)), Sense::click());
        if head_resp.clicked() {
            events.push(Event::SelectTrack(li));
        }
        if head_resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        // Singer portrait + track name and singer name
        let av = (lane_h - 10.0).clamp(16.0, 34.0);
        let av_r = Rect::from_min_size(Pos2::new(wave_head.left() + 9.0, wave_head.center().y - av / 2.0), Vec2::splat(av));
        match lane.portrait {
            Some(tex) => {
                let mut img = egui::Image::new((tex, Vec2::splat(av))).corner_radius(CornerRadius::same((av / 2.0) as u8));
                if lane.muted {
                    img = img.tint(Color32::from_gray(90));
                }
                img.paint_at(ui, av_r);
            }
            None => {
                painter.circle_filled(av_r.center(), av / 2.0, t::SURFACE_HI);
            }
        }
        painter.circle_stroke(av_r.center(), av / 2.0 + 1.0, Stroke::new(1.5_f32, if lane.muted { t::TEXT_FAINT } else { col }));
        let tx = av_r.right() + 6.0;
        let max_chars = ((wave_head.right() - tx - 4.0) / 5.6).max(3.0) as usize;
        let short_name: String = lane.name.chars().take(max_chars).collect();
        let name_col = if lane.muted { t::TEXT_FAINT } else if lane.active { Color32::WHITE } else { t::TEXT_DIM };
        if lane_h >= 34.0 {
            painter.text(Pos2::new(tx, wave_head.center().y - 6.0), Align2::LEFT_CENTER, short_name, FontId::proportional(10.0), name_col);
            let singer: String = lane.singer.chars().take(max_chars).collect();
            painter.text(Pos2::new(tx, wave_head.center().y + 7.0), Align2::LEFT_CENTER, singer, FontId::proportional(9.0), if lane.muted { t::TEXT_FAINT } else { col });
        } else {
            painter.text(Pos2::new(tx, wave_head.center().y), Align2::LEFT_CENTER, short_name, FontId::proportional(9.5), name_col);
        }

        let wave_area = Rect::from_min_max(Pos2::new(grid.left(), lane_r.top()), lane_r.max);
        let wp = painter.with_clip_rect(wave_area);
        wp.rect_filled(wave_area, 0.0, if lane.active { t::BG.gamma_multiply(0.88) } else { t::BG.gamma_multiply(0.72) });
        for b in b0..=b1 {
            let x = x_of(b as f32);
            let bar = b.rem_euclid(4) == 0;
            wp.line_segment(
                [Pos2::new(x, wave_area.top()), Pos2::new(x, wave_area.bottom())],
                Stroke::new(1.0_f32, if bar { t::GRID_BAR.gamma_multiply(0.55) } else { t::GRID_BEAT.gamma_multiply(0.3) }),
            );
        }
        let mid_y = wave_area.center().y;
        wp.line_segment([Pos2::new(wave_area.left(), mid_y), Pos2::new(wave_area.right(), mid_y)], Stroke::new(1.0_f32, t::BORDER.gamma_multiply(0.5)));

        // Lane pieces (blocks). The one being dragged is drawn shifted by `off_s`.
        let dragging = view.clip_drag.filter(|d| d.0 == li);
        let off_s = dragging.map(|d| d.3 as f64 * spb).unwrap_or(0.0);
        let n_pieces = lane.pieces.len();
        let mut blocks: Vec<(usize, Rect, f64, f64)> = Vec::new(); // (piece, visible rect, lo, hi) unshifted
        let mut trimmed: Vec<Rect> = Vec::new(); // whole range of pieces with hidden notes
        let edging = view.edge_drag.filter(|e| e.0 == li);
        for (k, pc) in lane.pieces.iter().enumerate() {
            let (mut lo, mut hi) = (pc.lo, pc.hi);
            let (mut vlo, mut vhi) = (pc.vlo, pc.vhi);
            if let Some(tr) = lane.track {
                if k == 0 {
                    lo = lo.min(tr.start_s);
                    if pc.vis.is_some_and(|v| v.0 == pc.first) {
                        vlo = lo;
                    }
                }
                if k + 1 == n_pieces {
                    hi = hi.max(tr.end_s());
                    if pc.vis.is_some_and(|v| v.1 == pc.last) {
                        vhi = hi;
                    }
                }
            }
            // while dragging an edge, the block follows the pointer
            if let Some((_, _, left, t)) = edging.filter(|e| e.1 == k) {
                if left {
                    vlo = t.min(vhi - 0.05);
                } else {
                    vhi = t.max(vlo + 0.05);
                }
            }
            let sh = if dragging.is_some_and(|d| d.1 == k) { off_s } else { 0.0 };
            let rect_of = |a: f64, b: f64| {
                let cx0 = x_of(beat_of(a + sh)).max(wave_area.left());
                let cx1 = x_of(beat_of(b + sh)).min(wave_area.right());
                (cx1 > cx0 + 2.0).then(|| Rect::from_min_max(Pos2::new(cx0, wave_area.top() + 3.0), Pos2::new(cx1, wave_area.bottom() - 3.0)))
            };
            if (vlo - lo).abs() > 1e-6 || (vhi - hi).abs() > 1e-6 {
                if let Some(r) = rect_of(lo, hi) {
                    trimmed.push(r);
                }
            }
            if let Some(r) = rect_of(vlo, vhi) {
                blocks.push((k, r, lo, hi));
            }
        }
        let clip_col = if lane.muted { t::TEXT_FAINT } else { col };
        // hidden part of trimmed pieces: a faint dashed outline, so it is clear it can be extended
        for r in &trimmed {
            let pts = [r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom(), r.left_top()];
            wp.extend(egui::Shape::dashed_line(&pts, Stroke::new(1.0_f32, clip_col.gamma_multiply(0.3)), 4.0, 4.0));
        }
        for (k, r, _, _) in &blocks {
            let moving = dragging.is_some_and(|d| d.1 == *k) || edging.is_some_and(|e| e.1 == *k);
            wp.rect_filled(*r, CornerRadius::same(5), clip_col.gamma_multiply(if moving { 0.24 } else { 0.11 }));
            wp.rect_stroke(
                *r,
                CornerRadius::same(5),
                Stroke::new(if moving { 1.5 } else { 1.0_f32 }, clip_col.gamma_multiply(if moving { 0.9 } else { 0.4 })),
                StrokeKind::Inside,
            );
        }
        // unshifted range of the piece being dragged: its audio is drawn shifted
        let moved_zone = dragging.and_then(|d| blocks.iter().find(|b| b.0 == d.1)).map(|b| (b.2, b.3));
        match lane.track {
            Some(track) => {
                let key = Arc::as_ptr(track) as usize;
                let pk = view.waves.entry(key).or_insert_with(|| peaks(track));
                let half = (wave_area.height() - 10.0).max(6.0) / 2.0;
                let stroke_col = if lane.muted { t::TEXT_FAINT.gamma_multiply(0.5) } else { col.gamma_multiply(0.92) };
                let mut x = wave_area.left();
                while x < wave_area.right() {
                    let mut t0 = beat_at(x) as f64 * spb;
                    let mut t1 = beat_at(x + 1.0) as f64 * spb;
                    if let Some((lo, hi)) = moved_zone {
                        let src = t0 - off_s;
                        if src >= lo && src < hi {
                            t0 -= off_s;
                            t1 -= off_s;
                        } else if t0 >= lo && t0 < hi {
                            x += 1.0;
                            continue; // gap left behind by the piece while dragging
                        }
                    }
                    let s0 = t0 - track.start_s;
                    let s1 = t1 - track.start_s;
                    let a = (s0 / WAVE_BLOCK_S).floor().max(0.0) as usize;
                    let b = ((s1 / WAVE_BLOCK_S).ceil().max(0.0) as usize).max(a + 1);
                    let v = pk.get(a..b.min(pk.len())).map(|s| s.iter().fold(0.0_f32, |m, x| m.max(*x))).unwrap_or(0.0);
                    if v > 0.002 {
                        let h = (v.sqrt() * half).max(0.5);
                        wp.line_segment([Pos2::new(x, mid_y - h), Pos2::new(x, mid_y + h)], Stroke::new(1.0_f32, stroke_col));
                    }
                    x += 1.0;
                }
            }
            None if lane.active && blocks.is_empty() => {
                let msg = if inp.melody.is_empty() {
                    t!("Double-click in the piano roll below to create notes, or drop a .mid file", "Doble clic en el piano roll de abajo para crear notas, o arrastra un .mid")
                } else {
                    t!("Click \"Render vocal\" to see and hear the waveform here", "Pulsa «Renderizar voz» para ver y escuchar la onda aquí")
                };
                wp.text(wave_area.center(), Align2::CENTER_CENTER, msg, FontId::proportional(11.5), t::TEXT_FAINT);
            }
            None => {}
        }
        let block_at = |p: Pos2| blocks.iter().find(|b| b.1.contains(p)).map(|b| b.0);
        // edge of a block under the pointer (6 px in from each side): (piece, left?)
        let edge_at = |p: Pos2| {
            blocks.iter().find_map(|(k, r, _, _)| {
                if p.y < r.top() || p.y > r.bottom() || r.width() < 16.0 {
                    None
                } else if (p.x - r.left()).abs() <= 6.0 {
                    Some((*k, true))
                } else if (p.x - r.right()).abs() <= 6.0 {
                    Some((*k, false))
                } else {
                    None
                }
            })
        };

        // Dragging a block moves that piece (snapped to grid; Alt = free). Clicking or
        // dragging outside blocks moves the playhead. Right-click: split, join, delete.
        let wave_resp = ui.interact(wave_area, ui.id().with(("wave", li)), Sense::click_and_drag());
        let press = ui.input(|i| i.pointer.press_origin());
        if wave_resp.drag_started_by(egui::PointerButton::Primary) && !inp.locked {
            if let Some(p) = press.or(wave_resp.interact_pointer_pos()) {
                if let Some((k, left)) = edge_at(p) {
                    view.edge_drag = Some((li, k, left, beat_at(p.x) as f64 * spb));
                    if !lane.active {
                        events.push(Event::SelectTrack(li));
                    }
                } else if let Some(k) = block_at(p) {
                    view.clip_drag = Some((li, k, beat_at(p.x), 0.0));
                    if !lane.active {
                        events.push(Event::SelectTrack(li));
                    }
                }
            }
        }
        if inp.locked && (view.clip_drag.is_some() || view.edge_drag.is_some()) {
            view.clip_drag = None; // singing started: cancel drag
            view.edge_drag = None;
        }
        if let Some((el, k, left, _)) = edging {
            if let Some(p) = wave_resp.interact_pointer_pos().or(ui.input(|i| i.pointer.latest_pos())) {
                view.edge_drag = Some((el, k, left, (beat_at(p.x).max(0.0) as f64 * spb).max(0.0)));
            }
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            if !ui.input(|i| i.pointer.primary_down()) {
                let t = view.edge_drag.map(|e| e.3).unwrap_or(0.0);
                view.edge_drag = None;
                events.push(Event::PieceEdge(li, k, left, t));
            }
        } else if let Some((dl, k, b0p, _)) = dragging {
            let pc = lane.pieces.get(k).copied();
            if let (Some(p), Some(pc)) = (wave_resp.interact_pointer_pos().or(ui.input(|i| i.pointer.latest_pos())), pc) {
                let raw = beat_at(p.x) - b0p;
                let free = ui.input(|i| i.modifiers.alt);
                let d = if free { raw } else { (raw / snap).round() * snap };
                // do not overlap neighbor pieces or go before 0
                let d = (d as f64 * spb).clamp(pc.min_d, pc.max_d) / spb;
                view.clip_drag = Some((dl, k, b0p, d as f32));
            }
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            if let Some((_, r, _, _)) = blocks.iter().find(|b| b.0 == k) {
                let d = view.clip_drag.map(|c| c.3).unwrap_or(0.0);
                let txt = tf!("{}{:.2} beats", "{}{:.2} pulsos", if d >= 0.0 { "+" } else { "" }, d);
                let bg = Rect::from_min_size(Pos2::new(r.left() + 4.0, r.top() + 2.0), Vec2::new(96.0, 16.0));
                wp.rect_filled(bg, CornerRadius::same(4), t::PANEL.gamma_multiply(0.95));
                wp.text(bg.center(), Align2::CENTER_CENTER, txt, FontId::monospace(10.0), Color32::WHITE);
            }
            if !ui.input(|i| i.pointer.primary_down()) {
                let d = view.clip_drag.map(|c| c.3).unwrap_or(0.0);
                view.clip_drag = None;
                if d.abs() > 1e-4 {
                    events.push(Event::MovePiece(li, k, d as f64 * spb));
                }
            }
        } else {
            if wave_resp.clicked() || (wave_resp.dragged() && view.clip_drag.is_none() && view.edge_drag.is_none()) {
                if let Some(p) = wave_resp.interact_pointer_pos() {
                    events.push(Event::Seek((beat_at(p.x).max(0.0) as f64 * spb).max(0.0)));
                }
            }
            let hovered_block = wave_resp.hover_pos().and_then(block_at);
            let hovered_edge = wave_resp.hover_pos().and_then(edge_at);
            if !inp.locked && hovered_edge.is_some() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            } else if !inp.locked && hovered_block.is_some() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
            }
            if !inp.locked && wave_resp.secondary_clicked() {
                if let Some(p) = wave_resp.interact_pointer_pos() {
                    view.piece_menu = block_at(p).map(|k| (li, k, beat_at(p.x) as f64 * spb));
                    if view.piece_menu.is_some() && !lane.active {
                        events.push(Event::SelectTrack(li));
                    }
                }
            }
            if let Some((_, k, t_s)) = view.piece_menu.filter(|m| m.0 == li && !inp.locked) {
                let mut close = false;
                wave_resp.clone().context_menu(|ui| {
                    ui.set_min_width(170.0);
                    if ui.button(t!("Split here", "Cortar aquí")).clicked() {
                        events.push(Event::CutAt(li, t_s));
                        close = true;
                    }
                    if k + 1 < n_pieces && ui.button(t!("Join with next", "Unir con el siguiente")).clicked() {
                        events.push(Event::JoinPiece(li, k));
                        close = true;
                    }
                    if ui.button(egui::RichText::new(t!("Delete piece", "Borrar trozo")).color(t::DANGER)).clicked() {
                        events.push(Event::DeletePiece(li, k));
                        close = true;
                    }
                    if close {
                        ui.close_menu();
                    }
                });
                if close {
                    view.piece_menu = None;
                }
            } else if hovered_block.is_some() && !inp.locked {
                wave_resp.on_hover_text(t!(
                    "Drag to move · drag an edge to trim or extend · right-click: split, join, or delete",
                    "Arrastra para mover · arrastra un borde para recortar o alargar · clic derecho: cortar, unir o borrar"
                ));
            }
        }
        if li + 1 < n_lanes {
            painter.line_segment([Pos2::new(wave_r.left(), ly1), Pos2::new(wave_r.right(), ly1)], Stroke::new(1.0_f32, t::BORDER));
        }
    }
    painter.line_segment([Pos2::new(grid.left(), wave_r.top()), Pos2::new(grid.left(), wave_r.bottom())], Stroke::new(1.0_f32, t::BORDER));
    painter.line_segment([Pos2::new(rect.left(), wave_r.bottom()), Pos2::new(rect.right(), wave_r.bottom())], Stroke::new(1.0_f32, t::BORDER));

    // --- 3) Per-note expression icon toolbar (ACE Studio style) ---
    painter.rect_filled(toolbar_r, 0.0, t::PANEL);
    painter.line_segment([Pos2::new(rect.left(), toolbar_r.bottom()), Pos2::new(rect.right(), toolbar_r.bottom())], Stroke::new(1.0_f32, t::BORDER));
    let mut tb_ui = ui.new_child(egui::UiBuilder::new().max_rect(toolbar_r.shrink2(Vec2::new(8.0, 3.0))).layout(egui::Layout::left_to_right(egui::Align::Center)));
    tb_ui.spacing_mut().item_spacing.x = 4.0;
    tb_ui.label(egui::RichText::new(t!("NOTE", "NOTA")).size(9.5).color(t::TEXT_FAINT).strong());
    tb_ui.add_space(4.0);

    let sel_expr = view.selected.and_then(|i| inp.exprs.get(i).copied());
    for tool in ExprTool::ALL {
        let active = view.expr_tool == tool;
        let has_val = sel_expr.is_some_and(|e| tool.get(e).abs() > 1e-3);
        let color = tool.color();
        let (btn_r, btn_resp) = tb_ui.allocate_exact_size(Vec2::new(26.0, 26.0), Sense::click());
        let fill = if active {
            color.gamma_multiply(0.24)
        } else if btn_resp.hovered() {
            t::SURFACE_HI
        } else {
            t::SURFACE
        };
        let stroke = if active { Stroke::new(1.2_f32, color) } else { Stroke::new(1.0_f32, t::BORDER) };
        tb_ui.painter().rect_filled(btn_r, CornerRadius::same(6), fill);
        tb_ui.painter().rect_stroke(btn_r, CornerRadius::same(6), stroke, StrokeKind::Inside);
        draw_tool_icon(tb_ui.painter(), btn_r, tool, if active || has_val { color } else { t::TEXT_DIM });
        if has_val {
            tb_ui.painter().circle_filled(Pos2::new(btn_r.right() - 4.0, btn_r.top() + 4.0), 2.5, color);
        }
        if btn_resp.clicked() {
            view.expr_tool = tool;
        }
        if btn_resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        btn_resp.on_hover_text(tool.label());
    }

    tb_ui.add_space(8.0);
    if let (Some(sel_idx), Some(mut expr)) = (view.selected, sel_expr) {
        let tool = view.expr_tool;
        let (lo, hi, def) = tool.range();
        let color = tool.color();
        let mut val = tool.get(expr);
        tb_ui.label(egui::RichText::new(note_name(inp.melody[sel_idx].midi)).size(11.5).color(t::TEXT_DIM));
        // Note lyric: visible button that opens the inline editor (also double-click or Enter)
        let tok = inp.tokens.get(sel_idx).cloned().unwrap_or_default();
        let lyric_btn = egui::Button::new(
            egui::RichText::new(tf!("Lyric:  {}", "Letra:  {}", if tok.is_empty() { "—" } else { tok.as_str() })).size(12.0).color(Color32::WHITE),
        )
        .fill(t::ACCENT.gamma_multiply(0.35))
        .stroke(Stroke::new(1.0_f32, t::ACCENT))
        .corner_radius(CornerRadius::same(6));
        if tb_ui.add_enabled(!inp.locked, lyric_btn).on_hover_text(t!("Change this note's lyric (double-click the note or press Enter). Tab moves to the next note; '+' extends the previous syllable", "Cambiar la letra de esta nota (doble clic en la nota o Enter). Tab pasa a la siguiente; «+» alarga la sílaba anterior")).clicked() {
            view.editing = Some((sel_idx, tok, true));
        }
        // a hidden note (trimmed edge) can always be brought back, even after joining pieces
        if expr.hidden {
            tb_ui.add_space(6.0);
            if tb_ui
                .add_enabled(!inp.locked, egui::Button::new(egui::RichText::new(t!("Show note", "Mostrar nota")).size(12.0)))
                .on_hover_text(t!("This note is hidden by a trimmed piece edge and is not sung", "Esta nota está oculta por un borde recortado y no se canta"))
                .clicked()
            {
                events.push(Event::ShowNote(sel_idx));
            }
        }
        tb_ui.add_space(6.0);
        tb_ui.label(egui::RichText::new(tool.label()).size(12.0).strong().color(color));

        // Compact slider built into the toolbar
        let slider_w = (tb_ui.available_width() - 120.0).clamp(90.0, 210.0);
        let (srect, sresp) = tb_ui.allocate_exact_size(Vec2::new(slider_w, 22.0), Sense::click_and_drag());
        let mut changed = false;
        if inp.locked {
            // read-only while singing
        } else if sresp.double_clicked() {
            val = def;
            changed = true;
        } else if sresp.dragged() || sresp.clicked() {
            if let Some(pos) = sresp.interact_pointer_pos() {
                let frac = ((pos.x - srect.left()) / srect.width().max(1.0)).clamp(0.0, 1.0);
                val = lo + frac * (hi - lo);
                changed = true;
            }
        }
        if sresp.hovered() || sresp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        let sp = tb_ui.painter();
        let tr = Rect::from_center_size(srect.center(), Vec2::new(srect.width(), 5.0));
        sp.rect_filled(tr, CornerRadius::same(3), t::BG);
        let to_x = |v: f32| srect.left() + ((v - lo) / (hi - lo)).clamp(0.0, 1.0) * srect.width();
        let xv = to_x(val);
        let xd = to_x(def);
        sp.line_segment([Pos2::new(xd, tr.top() - 2.0), Pos2::new(xd, tr.bottom() + 2.0)], Stroke::new(1.0_f32, t::BORDER));
        if (xv - xd).abs() > 0.5 {
            sp.rect_filled(Rect::from_min_max(Pos2::new(xv.min(xd), tr.top()), Pos2::new(xv.max(xd), tr.bottom())), CornerRadius::same(3), color);
        }
        sp.circle_filled(Pos2::new(xv, srect.center().y), if sresp.hovered() || sresp.dragged() { 6.0 } else { 5.0 }, Color32::WHITE);

        tb_ui.label(egui::RichText::new(tool.format(val)).font(FontId::monospace(11.5)).color(if (val - def).abs() > 1e-3 { color } else { t::TEXT_DIM }));

        if changed && !inp.locked {
            tool.set(&mut expr, val);
            events.push(Event::SetNoteExpr(sel_idx, expr));
        }
        if !expr.is_default() && tb_ui.add_enabled(!inp.locked, egui::Button::new(t!("Reset note", "Reset nota")).small()).clicked() {
            events.push(Event::SetNoteExpr(sel_idx, NoteExpr::default()));
        }
    } else {
        tb_ui.label(
            egui::RichText::new(tf!("{} · Click a note to edit · Double-click: edit lyric · Drag body/edges to move or resize", "{} · Clic en una nota para editarla · Doble clic: cambiar su letra · Arrastra cuerpo/bordes para mover o alargar", view.expr_tool.label()))
                .size(11.5)
                .color(t::TEXT_FAINT),
        );
    }
    tb_ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        if t::chip(ui, view.show_curves, t!("Curves", "Curvas")).on_hover_text(t!("Open continuous curves lane (pencil for pitch, breathiness, energy, and tension)", "Abrir carril de curvas continuas (lápiz de pitch, aire, energía y tensión)")).clicked() {
            view.show_curves = !view.show_curves;
        }
    });

    // --- 4) Piano roll below: rows (white/black keys) and grid ---
    let gp = painter.with_clip_rect(grid);
    let first = (view.top_pitch - grid.height() / view.row_h).floor() as i32;
    for p in first..=view.top_pitch.ceil() as i32 {
        let y = y_of(p as f32);
        let row = Rect::from_min_max(Pos2::new(grid.left(), y), Pos2::new(grid.right(), y + view.row_h));
        let black = matches!(p.rem_euclid(12), 1 | 3 | 6 | 8 | 10);
        gp.rect_filled(row, 0.0, if black { t::ROW_BLACK } else { t::ROW_WHITE });
        if p.rem_euclid(12) == 0 {
            gp.line_segment([Pos2::new(grid.left(), y + view.row_h), Pos2::new(grid.right(), y + view.row_h)], Stroke::new(1.0_f32, t::GRID_BEAT));
        }
    }
    let sub = view.px_per_beat > 70.0;
    for b in b0..=b1 {
        let x = x_of(b as f32);
        let bar = b.rem_euclid(4) == 0;
        gp.line_segment([Pos2::new(x, grid.top()), Pos2::new(x, grid.bottom())], Stroke::new(1.0_f32, if bar { t::GRID_BAR } else { t::GRID_BEAT }));
        if sub {
            for q in 1..4 {
                let xq = x_of(b as f32 + q as f32 / 4.0);
                gp.line_segment([Pos2::new(xq, grid.top()), Pos2::new(xq, grid.bottom())], Stroke::new(1.0_f32, t::GRID_BEAT.gamma_multiply(0.5)));
            }
        }
    }

    // --- Piano roll interaction (create, move, resize from either edge, delete) ---
    let grid_resp = ui.interact(grid, ui.id().with("grid"), Sense::click_and_drag());
    let (hover_pos, interact_pos, press_origin) = ui.input(|i| (i.pointer.hover_pos(), i.pointer.interact_pos(), i.pointer.press_origin()));

    let note_rect = |i: usize, n: &MidiNote, drag: Option<Drag>| -> Rect {
        let (start, dur, midi) = match drag {
            Some(Drag::Move { idx, cur_start, cur_midi, dur, .. }) if idx == i => (cur_start, dur, cur_midi),
            Some(Drag::ResizeLeft { idx, orig_end, cur_start, midi }) if idx == i => (cur_start, (orig_end - cur_start).max(0.05), midi),
            Some(Drag::ResizeRight { idx, start, cur_dur, midi }) if idx == i => (start, cur_dur, midi),
            _ => (n.start, n.duration, n.midi),
        };
        let x0 = x_of(beat_of(start));
        let x1 = x_of(beat_of(start + dur)) - 1.5;
        let y = y_of(midi as f32);
        Rect::from_min_max(Pos2::new(x0, y + 1.0), Pos2::new(x1.max(x0 + 6.0), y + view.row_h - 1.0))
    };

    let hit_at = |pos: Pos2, drag: Option<Drag>| -> Option<(usize, HitPart)> {
        for (i, n) in inp.melody.iter().enumerate() {
            let nr = note_rect(i, n, drag);
            if nr.contains(pos) {
                let edge = RESIZE_HANDLE_PX.min(nr.width() * 0.28);
                let part = if nr.width() >= 14.0 && pos.x >= nr.right() - edge {
                    HitPart::RightEdge
                } else if nr.width() >= 14.0 && pos.x <= nr.left() + edge {
                    HitPart::LeftEdge
                } else {
                    HitPart::Body
                };
                return Some((i, part));
            }
        }
        None
    };

    let hovered_note = hover_pos.filter(|p| grid.contains(*p)).and_then(|p| hit_at(p, view.drag));
    if view.drag.is_none() && view.editing.is_none() && !inp.locked {
        if let Some((_, part)) = hovered_note {
            ui.ctx().set_cursor_icon(match part {
                HitPart::LeftEdge | HitPart::RightEdge => egui::CursorIcon::ResizeHorizontal,
                HitPart::Body => egui::CursorIcon::Grab,
            });
        }
    }

    // Drag start using `press_origin` (avoids missing the note if the mouse already moved a few px)
    if grid_resp.drag_started_by(egui::PointerButton::Primary) && view.editing.is_none() && !inp.locked {
        if let Some(pos) = press_origin.or(interact_pos) {
            if let Some((i, part)) = hit_at(pos, None) {
                let n = &inp.melody[i];
                view.selected = Some(i);
                events.push(Event::Audition(n.midi));
                view.drag = Some(match part {
                    HitPart::RightEdge => Drag::ResizeRight { idx: i, start: n.start, cur_dur: n.duration, midi: n.midi },
                    HitPart::LeftEdge => Drag::ResizeLeft { idx: i, orig_end: n.end(), cur_start: n.start, midi: n.midi },
                    HitPart::Body => Drag::Move {
                        idx: i,
                        grab_beat_offset: beat_at(pos.x) - beat_of(n.start),
                        cur_start: n.start,
                        cur_midi: n.midi,
                        dur: n.duration,
                    },
                });
            }
        }
    }

    // Continuous update while dragging
    if let Some(mut d) = view.drag {
        if grid_resp.dragged_by(egui::PointerButton::Primary) {
            if let Some(pos) = interact_pos {
                let min_step = snap.min(0.25);
                match &mut d {
                    Drag::Move { grab_beat_offset, cur_start, cur_midi, .. } => {
                        let b = snap_beat(beat_at(pos.x) - *grab_beat_offset);
                        *cur_start = (b as f64) * spb;
                        let new_midi = pitch_at(pos.y);
                        if new_midi != *cur_midi {
                            events.push(Event::Audition(new_midi));
                        }
                        *cur_midi = new_midi;
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                    }
                    Drag::ResizeRight { start, cur_dur, .. } => {
                        let start_b = beat_of(*start);
                        let end_b = snap_beat(beat_at(pos.x)).max(start_b + min_step);
                        *cur_dur = ((end_b - start_b) as f64 * spb).max(0.05);
                        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                    }
                    Drag::ResizeLeft { orig_end, cur_start, .. } => {
                        let end_b = beat_of(*orig_end);
                        let new_b = snap_beat(beat_at(pos.x)).min((end_b - min_step).max(0.0));
                        *cur_start = (new_b as f64) * spb;
                        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                    }
                }
                view.drag = Some(d);
            }
        } else {
            match d {
                Drag::Move { idx, cur_start, cur_midi, dur, .. } => {
                    events.push(Event::UpdateNote(idx, cur_start, dur, cur_midi));
                }
                Drag::ResizeRight { idx, start, cur_dur, midi } => {
                    events.push(Event::UpdateNote(idx, start, cur_dur, midi));
                }
                Drag::ResizeLeft { idx, orig_end, cur_start, midi } => {
                    events.push(Event::UpdateNote(idx, cur_start, (orig_end - cur_start).max(0.05), midi));
                }
            }
            view.drag = None;
        }
    }

    // --- Ghost notes from other parallel tracks (for building vocal chords / duets) ---
    for (ti, ghost_notes) in inp.ghosts {
        let gcol = track_color(*ti);
        for n in ghost_notes {
            let x0 = x_of(beat_of(n.start));
            let x1 = x_of(beat_of(n.end())) - 1.5;
            let y = y_of(n.midi as f32);
            let nr = Rect::from_min_max(Pos2::new(x0, y + 2.0), Pos2::new(x1.max(x0 + 4.0), y + view.row_h - 2.0));
            gp.rect_filled(nr, CornerRadius::same(4), gcol.gamma_multiply(0.18));
            gp.rect_stroke(nr, CornerRadius::same(4), Stroke::new(1.0_f32, gcol.gamma_multiply(0.45)), StrokeKind::Inside);
        }
    }

    // --- Rows for held keys and notes currently being recorded ---
    for p in 0..128u8 {
        if (inp.held_keys >> p) & 1 == 1 {
            let y = y_of(p as f32);
            let row = Rect::from_min_max(Pos2::new(grid.left(), y), Pos2::new(grid.right(), y + view.row_h));
            gp.rect_filled(row, 0.0, t::ACCENT.gamma_multiply(0.10));
        }
    }
    let rec_red = Color32::from_rgb(226, 72, 72);
    for &(start, end, midi) in inp.recording {
        let x0 = x_of(beat_of(start));
        let x1 = x_of(beat_of(end));
        let y = y_of(midi as f32);
        let nr = Rect::from_min_max(Pos2::new(x0, y + 2.0), Pos2::new(x1.max(x0 + 4.0), y + view.row_h - 2.0));
        gp.rect_filled(nr, CornerRadius::same(4), rec_red.gamma_multiply(0.75));
        gp.rect_stroke(nr, CornerRadius::same(4), Stroke::new(1.0_f32, rec_red), StrokeKind::Inside);
    }

    // --- Draw notes (with visual indicators for vibrato, pitch cents, and edge handles) ---
    let phrases = phrase_ranges(inp.melody);
    for (pi, r) in phrases.iter().enumerate() {
        for i in r.clone() {
            let n = &inp.melody[i];
            let nr = note_rect(i, n, view.drag);
            let expr = inp.exprs.get(i).copied().unwrap_or_default();
            let selected = view.selected == Some(i);
            let is_hovered = hovered_note.is_some_and(|(hi, _)| hi == i);
            let fill = if selected { t::NOTE_SEL } else if pi % 2 == 0 { t::NOTE } else { t::NOTE_ALT };
            // hidden by trimming its piece's edge: kept, but not sung
            let fill = if expr.hidden { fill.gamma_multiply(0.28) } else { fill };
            gp.rect_filled(nr, CornerRadius::same(4), fill);
            gp.line_segment(
                [Pos2::new(nr.left() + 3.0, nr.top() + 0.5), Pos2::new(nr.right() - 3.0, nr.top() + 0.5)],
                Stroke::new(1.0_f32, Color32::from_white_alpha(60)),
            );

            // Vibrato wave inside the note when vibrato > 0
            if expr.vibrato > 0.01 && nr.width() > 16.0 {
                let steps = (nr.width() / 3.0).clamp(8.0, 48.0) as usize;
                let amp = (expr.vibrato * 3.5).clamp(1.0, 3.5);
                let y_base = nr.bottom() - 4.0;
                let pts: Vec<Pos2> = (0..=steps)
                    .map(|k| {
                        let u = k as f32 / steps as f32;
                        let x = nr.left() + 3.0 + u * (nr.width() - 6.0);
                        let y = y_base + (u * std::f32::consts::TAU * (nr.width() / 16.0).max(2.0)).sin() * amp;
                        Pos2::new(x, y)
                    })
                    .collect();
                gp.add(egui::Shape::line(pts, Stroke::new(1.2_f32, ExprTool::Vibrato.color().gamma_multiply(0.9))));
            }

            // Indicator dot when the note has custom expression
            if !(NoteExpr { hidden: false, ..expr }).is_default() {
                gp.circle_filled(Pos2::new(nr.right() - 4.5, nr.top() + 4.5), 2.5, t::TEAL);
            }

            // Visual resize handles on left/right edges when selected or hovered
            if (selected || is_hovered) && nr.width() >= 18.0 {
                let gcol = Color32::from_white_alpha(150);
                gp.line_segment([Pos2::new(nr.left() + 3.5, nr.top() + 4.0), Pos2::new(nr.left() + 3.5, nr.bottom() - 4.0)], Stroke::new(1.2_f32, gcol));
                gp.line_segment([Pos2::new(nr.right() - 3.5, nr.top() + 4.0), Pos2::new(nr.right() - 3.5, nr.bottom() - 4.0)], Stroke::new(1.2_f32, gcol));
            }
            if selected {
                gp.rect_stroke(nr, CornerRadius::same(4), Stroke::new(1.5_f32, Color32::WHITE), StrokeKind::Outside);
            }

            let tok = inp.tokens.get(i).map(String::as_str).unwrap_or("");
            let mut label = match tok {
                "+" => "–".to_string(),
                w => w.to_string(),
            };
            if expr.pitch_cents.abs() >= 1.0 && nr.width() > 54.0 {
                label.push_str(&format!(" {:+.0}c", expr.pitch_cents));
            }
            let color = match tok {
                _ if expr.hidden => Color32::from_white_alpha(90),
                "+" => Color32::from_white_alpha(150),
                _ if inp.placeholder => Color32::from_white_alpha(130),
                _ => Color32::WHITE,
            };
            let font = FontId::proportional((view.row_h * 0.70).clamp(10.0, 14.0));
            let galley = gp.layout_no_wrap(label, font, color);
            if galley.size().x + 10.0 <= nr.width() {
                gp.galley(Pos2::new(nr.left() + 6.0, nr.center().y - galley.size().y / 2.0), galley, color);
            } else {
                gp.galley(Pos2::new(nr.left() + 1.0, nr.top() - galley.size().y - 1.0), galley, color);
            }
        }
    }

    // Floating label showing pitch and duration in beats while dragging/resizing
    if let Some(d) = view.drag {
        let (idx, dur_s, midi) = match d {
            Drag::Move { idx, dur, cur_midi, .. } => (idx, dur, cur_midi),
            Drag::ResizeLeft { idx, orig_end, cur_start, midi } => (idx, (orig_end - cur_start).max(0.05), midi),
            Drag::ResizeRight { idx, cur_dur, midi, .. } => (idx, cur_dur, midi),
        };
        if let Some(n) = inp.melody.get(idx) {
            let nr = note_rect(idx, n, Some(d));
            let txt = tf!("{} · {:.2} beats", "{} · {:.2} pulsos", note_name(midi), beat_of(dur_s));
            let bg = Rect::from_min_size(Pos2::new(nr.left(), (nr.top() - 22.0).max(grid.top() + 2.0)), Vec2::new(112.0, 18.0));
            gp.rect_filled(bg, CornerRadius::same(4), t::PANEL.gamma_multiply(0.95));
            gp.rect_stroke(bg, CornerRadius::same(4), Stroke::new(1.0_f32, t::ACCENT), StrokeKind::Inside);
            gp.text(bg.center(), Align2::CENTER_CENTER, txt, FontId::monospace(10.5), Color32::WHITE);
        }
    }

    // While singing: banner at top of grid (editing resumes when done)
    if inp.locked {
        let txt = t!("Singing… editing resumes when finished", "Cantando… la edición vuelve al terminar");
        let galley = ui.painter().layout_no_wrap(txt.into(), FontId::proportional(12.0), Color32::WHITE);
        let r = Rect::from_center_size(Pos2::new(grid.center().x, grid.top() + 18.0), galley.size() + Vec2::new(22.0, 10.0));
        let p = ui.painter().with_clip_rect(grid);
        p.rect_filled(r, CornerRadius::same(10), t::ACCENT.gamma_multiply(0.85));
        p.galley(r.center() - galley.size() / 2.0, galley, Color32::WHITE);
    }

    // Single click: select note (or deselect)
    if grid_resp.clicked_by(egui::PointerButton::Primary) {
        view.selected = interact_pos.and_then(|p| hit_at(p, view.drag)).map(|(i, _)| i);
        if let Some(i) = view.selected {
            events.push(Event::Audition(inp.melody[i].midi));
        }
    }
    // Right click on a note: delete it
    if grid_resp.clicked_by(egui::PointerButton::Secondary) && !inp.locked {
        if let Some((i, _)) = interact_pos.and_then(|p| hit_at(p, view.drag)) {
            events.push(Event::DeleteNote(i));
            view.selected = None;
            view.editing = None;
        }
    }
    // Double click: on a note = edit lyric; on empty space = create MIDI note
    if grid_resp.double_clicked_by(egui::PointerButton::Primary) && !inp.locked {
        if let Some(pos) = interact_pos {
            if let Some((i, _)) = hit_at(pos, view.drag) {
                view.selected = Some(i);
                view.editing = Some((i, inp.tokens.get(i).cloned().unwrap_or_default(), true));
            } else {
                let start_b = snap_floor(beat_at(pos.x));
                let dur_b = snap.max(1.0);
                let midi = pitch_at(pos.y);
                events.push(Event::AddNote(start_b as f64 * spb, dur_b as f64 * spb, midi));
                events.push(Event::Audition(midi));
            }
        }
    }

    // Keyboard: Enter edits lyric, Delete/Backspace deletes note, arrow keys navigate.
    if view.editing.is_none() && !ui.ctx().wants_keyboard_input() {
        if let Some(i) = view.selected {
            let (enter, del, left, right) = ui.input(|inp| {
                (
                    inp.key_pressed(Key::Enter),
                    inp.key_pressed(Key::Delete) || inp.key_pressed(Key::Backspace),
                    inp.key_pressed(Key::ArrowLeft),
                    inp.key_pressed(Key::ArrowRight),
                )
            });
            if del && !inp.locked {
                events.push(Event::DeleteNote(i));
                view.selected = None;
            } else if enter && !inp.locked {
                view.editing = Some((i, inp.tokens.get(i).cloned().unwrap_or_default(), true));
            } else if left && i > 0 {
                view.selected = Some(i - 1);
            } else if right && i + 1 < inp.melody.len() {
                view.selected = Some(i + 1);
            }
        }
    }

    // --- Inline syllable editing on the note ---
    if inp.locked {
        view.editing = None;
    }
    if let Some((i, text, want_focus)) = view.editing.as_mut() {
        let i = *i;
        let n = &inp.melody[i];
        let pos = Pos2::new(x_of(beat_of(n.start)), y_of(n.midi as f32) - 30.0);
        let mut commit = None;
        let mut cancel = false;
        egui::Area::new(ui.id().with("lyric-edit")).fixed_pos(pos).order(egui::Order::Foreground).show(ui.ctx(), |ui| {
            egui::Frame::popup(ui.style()).inner_margin(4.0).show(ui, |ui| {
                let out = egui::TextEdit::singleline(text).desired_width(110.0).font(FontId::proportional(14.0)).hint_text(t!("word or +", "palabra o +")).show(ui);
                let r = out.response;
                if *want_focus {
                    // Select the entire word on open so typing replaces it.
                    r.request_focus();
                    let mut state = out.state;
                    let n = text.chars().count();
                    state.cursor.set_char_range(Some(egui::text::CCursorRange::two(egui::text::CCursor::new(0), egui::text::CCursor::new(n))));
                    state.store(ui.ctx(), r.id);
                    *want_focus = false;
                }
                let (enter, tab, esc) = ui.input(|i| (i.key_pressed(Key::Enter), i.key_pressed(Key::Tab), i.key_pressed(Key::Escape)));
                if esc {
                    cancel = true;
                } else if r.lost_focus() || enter || tab {
                    commit = Some(tab);
                }
            });
        });
        if cancel {
            view.editing = None;
        } else if let Some(tab) = commit {
            let word = text.trim().to_string();
            if !word.is_empty() {
                events.push(Event::SetToken(i, word));
            }
            view.editing = None;
            if tab && i + 1 < inp.melody.len() {
                view.selected = Some(i + 1);
                view.editing = Some((i + 1, inp.tokens.get(i + 1).cloned().unwrap_or_default(), true));
            }
        }
    }

    // --- Vertical keyboard on the left of the piano roll ---
    let keys_resp = ui.interact(keys, ui.id().with("roll-keys"), Sense::click_and_drag());
    if keys_resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if keys_resp.clicked() || keys_resp.drag_started() || keys_resp.dragged() {
        if let Some(pos) = keys_resp.interact_pointer_pos() {
            let p = pitch_at(pos.y);
            if keys_resp.clicked() || keys_resp.drag_started() || view.last_key != Some(p) {
                events.push(Event::Audition(p));
            }
            view.last_key = Some(p);
        }
    } else {
        view.last_key = None;
    }
    let kp = painter.with_clip_rect(keys);
    for p in first..=view.top_pitch.ceil() as i32 {
        let y = y_of(p as f32);
        let key = Rect::from_min_max(Pos2::new(keys.left(), y), Pos2::new(keys.right() - 1.0, y + view.row_h));
        let black = matches!(p.rem_euclid(12), 1 | 3 | 6 | 8 | 10);
        let used = inp.melody.iter().any(|n| n.midi as i32 == p);
        let pressed = (0..128).contains(&p) && (inp.held_keys >> p) & 1 == 1;
        let fill = match (black, used) {
            _ if pressed => t::ACCENT_HI,
            (_, true) => t::ACCENT.gamma_multiply(0.6),
            (true, _) => Color32::from_rgb(0x24, 0x25, 0x2c),
            (false, _) => Color32::from_rgb(0xcf, 0xd0, 0xd8),
        };
        let kr = if black { Rect::from_min_max(key.min, Pos2::new(keys.left() + KEYS_W * 0.62, key.max.y)) } else { key };
        kp.rect_filled(kr.shrink2(Vec2::new(0.0, 0.5)), CornerRadius { nw: 0, ne: 3, sw: 0, se: 3 }, fill);
        if p.rem_euclid(12) == 0 {
            kp.text(Pos2::new(keys.right() - 5.0, key.center().y), Align2::RIGHT_CENTER, note_name(p as u8), FontId::proportional(10.0), Color32::from_rgb(0x40, 0x41, 0x4c));
        }
    }
    painter.line_segment([Pos2::new(keys.right(), keys.top()), Pos2::new(keys.right(), keys.bottom())], Stroke::new(1.0_f32, t::BORDER));

    // --- Bottom continuous curves lane (Phase 3: pencil for pitch, breathiness, energy, tension) ---
    if view.show_curves && curve_r.height() > 24.0 {
        painter.rect_filled(curve_r, 0.0, t::PANEL);
        painter.line_segment([Pos2::new(curve_r.left(), curve_r.top()), Pos2::new(curve_r.right(), curve_r.top())], Stroke::new(1.5_f32, t::BORDER));
        let head_r = Rect::from_min_max(curve_r.min, Pos2::new(grid.left(), curve_r.bottom()));
        let mut ch_ui = ui.new_child(egui::UiBuilder::new().max_rect(head_r.shrink(3.0)).layout(egui::Layout::top_down(egui::Align::LEFT)));
        ch_ui.spacing_mut().item_spacing.y = 2.0;
        for ck in CurveKind::ALL {
            let active = view.curve_kind == ck;
            let txt = egui::RichText::new(ck.label()).size(9.5).color(if active { ck.color() } else { t::TEXT_FAINT });
            if ch_ui.add(egui::Button::new(txt).fill(if active { ck.color().gamma_multiply(0.18) } else { Color32::TRANSPARENT }).min_size(Vec2::new(head_r.width() - 6.0, 16.0))).clicked() {
                view.curve_kind = ck;
            }
        }
        painter.line_segment([Pos2::new(grid.left(), curve_r.top()), Pos2::new(grid.left(), curve_r.bottom())], Stroke::new(1.0_f32, t::BORDER));

        let ca = Rect::from_min_max(Pos2::new(grid.left(), curve_r.top() + 2.0), curve_r.max);
        let cp = painter.with_clip_rect(ca);
        cp.rect_filled(ca, 0.0, t::BG.gamma_multiply(0.9));
        for b in b0..=b1 {
            let x = x_of(b as f32);
            let bar = b.rem_euclid(4) == 0;
            cp.line_segment([Pos2::new(x, ca.top()), Pos2::new(x, ca.bottom())], Stroke::new(1.0_f32, if bar { t::GRID_BAR.gamma_multiply(0.5) } else { t::GRID_BEAT.gamma_multiply(0.3) }));
        }
        let mid_cy = ca.center().y;
        cp.line_segment([Pos2::new(ca.left(), mid_cy), Pos2::new(ca.right(), mid_cy)], Stroke::new(1.0_f32, t::BORDER));

        let ck = view.curve_kind;
        let (lo, hi) = ck.range();
        let col = ck.color();
        let pts = ck.points(inp.curves);
        if pts.len() >= 2 {
            let screen_pts: Vec<Pos2> = pts
                .iter()
                .map(|pt| {
                    let x = x_of(beat_of(pt.t as f64));
                    let frac = ((pt.v - lo) / (hi - lo)).clamp(0.0, 1.0);
                    let y = ca.bottom() - frac * ca.height();
                    Pos2::new(x, y)
                })
                .collect();
            cp.add(egui::Shape::line(screen_pts, Stroke::new(2.0_f32, col)));
        } else {
            cp.text(ca.center(), Align2::CENTER_CENTER, t!("Drag here to draw the curve · Right-click to clear", "Arrastra aquí para dibujar la curva · Clic derecho para borrar"), FontId::proportional(11.0), t::TEXT_FAINT);
        }

        let c_resp = ui.interact(ca, ui.id().with("curve-lane"), Sense::click_and_drag());
        if c_resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        if inp.locked {
            view.drawing_curve = false;
        } else if c_resp.clicked_by(egui::PointerButton::Secondary) {
            events.push(Event::ClearCurve(ck));
            events.push(Event::CommitCurve);
        } else if c_resp.dragged_by(egui::PointerButton::Primary) || c_resp.clicked_by(egui::PointerButton::Primary) {
            if let Some(pos) = c_resp.interact_pointer_pos() {
                let t_s = (beat_at(pos.x).max(0.0) as f64 * spb) as f32;
                let frac = ((ca.bottom() - pos.y) / ca.height().max(1.0)).clamp(0.0, 1.0);
                let v = lo + frac * (hi - lo);
                events.push(Event::DrawCurvePoint(ck, CurvePoint { t: t_s, v }));
                view.drawing_curve = true;
            }
        } else if view.drawing_curve {
            view.drawing_curve = false;
            events.push(Event::CommitCurve);
        }
    }

    // --- Playhead: crosses ruler, chords, waveform, and piano roll (without covering toolbar) ---
    let draw_head = |s: f32, color: Color32, width: f32| {
        let x = x_of(beat_of(s as f64));
        let top_fp = painter.with_clip_rect(Rect::from_min_max(Pos2::new(grid.left(), rect.top()), Pos2::new(rect.right(), wave_r.bottom())));
        top_fp.line_segment([Pos2::new(x, ruler.top()), Pos2::new(x, wave_r.bottom())], Stroke::new(width, color));
        top_fp.add(egui::Shape::convex_polygon(
            vec![Pos2::new(x - 6.0, ruler.top()), Pos2::new(x + 6.0, ruler.top()), Pos2::new(x, ruler.top() + 8.0)],
            color,
            Stroke::NONE,
        ));
        let bot_fp = painter.with_clip_rect(grid);
        bot_fp.line_segment([Pos2::new(x, grid.top()), Pos2::new(x, grid.bottom())], Stroke::new(width, color));
    };
    if inp.position_s.is_finite() {
        draw_head(inp.position_s, t::PLAYHEAD, 2.0);
    } else if inp.seek_s.is_finite() {
        draw_head(inp.seek_s, t::PLAYHEAD.gamma_multiply(0.85), 1.5);
    } else {
        draw_head(0.0, t::PLAYHEAD.gamma_multiply(0.5), 1.2);
    }

    // --- DAW-style zoom: floating buttons and shortcuts (Cmd + / Cmd − / Cmd 0) ---
    zoom_controls(ui, view, grid);
    if view.editing.is_none() && !ui.ctx().wants_keyboard_input() {
        let (zin, zout, fit) = ui.input_mut(|i| {
            let cmd = egui::Modifiers::COMMAND;
            (
                i.consume_key(cmd, Key::Plus) || i.consume_key(cmd, Key::Equals),
                i.consume_key(cmd, Key::Minus),
                i.consume_key(cmd, Key::Num0),
            )
        });
        if zin {
            view.zoom_req = Some((1.4, 1.0));
        }
        if zout {
            view.zoom_req = Some((1.0 / 1.4, 1.0));
        }
        if fit {
            view.fit_all = true;
        }
    }
    events
}

const MIN_PPB: f32 = 6.0;
const MAX_PPB: f32 = 600.0;
const MIN_ROW_H: f32 = 7.0;
const MAX_ROW_H: f32 = 40.0;

/// Zoom anchored at `at`: the beat and note under that point stay fixed.
fn zoom_view(view: &mut View, grid: Rect, at: Pos2, fx: f32, fy: f32) {
    if fx != 1.0 {
        let anchor = view.x0 + (at.x - grid.left()) / view.px_per_beat;
        view.px_per_beat = (view.px_per_beat * fx).clamp(MIN_PPB, MAX_PPB);
        view.x0 = anchor - (at.x - grid.left()) / view.px_per_beat;
    }
    if fy != 1.0 {
        let anchor = view.top_pitch - (at.y - grid.top()) / view.row_h;
        view.row_h = (view.row_h * fy).clamp(MIN_ROW_H, MAX_ROW_H);
        view.top_pitch = anchor + (at.y - grid.top()) / view.row_h;
        let rows = (grid.height() / view.row_h).max(1.0);
        view.top_pitch = view.top_pitch.clamp(MIN_PITCH + rows, MAX_PITCH);
    }
}

/// Floating zoom controls in the bottom-right corner of the grid:
/// "Fit all", vertical zoom (notes), and horizontal zoom (time), with painted icons.
fn zoom_controls(ui: &mut egui::Ui, view: &mut View, grid: Rect) {
    #[derive(Clone, Copy)]
    enum Z {
        Fit,
        V(f32),
        H(f32),
    }
    let items: [(Z, f32, &str); 5] = [
        (Z::Fit, 78.0, t!("Fit all notes in view (Cmd 0)", "Encuadrar todas las notas (Cmd 0)")),
        (Z::V(1.0 / 1.25), 40.0, t!("Zoom out vertically: show more notes (Option + scroll)", "Alejar en vertical: más notas a la vista (Opción + rueda)")),
        (Z::V(1.25), 40.0, t!("Zoom in vertically (Option + scroll)", "Acercar en vertical (Opción + rueda)")),
        (Z::H(1.0 / 1.4), 40.0, t!("Zoom out in time (Cmd −, Cmd + scroll)", "Alejar en el tiempo (Cmd −, Cmd + rueda)")),
        (Z::H(1.4), 40.0, t!("Zoom in on time (Cmd +, Cmd + scroll)", "Acercar en el tiempo (Cmd +, Cmd + rueda)")),
    ];
    let h = 26.0;
    let gap = 2.0;
    let total: f32 = items.iter().map(|i| i.1).sum::<f32>() + gap * 4.0 + 8.0 + 9.0;
    let bar = Rect::from_min_size(Pos2::new(grid.right() - total - 12.0, grid.bottom() - h - 20.0), Vec2::new(total, h + 8.0));
    let p = ui.painter().clone();
    p.rect_filled(bar, CornerRadius::same(10), t::PANEL.gamma_multiply(0.96));
    p.rect_stroke(bar, CornerRadius::same(10), Stroke::new(1.0_f32, t::BORDER), StrokeKind::Inside);
    let mut x = bar.left() + 4.0;
    for (k, (z, w, tip)) in items.into_iter().enumerate() {
        if k == 1 || k == 3 {
            // thin separator between groups
            p.line_segment([Pos2::new(x + 1.0, bar.top() + 8.0), Pos2::new(x + 1.0, bar.bottom() - 8.0)], Stroke::new(1.0_f32, t::BORDER));
            x += 4.5;
        }
        let r = Rect::from_min_size(Pos2::new(x, bar.top() + 4.0), Vec2::new(w, h));
        let resp = ui.interact(r, ui.id().with(("zoom", k)), Sense::click()).on_hover_text(tip);
        if resp.hovered() {
            p.rect_filled(r, CornerRadius::same(7), t::ACCENT.gamma_multiply(0.22));
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        let col = if resp.hovered() { Color32::WHITE } else { t::TEXT };
        let st = Stroke::new(1.5_f32, col);
        let c = r.center();
        match z {
            Z::Fit => {
                // four framing corners + label
                let b = Rect::from_center_size(Pos2::new(r.left() + 13.0, c.y), Vec2::splat(11.0));
                for (cx, cy, dx, dy) in [(b.left(), b.top(), 1.0, 1.0), (b.right(), b.top(), -1.0, 1.0), (b.left(), b.bottom(), 1.0, -1.0), (b.right(), b.bottom(), -1.0, -1.0)] {
                    p.line_segment([Pos2::new(cx, cy), Pos2::new(cx + 3.5 * dx, cy)], st);
                    p.line_segment([Pos2::new(cx, cy), Pos2::new(cx, cy + 3.5 * dy)], st);
                }
                p.text(Pos2::new(r.left() + 24.0, c.y), Align2::LEFT_CENTER, t!("Fit all", "Ver todo"), FontId::proportional(12.0), col);
            }
            Z::V(f) | Z::H(f) => {
                // axis (double arrow) on the left and +/- sign on the right
                let a = Pos2::new(r.left() + 13.0, c.y);
                let (u, v) = if matches!(z, Z::V(_)) { (Vec2::new(0.0, 6.5), Vec2::new(3.0, 0.0)) } else { (Vec2::new(6.5, 0.0), Vec2::new(0.0, 3.0)) };
                let dim = Stroke::new(1.3_f32, t::TEXT_DIM);
                p.line_segment([a - u, a + u], dim);
                for s in [1.0f32, -1.0] {
                    let tip = a + u * s;
                    p.line_segment([tip, tip - u * s * 0.45 + v], dim);
                    p.line_segment([tip, tip - u * s * 0.45 - v], dim);
                }
                let sc = Pos2::new(r.right() - 12.0, c.y);
                p.line_segment([sc - Vec2::new(4.5, 0.0), sc + Vec2::new(4.5, 0.0)], st);
                if f > 1.0 {
                    p.line_segment([sc - Vec2::new(0.0, 4.5), sc + Vec2::new(0.0, 4.5)], st);
                }
            }
        }
        if resp.clicked() {
            match z {
                Z::Fit => view.fit_all = true,
                Z::V(f) => view.zoom_req = Some((1.0, f)),
                Z::H(f) => view.zoom_req = Some((f, 1.0)),
            }
        }
        x += w + gap;
    }
}
