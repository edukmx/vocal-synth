//! Tema oscuro de VocalSynth: superficies en capas, acento violeta y turquesa.

use nih_plug_egui::egui::{self, Color32, CornerRadius, FontId, Stroke, TextStyle, Vec2};

pub const BG: Color32 = Color32::from_rgb(0x12, 0x13, 0x17);
pub const PANEL: Color32 = Color32::from_rgb(0x19, 0x1a, 0x20);
pub const SURFACE: Color32 = Color32::from_rgb(0x22, 0x23, 0x2b);
pub const SURFACE_HI: Color32 = Color32::from_rgb(0x2c, 0x2d, 0x37);
pub const BORDER: Color32 = Color32::from_rgb(0x2f, 0x30, 0x3b);
pub const TEXT: Color32 = Color32::from_rgb(0xe8, 0xe8, 0xf0);
pub const TEXT_DIM: Color32 = Color32::from_rgb(0x8b, 0x8d, 0x9c);
pub const TEXT_FAINT: Color32 = Color32::from_rgb(0x5a, 0x5c, 0x6a);
pub const ACCENT: Color32 = Color32::from_rgb(0x8b, 0x6c, 0xff);
pub const ACCENT_HI: Color32 = Color32::from_rgb(0xa8, 0x90, 0xff);
pub const TEAL: Color32 = Color32::from_rgb(0x2e, 0xd3, 0xc0);
pub const DANGER: Color32 = Color32::from_rgb(0xff, 0x6b, 0x6b);
pub const OK: Color32 = Color32::from_rgb(0x4a, 0xde, 0x80);

// Piano roll
pub const ROW_WHITE: Color32 = Color32::from_rgb(0x1b, 0x1c, 0x22);
pub const ROW_BLACK: Color32 = Color32::from_rgb(0x16, 0x17, 0x1c);
pub const GRID_BEAT: Color32 = Color32::from_rgb(0x26, 0x27, 0x30);
pub const GRID_BAR: Color32 = Color32::from_rgb(0x3a, 0x3b, 0x48);
pub const NOTE: Color32 = Color32::from_rgb(0x7a, 0x5c, 0xf5);
pub const NOTE_ALT: Color32 = Color32::from_rgb(0x5a, 0x48, 0xc8);
pub const NOTE_SEL: Color32 = Color32::from_rgb(0xb4, 0x9c, 0xff);
pub const PLAYHEAD: Color32 = Color32::from_rgb(0x2e, 0xd3, 0xc0);

pub fn apply(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = PANEL;
    v.window_fill = SURFACE;
    v.extreme_bg_color = BG;
    v.faint_bg_color = SURFACE;
    v.override_text_color = Some(TEXT);
    v.selection.bg_fill = ACCENT.gamma_multiply(0.55);
    v.selection.stroke = Stroke::new(1.0, ACCENT_HI);
    v.window_stroke = Stroke::new(1.0, BORDER);
    v.window_corner_radius = CornerRadius::same(10);
    v.menu_corner_radius = CornerRadius::same(8);
    v.popup_shadow = egui::Shadow { offset: [0, 6], blur: 18, spread: 0, color: Color32::from_black_alpha(120) };
    let r = CornerRadius::same(7);
    for w in [&mut v.widgets.noninteractive, &mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open] {
        w.corner_radius = r;
    }
    v.widgets.noninteractive.bg_fill = PANEL;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_DIM);
    v.widgets.inactive.bg_fill = BG;
    v.widgets.inactive.weak_bg_fill = SURFACE;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.hovered.bg_fill = SURFACE_HI;
    v.widgets.hovered.weak_bg_fill = SURFACE_HI;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT.gamma_multiply(0.7));
    v.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.active.bg_fill = ACCENT;
    v.widgets.active.weak_bg_fill = ACCENT;
    v.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT_HI);
    v.widgets.active.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    v.widgets.open.weak_bg_fill = SURFACE_HI;
    v.slider_trailing_fill = true;
    ctx.set_visuals(v);

    ctx.style_mut(|s| {
        s.spacing.item_spacing = Vec2::new(8.0, 8.0);
        s.spacing.button_padding = Vec2::new(12.0, 6.0);
        s.spacing.interact_size.y = 28.0;
        s.spacing.combo_height = 320.0;
        s.text_styles.insert(TextStyle::Body, FontId::proportional(13.5));
        s.text_styles.insert(TextStyle::Button, FontId::proportional(13.5));
        s.text_styles.insert(TextStyle::Small, FontId::proportional(11.5));
        s.text_styles.insert(TextStyle::Heading, FontId::proportional(18.0));
        s.text_styles.insert(TextStyle::Monospace, FontId::monospace(13.0));
    });
}

/// Botón principal (relleno de acento).
pub fn primary(text: &str) -> egui::Button<'static> {
    egui::Button::new(egui::RichText::new(text.to_string()).strong().color(Color32::WHITE).size(14.0))
        .fill(ACCENT)
        .corner_radius(CornerRadius::same(8))
        .min_size(Vec2::new(0.0, 36.0))
}

/// Botón secundario discreto.
pub fn ghost(text: &str) -> egui::Button<'static> {
    egui::Button::new(egui::RichText::new(text.to_string()).color(TEXT_DIM)).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0, BORDER))
}

/// Cuerpo de una sección del panel: plano, sin caja, a todo el ancho.
pub fn card<R>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Frame::default()
        .inner_margin(egui::Margin { left: 2, right: 2, top: 2, bottom: 0 })
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner
}

/// Chip seleccionable (estilos).
pub fn chip(ui: &mut egui::Ui, selected: bool, text: &str) -> egui::Response {
    let (fill, stroke, color) = if selected {
        (ACCENT.gamma_multiply(0.25), Stroke::new(1.0, ACCENT), ACCENT_HI)
    } else {
        (Color32::TRANSPARENT, Stroke::new(1.0, BORDER), TEXT_DIM)
    };
    ui.add(
        egui::Button::new(egui::RichText::new(text).size(12.0).color(color))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(14))
            .min_size(Vec2::new(0.0, 24.0)),
    )
}

/// Iconos vectoriales de las secciones del panel lateral.
#[derive(Clone, Copy)]
pub enum Icon {
    Tracks,
    Mic,
    Sliders,
    Blend,
    Piano,
    Sparkle,
    Text,
    Power,
}

pub fn draw_icon(p: &egui::Painter, r: egui::Rect, icon: Icon, col: Color32) {
    use egui::{Pos2, Shape};
    let c = r.center();
    let s = r.width() * 0.5;
    let st = Stroke::new(1.5, col);
    let pt = |x: f32, y: f32| Pos2::new(c.x + x * s, c.y + y * s);
    let arc = |cx: f32, cy: f32, rad: f32, a0: f32, a1: f32| -> Vec<Pos2> {
        (0..=16).map(|i| {
            let a = a0 + (a1 - a0) * i as f32 / 16.0;
            pt(cx + rad * a.cos(), cy + rad * a.sin())
        }).collect()
    };
    match icon {
        Icon::Tracks => {
            // tres pistas apiladas, como carriles de un secuenciador
            for (i, w) in [0.9f32, 0.6, 0.75].iter().enumerate() {
                let y = -0.55 + i as f32 * 0.55;
                p.line_segment([pt(-0.8, y), pt(-0.8 + 1.6 * w, y)], Stroke::new(2.2, col));
            }
        }
        Icon::Mic => {
            let cap = egui::Rect::from_min_max(pt(-0.32, -0.85), pt(0.32, 0.2));
            p.rect_stroke(cap, CornerRadius::same(5), st, egui::StrokeKind::Middle);
            p.add(Shape::line(arc(0.0, -0.05, 0.6, 0.0, std::f32::consts::PI), st));
            p.line_segment([pt(0.0, 0.55), pt(0.0, 0.85)], st);
            p.line_segment([pt(-0.3, 0.85), pt(0.3, 0.85)], st);
        }
        Icon::Sliders => {
            for (i, k) in [-0.3f32, 0.35, -0.05].iter().enumerate() {
                let y = -0.6 + i as f32 * 0.6;
                p.line_segment([pt(-0.85, y), pt(0.85, y)], st);
                p.circle_filled(pt(*k, y), s * 0.2, col);
            }
        }
        Icon::Blend => {
            p.circle_stroke(pt(-0.28, 0.0), s * 0.55, st);
            p.circle_stroke(pt(0.28, 0.0), s * 0.55, st);
        }
        Icon::Piano => {
            let body = egui::Rect::from_min_max(pt(-0.85, -0.7), pt(0.85, 0.7));
            p.rect_stroke(body, CornerRadius::same(2), st, egui::StrokeKind::Middle);
            for x in [-0.28f32, 0.28] {
                p.line_segment([pt(x, -0.1), pt(x, 0.7)], st);
            }
            for x in [-0.28f32, 0.28] {
                p.rect_filled(egui::Rect::from_center_size(pt(x, -0.3), egui::vec2(s * 0.3, s * 0.8)), CornerRadius::ZERO, col);
            }
        }
        Icon::Sparkle => {
            let star = |cx: f32, cy: f32, k: f32| -> Vec<Pos2> {
                vec![pt(cx, cy - k), pt(cx + k * 0.28, cy - k * 0.28), pt(cx + k, cy), pt(cx + k * 0.28, cy + k * 0.28),
                     pt(cx, cy + k), pt(cx - k * 0.28, cy + k * 0.28), pt(cx - k, cy), pt(cx - k * 0.28, cy - k * 0.28)]
            };
            p.add(Shape::convex_polygon(star(-0.15, 0.12, 0.75), col, Stroke::NONE));
            p.add(Shape::convex_polygon(star(0.6, -0.6, 0.32), col, Stroke::NONE));
        }
        Icon::Text => {
            for (i, w) in [1.0f32, 0.75, 0.9, 0.5].iter().enumerate() {
                let y = -0.65 + i as f32 * 0.43;
                p.line_segment([pt(-0.8, y), pt(-0.8 + 1.6 * w, y)], st);
            }
        }
        Icon::Power => {
            p.add(Shape::line(arc(0.0, 0.1, 0.7, -1.1, std::f32::consts::PI + 1.1), st));
            p.line_segment([pt(0.0, -0.85), pt(0.0, 0.05)], st);
        }
    }
}

/// Cabecera de sección plegable: icono en un cuadro teñido, título, controles a la
/// derecha (`trailing`) y chevron. Devuelve si la sección está abierta.
pub fn section_header(
    ui: &mut egui::Ui,
    id: &str,
    icon: Icon,
    title: &str,
    default_open: bool,
    trailing: impl FnOnce(&mut egui::Ui),
) -> bool {
    let id = egui::Id::new(("side-section", id));
    let mut open = ui.data_mut(|d| *d.get_persisted_mut_or(id, default_open));
    ui.add_space(10.0);
    let row = ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        let (ir, _) = ui.allocate_exact_size(Vec2::splat(24.0), egui::Sense::hover());
        ui.painter().rect_filled(ir, CornerRadius::same(7), ACCENT.gamma_multiply(0.16));
        draw_icon(ui.painter(), ir.shrink(6.0), icon, ACCENT_HI);
        let lr = ui.label(egui::RichText::new(title).size(13.0).strong().color(TEXT)).rect;
        let left = ir.union(lr);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let (cr, cresp) = ui.allocate_exact_size(Vec2::splat(18.0), egui::Sense::click());
            let c = cr.center();
            let k = 3.5;
            let pts = if open {
                vec![egui::pos2(c.x - k, c.y - k * 0.5), egui::pos2(c.x, c.y + k * 0.5), egui::pos2(c.x + k, c.y - k * 0.5)]
            } else {
                vec![egui::pos2(c.x - k * 0.5, c.y - k), egui::pos2(c.x + k * 0.5, c.y), egui::pos2(c.x - k * 0.5, c.y + k)]
            };
            ui.painter().add(egui::Shape::line(pts, Stroke::new(1.5, if cresp.hovered() { TEXT } else { TEXT_FAINT })));
            if open {
                trailing(ui);
            }
            (left, cresp.clicked())
        })
        .inner
    });
    let (left, chevron_clicked) = row.inner;
    let hdr = ui.interact(left, id.with("hdr"), egui::Sense::click());
    if hdr.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if hdr.clicked() || chevron_clicked {
        open = !open;
        ui.data_mut(|d| d.insert_persisted(id, open));
    }
    ui.add_space(2.0);
    open
}

/// Línea divisoria fina entre secciones.
pub fn divider(ui: &mut egui::Ui) {
    ui.add_space(8.0);
    let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), egui::Sense::hover());
    ui.painter().rect_filled(r, CornerRadius::ZERO, BORDER);
}
