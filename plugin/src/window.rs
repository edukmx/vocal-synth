//! Ventana nativa de la app standalone (macOS): redimensionable hacia más grande,
//! con tamaño mínimo y maximizar (botón verde o el botón de la barra superior), sin pantalla completa.
//!
//! baseview crea la ventana con tamaño fijo y no avisa cuando cambia. Aquí se activa
//! el redimensionado en el `NSWindow` y en cada frame se pasa su tamaño real al editor
//! (`EguiState::set_requested_size`), que redimensiona la vista y egui.

use nih_plug_egui::EguiState;

pub const MIN_W: f64 = 1320.0;
pub const MIN_H: f64 = 820.0;

#[cfg(target_os = "macos")]
mod mac {
    use cocoa::base::{id, nil};
    use cocoa::foundation::{NSRect, NSSize};
    use objc::{class, msg_send, sel, sel_impl};

    const RESIZABLE: usize = 1 << 3;
    /// NSWindowCollectionBehaviorFullScreenNone: el botón verde maximiza (zoom) en vez de
    /// abrir un espacio a pantalla completa.
    const FULLSCREEN_NONE: usize = 1 << 9;
    const FULLSCREEN_PRIMARY: usize = 1 << 7;

    pub unsafe fn app_window() -> id {
        let app: id = msg_send![class!(NSApplication), sharedApplication];
        let win: id = msg_send![app, mainWindow];
        if win != nil {
            return win;
        }
        let wins: id = msg_send![app, windows];
        let n: usize = msg_send![wins, count];
        if n == 0 {
            return nil;
        }
        msg_send![wins, objectAtIndex: 0usize]
    }

    pub unsafe fn configure(win: id, min_w: f64, min_h: f64) {
        let mask: usize = msg_send![win, styleMask];
        let _: () = msg_send![win, setStyleMask: mask | RESIZABLE];
        let beh: usize = msg_send![win, collectionBehavior];
        let _: () = msg_send![win, setCollectionBehavior: (beh & !FULLSCREEN_PRIMARY) | FULLSCREEN_NONE];
        let _: () = msg_send![win, setContentMinSize: NSSize::new(min_w, min_h)];
    }

    pub unsafe fn content_size(win: id) -> (f64, f64) {
        let cv: id = msg_send![win, contentView];
        if cv == nil {
            return (0.0, 0.0);
        }
        let r: NSRect = msg_send![cv, frame];
        (r.size.width, r.size.height)
    }

    /// Maximizar propio (sin `zoom:`): al cambiar el tamaño desde el editor, AppKit pierde
    /// el "marco de usuario" y `zoom:` ya no sabe volver. Guardamos el marco anterior.
    pub unsafe fn toggle_maximize(win: id, saved: &mut Option<NSRect>) {
        let screen: id = msg_send![win, screen];
        if screen == nil {
            return;
        }
        let vis: NSRect = msg_send![screen, visibleFrame];
        let cur: NSRect = msg_send![win, frame];
        let maximized = (cur.size.width - vis.size.width).abs() < 4.0 && (cur.size.height - vis.size.height).abs() < 4.0;
        let target = if maximized {
            match saved.take() {
                Some(r) if (r.size.width - vis.size.width).abs() >= 4.0 => r,
                _ => {
                    // tamaño por defecto centrado
                    let w = super::MIN_W;
                    let h = super::MIN_H + (cur.size.height - content_size(win).1);
                    NSRect::new(
                        cocoa::foundation::NSPoint::new(vis.origin.x + (vis.size.width - w) / 2.0, vis.origin.y + (vis.size.height - h) / 2.0),
                        NSSize::new(w, h),
                    )
                }
            }
        } else {
            *saved = Some(cur);
            vis
        };
        let _: () = msg_send![win, setFrame: target display: cocoa::base::YES animate: cocoa::base::YES];
    }
}

/// Llamar una vez por frame (solo en la app standalone).
pub fn sync(state: &EguiState, configured: &mut bool) {
    #[cfg(target_os = "macos")]
    unsafe {
        let win = mac::app_window();
        if win == cocoa::base::nil {
            return;
        }
        if !*configured {
            mac::configure(win, MIN_W, MIN_H);
            *configured = true;
        }
        let (w, h) = mac::content_size(win);
        let (w, h) = (w.round().max(MIN_W) as u32, h.round().max(MIN_H) as u32);
        if w > 0 && h > 0 && state.size() != (w, h) {
            state.set_requested_size((w, h));
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (state, configured);
    }
}

/// Maximiza la ventana al escritorio (o la devuelve a su tamaño anterior).
pub fn toggle_maximize() {
    #[cfg(target_os = "macos")]
    unsafe {
        use std::sync::Mutex;
        static SAVED: Mutex<Option<(f64, f64, f64, f64)>> = Mutex::new(None);
        let win = mac::app_window();
        if win != cocoa::base::nil {
            let mut g = SAVED.lock().unwrap();
            let mut saved = g.map(|(x, y, w, h)| cocoa::foundation::NSRect::new(cocoa::foundation::NSPoint::new(x, y), cocoa::foundation::NSSize::new(w, h)));
            mac::toggle_maximize(win, &mut saved);
            *g = saved.map(|r| (r.origin.x, r.origin.y, r.size.width, r.size.height));
        }
    }
}
