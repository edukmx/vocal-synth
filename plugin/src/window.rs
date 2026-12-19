//! Native window for the standalone app (macOS): resizable upward,
//! with a minimum size and maximize (green button or top-bar button), without full-screen spaces.
//!
//! baseview creates a fixed-size window and does not notify when it changes. Here we enable
//! resizing on the `NSWindow` and pass its actual size to the editor each frame
//! (`EguiState::set_requested_size`), which resizes the view and egui.

use nih_plug_egui::EguiState;

pub const MIN_W: f64 = 1320.0;
pub const MIN_H: f64 = 820.0;

#[cfg(target_os = "macos")]
mod mac {
    use cocoa::base::{id, nil};
    use cocoa::foundation::{NSRect, NSSize};
    use objc::{class, msg_send, sel, sel_impl};

    const RESIZABLE: usize = 1 << 3;
    /// NSWindowCollectionBehaviorFullScreenNone: the green button maximizes (zooms) instead of
    /// entering a full-screen space.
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

    /// Custom maximize (without `zoom:`): when resizing from the editor, AppKit loses
    /// the "user frame" and `zoom:` no longer knows how to restore. We save the previous frame.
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
                    // centered default size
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

/// Call once per frame (standalone app only).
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

/// Maximizes the window to the desktop (or restores it to its previous size).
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
