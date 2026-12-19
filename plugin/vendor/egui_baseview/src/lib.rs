mod renderer;
mod translate;
mod window;

pub use window::{EguiWindow, Queue};

/// VocalSynth: dentro de un DAW, las teclas que la interfaz no necesita (letras, números,
/// espacio sin modificadores, fuera de un campo de texto) se devuelven al host. Así el teclado
/// MIDI del ordenador y la barra espaciadora del DAW siguen funcionando aunque la ventana del
/// plugin tenga el foco. En la app independiente se queda en `false`.
pub static PASS_KEYS_TO_HOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// ¿Esta tecla va al host en vez de a la interfaz?
pub fn key_goes_to_host(key: &keyboard_types::Key, modifiers: egui::Modifiers, text_field_focused: bool) -> bool {
    !text_field_focused
        && !modifiers.command
        && !modifiers.ctrl
        && !modifiers.alt
        && matches!(key, keyboard_types::Key::Character(_))
}

#[cfg(test)]
mod tests {
    use super::*;
    use keyboard_types::Key;

    #[test]
    fn letras_y_espacio_van_al_host_salvo_escribiendo_o_con_cmd() {
        let none = egui::Modifiers::NONE;
        assert!(key_goes_to_host(&Key::Character("a".into()), none, false));
        assert!(key_goes_to_host(&Key::Character(" ".into()), none, false));
        assert!(key_goes_to_host(&Key::Character("A".into()), egui::Modifiers::SHIFT, false));
        assert!(!key_goes_to_host(&Key::Character("a".into()), none, true), "escribiendo letra");
        assert!(!key_goes_to_host(&Key::Character("z".into()), egui::Modifiers::COMMAND, false), "deshacer");
        assert!(!key_goes_to_host(&Key::Backspace, none, false), "borrar notas");
        assert!(!key_goes_to_host(&Key::ArrowLeft, none, false));
    }
}

pub use egui;
pub use renderer::GraphicsConfig;
