//! The typeface. Apple's devices and the desktop app draw with the
//! system's font (San Francisco), which reads best there. Elsewhere in a
//! browser the system's sans is whatever the device has (Roboto on
//! Android, Segoe on Windows): there the app brings Inter, so it reads
//! the same on every screen. Five weights, cut to Latin, about 115 KB
//! (`assets/fonts`, SIL Open Font License in `OFL.txt`).
//!
//! Code and terminals are in JetBrains Mono NL (one weight, no ligatures,
//! about 35 KB; `JetBrainsMono-OFL.txt`) rather than the device's
//! `monospace`, in the browser and in the Android app: Android's Droid
//! Sans Mono sat about 1.5 px under the line's baseline beside Inter, and
//! it has no box drawing or block elements, so a terminal program's
//! frames and logos came from fallback fonts of other widths and pushed
//! the rest of their lines off the grid. The cut keeps Latin, box drawing,
//! block elements, arrows, geometric shapes, technical and math symbols
//! and dingbats (`❯`).

#[cfg(any(target_arch = "wasm32", target_os = "android"))]
use nsh_core::prelude::*;

#[cfg(target_arch = "wasm32")]
const FACES: [&[u8]; 5] = [
    include_bytes!("../../assets/fonts/Inter-400Regular.woff2"),
    include_bytes!("../../assets/fonts/Inter-400Regular_Italic.woff2"),
    include_bytes!("../../assets/fonts/Inter-500Medium.woff2"),
    include_bytes!("../../assets/fonts/Inter-600SemiBold.woff2"),
    include_bytes!("../../assets/fonts/Inter-700Bold.woff2"),
];

#[cfg(any(target_arch = "wasm32", target_os = "android"))]
const MONO: &[u8] = include_bytes!("../../assets/fonts/JetBrainsMono-400Regular.woff2");

/// Brings Inter (and JetBrains Mono for code) where the system's font is
/// not Apple's: registers its faces, then makes it the app's sans and mono.
/// The Android app keeps the system's sans (Roboto) and takes the mono.
/// Until then (a moment) text is in the system's.
pub fn load() {
    #[cfg(target_arch = "wasm32")]
    if !crate::link::web::apple_device() {
        spawn(async {
            let mut family = None;
            for face in FACES {
                if let Ok(name) = register_font(face.to_vec()).await {
                    family = Some(name);
                }
            }
            let mono = register_font(MONO.to_vec()).await.ok();
            use_faces(family, mono);
        });
    }
    #[cfg(target_os = "android")]
    spawn(async {
        let mono = register_font(MONO.to_vec()).await.ok();
        use_faces(None, mono);
    });
}

#[cfg(any(target_arch = "wasm32", target_os = "android"))]
fn use_faces(sans: Option<String>, mono: Option<String>) {
    if sans.is_none() && mono.is_none() {
        return;
    }
    let mut tokens = (*tokens()).clone();
    if let Some(sans) = sans {
        tokens.set_font(nsh_core::element::FONT_SANS, sans);
    }
    if let Some(mono) = mono {
        tokens.set_font(nsh_core::element::FONT_MONO, mono);
    }
    set_tokens(tokens);
}

/// The app's monospaced family: the one it brought once registered (a
/// terminal's frames and blocks need its glyphs), else the system's.
/// Tracked: text that reads it is laid out again when the font arrives.
pub fn mono() -> nsh_core::prelude::SharedString {
    nsh_core::prelude::tokens()
        .font(nsh_core::element::FONT_MONO)
        .map(|f| nsh_core::prelude::SharedString::from(f.to_string()))
        .unwrap_or_else(|| nsh_core::prelude::SharedString::from(super::theme::MONO))
}
