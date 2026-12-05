//! The typefaces, chosen per surface by the fonts research
//! (aidaemon-brand `reports/AIDaemon font system.md`, decision table), with
//! the text face changed for readability on 12-04:
//!
//! - **Web app, desktop and Android:** the app brings Atkinson Hyperlegible
//!   Next, a face drawn for legibility (Braille Institute): confusable
//!   characters are designed apart (a serifed capital I, a tailed l, open
//!   counters), so names like
//!   AIDaemon never read AlDaemon and "Il1" reads apart. One variable file
//!   (weights 400–700, Latin and Latin Extended, about 23 KB) and one real
//!   italic for Markdown emphasis (about 16 KB). Its x-height (0.496 em) is
//!   under Inter's, so the type scale (`theme::text`, `theme::fit`) is about
//!   a point larger than it was with Inter. Windows gets hinted static
//!   weights instead (ttfautohint), since unhinted outlines blur at
//!   96–160 ppi. Android's text still follows the user's text size: nsh
//!   multiplies every size by `font_scale()`.
//! - **iOS:** the system's sans (San Francisco).
//! - **Code and terminals:** JetBrains Mono NL (one weight, no ligatures,
//!   about 35 KB; `JetBrainsMono-OFL.txt`) in the browser, on Android,
//!   Windows and Linux, rather than the device's `monospace`: Android's
//!   Droid Sans Mono sat about 1.5 px under the line's baseline beside
//!   the text face, and system monospace faces may lack box drawing or block
//!   elements, so a terminal program's frames and logos came from fallback
//!   fonts of other widths and pushed the rest of their lines off the grid.
//!   The cut keeps Latin, box drawing, block elements, arrows, geometric
//!   shapes, technical and math symbols and dingbats (`❯`). Apple systems
//!   keep SF Mono.
//!
//! All SIL Open Font License (`assets/fonts/OFL.txt`); the files are made
//! by the brand repository's `app_fonts.py`.

#[cfg(not(any(target_os = "ios", target_os = "macos")))]
use nsh_core::prelude::*;

/// The web app, Linux and Android: the variable upright and the italic.
#[cfg(any(target_arch = "wasm32", target_os = "linux", target_os = "android"))]
const SANS: [&[u8]; 2] = [
    include_bytes!("../../assets/fonts/AtkinsonNext-Variable.woff2"),
    include_bytes!("../../assets/fonts/AtkinsonNext-Italic.woff2"),
];

/// Windows: hinted static weights, and the italic.
#[cfg(target_os = "windows")]
const SANS: [&[u8]; 5] = [
    include_bytes!("../../assets/fonts/AtkinsonNext-400-Hinted.ttf"),
    include_bytes!("../../assets/fonts/AtkinsonNext-500-Hinted.ttf"),
    include_bytes!("../../assets/fonts/AtkinsonNext-600-Hinted.ttf"),
    include_bytes!("../../assets/fonts/AtkinsonNext-700-Hinted.ttf"),
    include_bytes!("../../assets/fonts/AtkinsonNext-Italic.woff2"),
];

/// macOS: as on the other desktops; code stays in SF Mono.
#[cfg(target_os = "macos")]
const SANS: [&[u8]; 2] = [
    include_bytes!("../../assets/fonts/AtkinsonNext-Variable.woff2"),
    include_bytes!("../../assets/fonts/AtkinsonNext-Italic.woff2"),
];

#[cfg(not(any(target_os = "ios", target_os = "macos")))]
const MONO: &[u8] = include_bytes!("../../assets/fonts/JetBrainsMono-400Regular.woff2");

/// Registers the app's faces for this platform, then makes them the app's
/// sans and mono. Until then (a moment) text is in the system's.
pub fn load() {
    #[cfg(any(
        target_arch = "wasm32",
        target_os = "linux",
        target_os = "windows",
        target_os = "android"
    ))]
    spawn(async {
        let family = register(&SANS).await;
        let mono = register_font(MONO.to_vec()).await.ok();
        use_faces(family, mono);
    });
    #[cfg(target_os = "macos")]
    nsh_core::prelude::spawn(async {
        let family = register(&SANS).await;
        use_faces(family, None);
    });
}

/// Registers each face of one family; its name once any registered.
#[cfg(not(target_os = "ios"))]
async fn register(faces: &[&[u8]]) -> Option<String> {
    let mut family = None;
    for face in faces {
        if let Ok(name) = nsh_core::prelude::register_font(face.to_vec()).await {
            family = Some(name);
        }
    }
    family
}

#[cfg(not(target_os = "ios"))]
fn use_faces(sans: Option<String>, mono: Option<String>) {
    use nsh_core::prelude::*;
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
