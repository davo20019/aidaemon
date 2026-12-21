//! Capability-floor checks for vision+tools computer-use loops.

use crate::settings::VisionConfig;
use aidaemon_providers::routing::ProviderKind;

/// The SDK carries typed tool-result images. All connected adapters encode
/// these, including Anthropic tool_result blocks and xAI input_image items.
/// The model and MIME settings still gate whether pixels can be delivered.
pub fn provider_supports_computer_use(kind: ProviderKind) -> bool {
    !matches!(kind, ProviderKind::None)
}

pub fn model_supports_computer_use_vision(model: &str, vision: &VisionConfig) -> bool {
    vision.mime_allowed("image/png") && vision.model_supports_vision(model)
}

pub fn model_meets_computer_use_floor(
    model: &str,
    vision: &VisionConfig,
    provider_kind: ProviderKind,
) -> bool {
    provider_supports_computer_use(provider_kind)
        && model_supports_computer_use_vision(model, vision)
}

/// Pick the first model in `chain` that meets the computer-use capability floor.
pub fn pick_capable_model(
    chain: &[String],
    vision: &VisionConfig,
    provider_kind: ProviderKind,
) -> Result<String, String> {
    if !provider_supports_computer_use(provider_kind) {
        return Err("No provider connected for computer use".into());
    }
    if !vision.enabled {
        return Err("Desktop images require [files] vision_enabled".to_string());
    }
    for model in chain {
        if model_meets_computer_use_floor(model, vision, provider_kind) {
            return Ok(model.clone());
        }
    }
    Err(format!(
        "No model in the configured chain can receive desktop images. \
         Chain tried: {}. Add a vision-capable model to default_model/fallback_models \
         or configure [files] vision_model_patterns.",
        chain.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::FilesConfig;

    fn vision() -> VisionConfig {
        VisionConfig::from_files(&FilesConfig {
            vision_enabled: true,
            ..FilesConfig::default()
        })
    }

    #[test]
    fn gpt4o_meets_floor_on_openai_compatible() {
        assert!(model_meets_computer_use_floor(
            "gpt-4o",
            &vision(),
            ProviderKind::OpenaiCompatible
        ));
    }

    #[test]
    fn google_genai_gemini_meets_floor() {
        // Live 2026-07-12: with gemini-3.5-flash as primary, computer_use
        // refused with "requires an OpenAI-compatible multimodal provider" and
        // the agent fell back to brittle AppleScript. The google_genai adapter
        // consumes the same OpenAI-style multimodal wire (image_url →
        // inlineData) and tool screenshots re-enter as user-role observations,
        // so the GUI loop's requirements are met.
        assert!(model_meets_computer_use_floor(
            "gemini-3.5-flash",
            &vision(),
            ProviderKind::GoogleGenai
        ));
        let picked = pick_capable_model(
            &["gemini-3.5-flash".to_string()],
            &vision(),
            ProviderKind::GoogleGenai,
        )
        .unwrap();
        assert_eq!(picked, "gemini-3.5-flash");
    }

    #[test]
    fn image_support_follows_the_sdk_capabilities() {
        let mut config = vision();
        config.model_patterns = vec!["example-vision".into()];
        for provider in [
            ProviderKind::Anthropic,
            ProviderKind::XaiNative,
            ProviderKind::OpenaiChatgpt,
            ProviderKind::GoogleGenai,
            ProviderKind::OpenaiCompatible,
        ] {
            assert!(model_meets_computer_use_floor(
                "example-vision",
                &config,
                provider
            ));
            assert!(!model_meets_computer_use_floor(
                "example-text",
                &config,
                provider
            ));
        }
        assert!(!provider_supports_computer_use(ProviderKind::None));
        config.mime_types.clear();
        assert!(!model_supports_computer_use_vision(
            "example-vision",
            &config
        ));
    }

    #[test]
    fn pick_first_capable_from_chain() {
        let chain = vec!["text-only-mini".to_string(), "gpt-4o-mini".to_string()];
        let picked = pick_capable_model(&chain, &vision(), ProviderKind::OpenaiCompatible).unwrap();
        assert_eq!(picked, "gpt-4o-mini");
    }
}
