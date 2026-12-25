// SPDX-License-Identifier: Apache-2.0
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AppLocale {
    En,
    ZhTw,
    ZhCn,
    Ja,
    Ko,
}

impl AppLocale {
    pub fn detect_adaptive(config_override: &str, steam_lang: Option<&str>) -> Self {
        let trimmed = config_override.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
            return Self::from_tag(trimmed);
        }
        if let Some(s_lang) = steam_lang {
            match s_lang.trim().to_ascii_lowercase().as_str() {
                "tchinese" => return Self::ZhTw,
                "schinese" => return Self::ZhCn,
                "japanese" => return Self::Ja,
                "koreana"  => return Self::Ko,
                "english"  => return Self::En,
                _ => {}
            }
        }
        let sys_lang = std::env::var("LC_ALL")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| std::env::var("LC_MESSAGES").ok().filter(|s| !s.is_empty()))
            .or_else(|| std::env::var("LANG").ok().filter(|s| !s.is_empty()))
            .unwrap_or_else(|| "en".to_string());
        Self::from_tag(&sys_lang)
    }

    pub fn from_tag(tag: &str) -> Self {
        let lower = tag.trim().to_ascii_lowercase();
        if lower.starts_with("zh-tw")
            || lower.starts_with("zh_tw")
            || lower.starts_with("zh-hk")
            || lower.starts_with("zh_hk")
            || lower.starts_with("zh-mo")
            || lower.starts_with("zh_mo")
            || lower.starts_with("zh-hant")
        {
            Self::ZhTw
        } else if lower.starts_with("zh") {
            Self::ZhCn
        } else if lower.starts_with("ja") {
            Self::Ja
        } else if lower.starts_with("ko") {
            Self::Ko
        } else {
            Self::En
        }
    }

    pub fn as_bcp47_str(&self) -> &'static str {
        match self {
            Self::En   => "en",
            Self::ZhTw => "zh-TW",
            Self::ZhCn => "zh-CN",
            Self::Ja   => "ja",
            Self::Ko   => "ko",
        }
    }

    pub fn as_bcp47_bytes(&self) -> [u8; 8] {
        match self {
            Self::En   => *b"en\0\0\0\0\0\0",
            Self::ZhTw => *b"zh-TW\0\0\0",
            Self::ZhCn => *b"zh-CN\0\0\0",
            Self::Ja   => *b"ja\0\0\0\0\0\0",
            Self::Ko   => *b"ko\0\0\0\0\0\0",
        }
    }
}
