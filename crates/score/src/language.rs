//! The language a whole score is written in, named by its file extension.

use std::path::Path;

/// The language of a score's text. The host knows it from the score's file
/// extension: `.strudel` is Strudel, `.mini` is mini-notation, `.mondo` is
/// Mondo and `.tidal` is Tidal.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum Language {
    #[default]
    Strudel,
    /// The whole text is one mini-notation pattern of sounds, as if it were
    /// the argument of `s("...")`.
    Mini,
    /// The whole text is one Mondo program, as if it were the body of
    /// ``mondo`...` ``.
    Mondo,
    /// The whole text is one Tidal program, as if it were the body of
    /// ``tidal`...` ``.
    Tidal,
}

impl Language {
    /// Every language, in the order a host offers them.
    pub const ALL: [Self; 4] = [Self::Strudel, Self::Mondo, Self::Tidal, Self::Mini];

    /// The language of a score file, whatever the case of its extension,
    /// or `None` for a file with another extension.
    pub fn of_path(path: &Path) -> Option<Self> {
        let extension = path.extension()?.to_str()?;
        Self::ALL
            .into_iter()
            .find(|language| extension.eq_ignore_ascii_case(language.extension()))
    }

    /// The file extension of a score in this language, without the dot.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Strudel => "strudel",
            Self::Mini => "mini",
            Self::Mondo => "mondo",
            Self::Tidal => "tidal",
        }
    }

    /// The name a person reads.
    pub fn label(self) -> &'static str {
        match self {
            Self::Strudel => "Strudel",
            Self::Mini => "Mini",
            Self::Mondo => "Mondo",
            Self::Tidal => "Tidal",
        }
    }

    /// `source` as a Strudel score that plays the same, for a host with no
    /// file extension to say the language, such as strudel.cc.
    pub fn as_strudel(self, source: &str) -> String {
        match self {
            Self::Strudel => source.to_owned(),
            Self::Mini => format!("s(`\n{}\n`)", template_body(source)),
            Self::Mondo => format!("mondo`\n{}\n`", template_body(source)),
            Self::Tidal => format!("tidal`\n{}\n`", template_body(source)),
        }
    }
}

/// A language by the name of its extension: `strudel`, `mini`, `mondo` or
/// `tidal`.
impl std::str::FromStr for Language {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|language| language.extension() == name)
            .ok_or_else(|| {
                let names: Vec<_> = Self::ALL
                    .iter()
                    .map(|language| language.extension())
                    .collect();
                format!(
                    "unknown language {name:?}; expected one of {}",
                    names.join(", ")
                )
            })
    }
}

/// `source` escaped for the body of a JavaScript template literal.
fn template_body(source: &str) -> String {
    source.replace('`', "\\`").replace("${", "\\${")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_language_parses_from_its_extension() {
        assert_eq!("mini".parse(), Ok(Language::Mini));
        assert!("js".parse::<Language>().is_err());
    }

    #[test]
    fn a_mondo_or_tidal_score_exports_as_a_tagged_template() {
        assert_eq!(
            Language::Mondo.as_strudel("s [bd sd]"),
            "mondo`\ns [bd sd]\n`"
        );
        assert_eq!(
            Language::Tidal.as_strudel("d1 $ s \"bd\""),
            "tidal`\nd1 $ s \"bd\"\n`"
        );
    }

    #[test]
    fn a_score_file_is_named_by_its_extension_in_any_case() {
        assert_eq!(
            Language::of_path(Path::new("a/beat.mondo")),
            Some(Language::Mondo)
        );
        assert_eq!(
            Language::of_path(Path::new("Beat.STRUDEL")),
            Some(Language::Strudel)
        );
        assert_eq!(Language::of_path(Path::new("beat.js")), None);
    }
}
