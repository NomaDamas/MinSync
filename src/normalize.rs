use crate::config::NormalizeConfig;

pub fn normalize_text(text: &str, config: &NormalizeConfig) -> String {
    if !config.normalize_newlines
        && !config.strip_frontmatter
        && !config.strip_trailing_whitespace
        && !config.collapse_whitespace
    {
        return text.to_string();
    }

    let body = if config.strip_frontmatter {
        strip_yaml_frontmatter_slice(text)
    } else {
        text
    };

    if !config.normalize_newlines
        && !config.strip_trailing_whitespace
        && !config.collapse_whitespace
    {
        return body.to_string();
    }

    let mut out = String::with_capacity(body.len());
    let mut prev_was_space = false;
    let mut line_start = 0usize;
    let bytes = body.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if config.normalize_newlines && b == b'\r' {
            if config.strip_trailing_whitespace {
                trim_end_in_place(&mut out, line_start);
            }
            out.push('\n');
            line_start = out.len();
            prev_was_space = false;
            i += if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                2
            } else {
                1
            };
            continue;
        }
        if b == b'\n' {
            if config.strip_trailing_whitespace {
                if !config.normalize_newlines && out.ends_with('\r') {
                    out.pop();
                }
                trim_end_in_place(&mut out, line_start);
            }
            out.push('\n');
            line_start = out.len();
            prev_was_space = false;
            i += 1;
            continue;
        }
        if config.collapse_whitespace && (b == b' ' || b == b'\t') {
            if !prev_was_space {
                out.push(' ');
                prev_was_space = true;
            }
            i += 1;
            continue;
        }
        if b < 0x80 {
            out.push(b as char);
            prev_was_space = false;
            i += 1;
        } else {
            let ch = body[i..].chars().next().unwrap();
            out.push(ch);
            prev_was_space = false;
            i += ch.len_utf8();
        }
    }

    if config.strip_trailing_whitespace {
        if out.ends_with('\n') && !body.is_empty() {
            out.pop();
        } else {
            if !config.normalize_newlines && out.ends_with('\r') {
                out.pop();
            }
            trim_end_in_place(&mut out, line_start);
        }
    }

    out
}

fn trim_end_in_place(out: &mut String, line_start: usize) {
    let trimmed_len = out[line_start..].trim_end().len();
    out.truncate(line_start + trimmed_len);
}

fn strip_yaml_frontmatter_slice(text: &str) -> &str {
    let after_open = if let Some(rest) = text.strip_prefix("---\r\n") {
        rest
    } else if let Some(rest) = text.strip_prefix("---\n") {
        rest
    } else {
        return text;
    };

    let mut offset = 0usize;
    while offset <= after_open.len() {
        let rest = &after_open[offset..];
        let (line, next_offset) = match rest.find('\n') {
            Some(pos) => (&rest[..pos], offset + pos + 1),
            None => (rest, after_open.len()),
        };
        let line_no_cr = line.strip_suffix('\r').unwrap_or(line);
        if line_no_cr.starts_with("---") {
            let after_close = &after_open[next_offset..];
            if let Some(stripped) = after_close.strip_prefix("\r\n") {
                return stripped;
            }
            if let Some(stripped) = after_close.strip_prefix('\n') {
                return stripped;
            }
            return after_close;
        }
        if next_offset == offset || next_offset >= after_open.len() {
            break;
        }
        offset = next_offset;
    }

    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::NormalizeConfig;

    #[test]
    fn test_normalize_newlines() {
        let config = NormalizeConfig {
            normalize_newlines: true,
            strip_trailing_whitespace: false,
            collapse_whitespace: false,
            strip_frontmatter: false,
        };

        assert_eq!(
            normalize_text("hello\r\nworld\ragain", &config),
            "hello\nworld\nagain"
        );
    }

    #[test]
    fn test_strip_trailing_whitespace() {
        let config = NormalizeConfig {
            strip_trailing_whitespace: true,
            normalize_newlines: false,
            collapse_whitespace: false,
            strip_frontmatter: false,
        };

        assert_eq!(normalize_text("hello   \nworld  ", &config), "hello\nworld");
    }

    #[test]
    fn test_strip_frontmatter() {
        let config = NormalizeConfig {
            strip_frontmatter: true,
            normalize_newlines: true,
            strip_trailing_whitespace: false,
            collapse_whitespace: false,
        };

        assert_eq!(
            normalize_text("---\ntitle: x\n---\ncontent", &config),
            "content"
        );
    }

    #[test]
    fn test_collapse_whitespace() {
        let config = NormalizeConfig {
            collapse_whitespace: true,
            normalize_newlines: false,
            strip_trailing_whitespace: false,
            strip_frontmatter: false,
        };

        assert_eq!(normalize_text("hello   world", &config), "hello world");
    }

    #[test]
    fn test_normalize_defaults() {
        assert_eq!(
            normalize_text("hello  \r\nworld\t ", &NormalizeConfig::default()),
            "hello\nworld"
        );
    }

    #[test]
    fn test_normalize_no_ops() {
        let config = NormalizeConfig {
            strip_trailing_whitespace: false,
            normalize_newlines: false,
            collapse_whitespace: false,
            strip_frontmatter: false,
        };
        let text = "---\r\ntitle: x\r\n---\r\nhello   \tworld  ";

        assert_eq!(normalize_text(text, &config), text);
    }
}
