//! Writing JSON the way Python's `json.dumps` writes it: no spaces, plain ASCII, floats
//! as `repr` prints them and integers as integers. The manifest of an archive is text,
//! and an archive written here is meant to hold the same text as the Python package's.

use serde_json::Value;

/// `json.dumps(value, separators=(",", ":"))`.
pub fn dumps(value: &Value) -> String {
    let mut out = String::new();
    write(value, &mut out);
    out
}

/// Where the text of `key`'s value starts inside `dumps(value)`, for patching it in place:
/// the byte just after the key, the colon and the opening quote.
pub fn value_offset(value: &Value, key: &str) -> Option<usize> {
    let text = dumps(value);
    let needle = format!("{}:", quote(key));
    let at = text.find(&needle)?;
    Some(at + needle.len() + 1)
}

fn write(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => write_number(number, out),
        Value::String(text) => out.push_str(&quote(text)),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&quote(key));
                out.push(':');
                write(item, out);
            }
            out.push('}');
        }
    }
}

fn write_number(number: &serde_json::Number, out: &mut String) {
    if number.is_i64() {
        out.push_str(&number.as_i64().unwrap_or_default().to_string());
    } else if number.is_u64() {
        out.push_str(&number.as_u64().unwrap_or_default().to_string());
    } else if let Some(float) = number.as_f64() {
        out.push_str(&repr(float));
    }
}

/// Whether Python's `bool()` says yes: everything but `None`, `False`, zero and empties.
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// A string as `json.dumps` writes it with `ensure_ascii`: every character beyond ASCII
/// is escaped, and so is every control character.
pub fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if (c as u32) < 0x80 => out.push(c),
            c if (c as u32) > 0xffff => {
                // Beyond the basic plane, as the pair of surrogates Python writes.
                let v = c as u32 - 0x10000;
                out.push_str(&format!(
                    "\\u{:04x}\\u{:04x}",
                    0xd800 + (v >> 10),
                    0xdc00 + (v & 0x3ff)
                ));
            }
            c => out.push_str(&format!("\\u{:04x}", c as u32)),
        }
    }
    out.push('"');
    out
}

/// `repr(value)` of a Python float: the shortest digits that read back as the same
/// float, a decimal point that is never dropped, and an exponent below 1e-4 and from
/// 1e16 on, with a sign and two digits.
pub fn repr(value: f64) -> String {
    if value.is_nan() {
        return "NaN".into();
    }
    if value.is_infinite() {
        return if value < 0.0 {
            "-Infinity".into()
        } else {
            "Infinity".into()
        };
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    // Rust's exponent form holds the shortest digits that round-trip.
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').expect("an exponent");
    let exponent: i32 = exponent.parse().expect("a signed exponent");
    let sign = if mantissa.starts_with('-') { "-" } else { "" };
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    // In `d.ddd x 10^e` the decimal point goes after `e + 1` digits.
    let point = exponent + 1;
    if point > 16 || point <= -4 {
        let mut out = String::from(sign);
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        if exponent < 0 {
            out.push('-');
        } else {
            out.push('+');
        }
        let size = exponent.unsigned_abs();
        if size < 10 {
            out.push('0');
        }
        out.push_str(&size.to_string());
        out
    } else if point <= 0 {
        format!("{sign}0.{}{digits}", "0".repeat((-point) as usize))
    } else {
        let point = point as usize;
        if digits.len() > point {
            format!("{sign}{}.{}", &digits[..point], &digits[point..])
        } else {
            format!("{sign}{digits}{}.0", "0".repeat(point - digits.len()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_print_as_python_prints_them() {
        let cases = [
            (0.25, "0.25"),
            (1.0, "1.0"),
            (0.01, "0.01"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (2.5e-7, "2.5e-07"),
            (100.5, "100.5"),
            (-0.5, "-0.5"),
            (0.1 + 0.2, "0.30000000000000004"),
            (f64::INFINITY, "Infinity"),
            (f64::NAN, "NaN"),
        ];
        for (value, text) in cases {
            assert_eq!(repr(value), text, "{value}");
        }
    }

    #[test]
    fn everything_prints_compact_and_escaped() {
        let value = serde_json::json!({
            "bits": 4,
            "ratio": 1.0,
            "names": ["a", "b"],
            "text": "é \"q\"\n😀 /",
            "none": null,
            "on": true,
            "model_config": {"tie_word_embeddings": false}
        });
        assert_eq!(
            dumps(&value),
            "{\"bits\":4,\"ratio\":1.0,\"names\":[\"a\",\"b\"],\"text\":\"\\u00e9 \\\"q\\\"\\n\\ud83d\\ude00 /\",\
             \"none\":null,\"on\":true,\"model_config\":{\"tie_word_embeddings\":false}}"
        );
        let back: Value = serde_json::from_str(&dumps(&value)).unwrap();
        assert_eq!(back, value);
    }

    #[test]
    fn a_value_can_be_found_for_patching() {
        let value = serde_json::json!({"sha256": "x", "other": "sha256: nope"});
        let at = value_offset(&value, "sha256").unwrap();
        // Just past the opening quote: where the hash's own characters go.
        assert!(dumps(&value)[at..].starts_with("x\""));
        assert_eq!(value_offset(&value, "missing"), None);
    }
}
