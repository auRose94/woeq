//! Which tensors form a cross-layer trajectory: `group_layer_tensors` of the Python
//! package, name for name, so that an archive written here lists the same entries in the
//! same order.

use std::collections::{BTreeMap, BTreeSet};

/// The places a layer index is found in a tensor name, tried in this order.
const LAYER_PREFIXES: [&str; 7] = [
    "model.language_model.layers",
    "model.visual.blocks",
    "model.layers",
    "transformer.h",
    "gpt_neox.layers",
    "model.decoder.layers",
    "layers",
];

/// A name with one of these in it is an embedding or an output head.
const EMBEDDINGS: [&str; 9] = [
    "embed_tokens",
    "wte",
    "wpe",
    "embed_in",
    "tok_embeddings",
    "word_embeddings",
    "lm_head",
    "embed_out",
    "output.weight",
];

/// `(prefix, layer index, role)` of a layer tensor's name, or `None` for any other.
pub fn parse_layer_key(name: &str) -> Option<(&str, usize, &str)> {
    for prefix in LAYER_PREFIXES {
        let Some(after) = name
            .strip_prefix(prefix)
            .and_then(|rest| rest.strip_prefix('.'))
        else {
            continue;
        };
        let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
        if digits.is_empty() {
            continue;
        }
        let rest = after.strip_prefix(&digits)?.strip_prefix('.')?;
        if rest.is_empty() {
            continue;
        }
        return Some((prefix, digits.parse().ok()?, rest));
    }
    None
}

pub fn is_embedding_or_head(name: &str) -> bool {
    let lower = name.to_lowercase();
    EMBEDDINGS.iter().any(|part| lower.contains(part))
}

/// How a checkpoint's tensors divide: trajectory groups in the order the archive lists
/// them, then the tensors that stand alone, in name order.
pub struct Division {
    /// `(group name, [(layer index, tensor name)] in layer order)`.
    pub trajectories: Vec<(String, Vec<(usize, String)>)>,
    pub standalone: Vec<String>,
}

/// The tensors of one candidate group: `(layer index, tensor name)`, in layer order.
type Members = Vec<(usize, String)>;

pub fn group_layer_tensors(shapes: &BTreeMap<String, Vec<u64>>, min_dim: usize) -> Division {
    let mut candidates: BTreeMap<(String, Vec<u64>), Members> = BTreeMap::new();
    let mut role_shapes: BTreeMap<String, BTreeSet<Vec<u64>>> = BTreeMap::new();
    let mut standalone = Vec::new();
    for (name, shape) in shapes {
        match parse_layer_key(name) {
            Some((prefix, index, role)) if shape.len() >= min_dim => {
                let role = format!("{prefix}.*.{role}");
                role_shapes
                    .entry(role.clone())
                    .or_default()
                    .insert(shape.clone());
                candidates
                    .entry((role, shape.clone()))
                    .or_default()
                    .push((index, name.clone()));
            }
            _ => standalone.push(name.clone()),
        }
    }
    let mut trajectories = Vec::new();
    for ((role, shape), mut items) in candidates {
        items.sort_by_key(|(index, _)| *index);
        if items.len() >= 2 {
            // A role whose layers differ in shape gets the shape in its name.
            let name = if role_shapes[&role].len() > 1 {
                let tag = shape
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join("x");
                format!("{role}[{tag}]")
            } else {
                role
            };
            trajectories.push((name, items));
        } else {
            standalone.extend(items.into_iter().map(|(_, name)| name));
        }
    }
    standalone.sort();
    Division {
        trajectories,
        standalone,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shapes(names: &[(&str, &[u64])]) -> BTreeMap<String, Vec<u64>> {
        names
            .iter()
            .map(|(name, shape)| (name.to_string(), shape.to_vec()))
            .collect()
    }

    #[test]
    fn a_layer_key_is_split_in_prefix_index_and_role() {
        assert_eq!(
            parse_layer_key("model.layers.12.self_attn.q_proj.weight"),
            Some(("model.layers", 12, "self_attn.q_proj.weight"))
        );
        assert_eq!(
            parse_layer_key("model.language_model.layers.3.mlp.up_proj.weight"),
            Some(("model.language_model.layers", 3, "mlp.up_proj.weight"))
        );
        assert_eq!(parse_layer_key("model.layers..weight"), None);
        assert_eq!(parse_layer_key("model.layers.12."), None);
        assert_eq!(parse_layer_key("model.norm.weight"), None);
        assert_eq!(parse_layer_key("layers.x.self_attn.q_proj.weight"), None);
    }

    #[test]
    fn layers_group_by_role_and_shape_and_the_rest_stand_alone() {
        let division = group_layer_tensors(
            &shapes(&[
                ("model.layers.1.self_attn.q_proj.weight", &[8, 8]),
                ("model.layers.0.self_attn.q_proj.weight", &[8, 8]),
                ("model.layers.0.mlp.experts.0.up_proj.weight", &[8, 8]),
                ("model.layers.0.mlp.down_proj.weight", &[8, 16]),
                ("model.layers.1.mlp.down_proj.weight", &[8, 16]),
                ("model.layers.5.mlp.down_proj.weight", &[8, 8]),
                ("model.embed_tokens.weight", &[100, 8]),
                ("model.norm.weight", &[8]),
            ]),
            2,
        );
        let names: Vec<&str> = division
            .trajectories
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "model.layers.*.mlp.down_proj.weight[8x16]",
                "model.layers.*.self_attn.q_proj.weight",
            ]
        );
        assert_eq!(division.trajectories[0].1.len(), 2);
        assert_eq!(
            division.standalone,
            [
                "model.embed_tokens.weight",
                "model.layers.0.mlp.experts.0.up_proj.weight",
                "model.layers.5.mlp.down_proj.weight",
                "model.norm.weight",
            ]
        );
        assert!(is_embedding_or_head("model.embed_tokens.weight"));
        assert!(!is_embedding_or_head("model.layers.0.mlp.down_proj.weight"));
    }
}
