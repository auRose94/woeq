//! A Qwen2 model run from its archive through [Matmul]: the weight products on the device,
//! and around them, on this thread in float32, the norm, the rotary position, the attention
//! over the cache and the gated unit. One token at a time; there is no prefill here.

use crate::container::Archive;
use crate::decode::{DecodeOptions, decode_named};
use crate::dtype::OutDtype;
use crate::error::{Error, Result};
use crate::hip::Matmul;
use crate::nn;
use crate::pages::{PageSet, PageTensor};

/// The set with each layer's tensors together, the attention's and then the feed-forward
/// block's, and what belongs to no layer first: given to [Matmul::new] before the model, what
/// a block reads back then lies end to end where the kernels wrote it. The order within a
/// block stays the archive's.
pub fn ordered(mut set: PageSet) -> PageSet {
    fn key(tensor: &PageTensor) -> (usize, u8) {
        let layer = tensor
            .name
            .split(".layers.")
            .nth(1)
            .and_then(|rest| rest.split('.').next())
            .and_then(|layer| layer.parse::<usize>().ok());
        match layer {
            None => (0, 0),
            Some(layer) => (layer + 1, u8::from(!tensor.name.contains(".self_attn."))),
        }
    }
    set.tensors.sort_by_key(key);
    set
}

/// The outputs of `tensors` as they lie end to end: the value the first of them starts at,
/// and the values from there past the last.
fn span<'a>(matmul: &'a Matmul<'_>, tensors: &[u32]) -> (usize, &'a [f32]) {
    let first = tensors
        .iter()
        .map(|&t| matmul.output_offset(t as usize))
        .min()
        .unwrap();
    let end = tensors
        .iter()
        .map(|&t| matmul.output_offset(t as usize) + matmul.tensors()[t as usize].rows() as usize)
        .max()
        .unwrap();
    (first, matmul.outputs(first, end - first))
}

/// One decoder layer's tensors by their place in the set, and its small ones in memory.
struct Layer {
    q: u32,
    k: u32,
    v: u32,
    o: u32,
    gate: u32,
    up: u32,
    down: u32,
    /// The norm before the attention and the one before the feed-forward block, and the
    /// biases of the query, the key and the value.
    attention_norm: Vec<f32>,
    feed_forward_norm: Vec<f32>,
    q_bias: Vec<f32>,
    k_bias: Vec<f32>,
    v_bias: Vec<f32>,
}

/// A Qwen2 decoder, read from an archive.
pub struct Qwen2 {
    head_dim: usize,
    kv_heads: usize,
    vocab: usize,
    eps: f32,
    theta: f64,
    embedding: u32,
    /// The output head, the embedding itself when the model ties them.
    head: u32,
    final_norm: Vec<f32>,
    layers: Vec<Layer>,
    /// The keys and the values of every position so far, a layer's as `[position, head, dim]`.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    positions: usize,
    // What a token passes through, kept from one token to the next.
    x: Vec<f32>,
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attended: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    active: Vec<f32>,
}

impl Qwen2 {
    /// The model an archive of a Qwen2 checkpoint holds, with room for `capacity` positions.
    /// Give the products the set through [ordered] first.
    pub fn new(archive: &Archive, set: &PageSet, capacity: usize) -> Result<Qwen2> {
        let config = &archive.manifest().model_config;
        let text = |key: &str| -> Result<&str> {
            config[key]
                .as_str()
                .ok_or_else(|| Error::Format(format!("the archive's config has no {key}")))
        };
        if text("model_type")? != "qwen2" {
            return Err(Error::Unsupported(format!(
                "{}: this runner reads Qwen2 models",
                text("model_type")?
            )));
        }
        let number = |key: &str| -> Result<usize> {
            config[key]
                .as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| Error::Format(format!("the archive's config has no {key}")))
        };
        let (heads, kv_heads, count) = (
            number("num_attention_heads")?,
            number("num_key_value_heads")?,
            number("num_hidden_layers")?,
        );
        let head_dim = number("hidden_size")? / heads;
        let (hidden, intermediate) = (head_dim * heads, number("intermediate_size")?);
        let small = |name: &str| -> Result<Vec<f32>> {
            decode_named(archive, name, &DecodeOptions::new(OutDtype::Float32))
                .map(|tensor| tensor.into_f32_vec())
        };
        let weight = |name: &str| -> Result<u32> {
            set.tensor(name)
                .map(|index| index as u32)
                .ok_or_else(|| Error::Format(format!("the archive has no page tensor {name}")))
        };
        let layers = (0..count)
            .map(|i| {
                let base = format!("model.layers.{i}");
                Ok(Layer {
                    q: weight(&format!("{base}.self_attn.q_proj.weight"))?,
                    k: weight(&format!("{base}.self_attn.k_proj.weight"))?,
                    v: weight(&format!("{base}.self_attn.v_proj.weight"))?,
                    o: weight(&format!("{base}.self_attn.o_proj.weight"))?,
                    gate: weight(&format!("{base}.mlp.gate_proj.weight"))?,
                    up: weight(&format!("{base}.mlp.up_proj.weight"))?,
                    down: weight(&format!("{base}.mlp.down_proj.weight"))?,
                    attention_norm: small(&format!("{base}.input_layernorm.weight"))?,
                    feed_forward_norm: small(&format!("{base}.post_attention_layernorm.weight"))?,
                    q_bias: small(&format!("{base}.self_attn.q_proj.bias"))?,
                    k_bias: small(&format!("{base}.self_attn.k_proj.bias"))?,
                    v_bias: small(&format!("{base}.self_attn.v_proj.bias"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let embedding = weight("model.embed_tokens.weight")?;
        let head = set
            .tensor("lm_head.weight")
            .map_or(embedding, |index| index as u32);
        let cache = capacity * kv_heads * head_dim;
        let zero = |len: usize| vec![0.0; len];
        Ok(Qwen2 {
            head_dim,
            kv_heads,
            vocab: number("vocab_size")?,
            eps: config["rms_norm_eps"]
                .as_f64()
                .ok_or_else(|| Error::Format("the archive's config has no rms_norm_eps".into()))?
                as f32,
            theta: config["rope_theta"]
                .as_f64()
                .ok_or_else(|| Error::Format("the archive's config has no rope_theta".into()))?,
            embedding,
            head,
            final_norm: small("model.norm.weight")?,
            layers,
            keys: (0..count).map(|_| zero(cache)).collect(),
            values: (0..count).map(|_| zero(cache)).collect(),
            positions: 0,
            x: zero(hidden),
            normed: zero(hidden),
            q: zero(hidden),
            k: zero(kv_heads * head_dim),
            v: zero(kv_heads * head_dim),
            attended: zero(hidden),
            gate: zero(intermediate),
            up: zero(intermediate),
            active: zero(intermediate),
        })
    }

    /// The positions read so far.
    pub fn positions(&self) -> usize {
        self.positions
    }

    /// The logits for what follows `token`, appended at the next position. The products are
    /// the CPU decoder's bits, in float32.
    pub fn forward(&mut self, matmul: &mut Matmul, token: u32) -> Result<Vec<f32>> {
        let (dim, kv) = (self.head_dim, self.kv_heads);
        let pos = self.positions;
        let cached = kv * dim;
        if pos * cached == self.keys[0].len() {
            return Err(Error::Unsupported(
                "the cache is full: make the model with more room".into(),
            ));
        }
        if token as usize >= self.vocab {
            return Err(Error::Unsupported(format!(
                "{token} is not a token of a vocabulary of {}",
                self.vocab
            )));
        }
        let x = matmul.rows(self.embedding as usize, token as u64, 1, OutDtype::Float32)?;
        self.x.copy_from_slice(&x);
        let scale = 1.0 / (dim as f32).sqrt();
        let (cos, sin) = nn::rotary(dim, pos, self.theta);
        let (hidden, gate_len, up_len) = (self.q.len(), self.gate.len(), self.up.len());
        for (li, layer) in self.layers.iter().enumerate() {
            let [q_at, k_at, v_at, gate_at, up_at] =
                [layer.q, layer.k, layer.v, layer.gate, layer.up]
                    .map(|t| matmul.output_offset(t as usize));

            // The attention: this position's query, key and value, each with its bias, the
            // two first turned to their place.
            nn::rms_norm(&mut self.normed, &self.x, &layer.attention_norm, self.eps);
            for tensor in [layer.q, layer.k, layer.v] {
                matmul.set_input(tensor as usize, &self.normed);
            }
            matmul.multiply(&[layer.q, layer.k, layer.v], OutDtype::Float32)?;
            let (first, values) = span(matmul, &[layer.q, layer.k, layer.v, layer.o]);
            self.q.copy_from_slice(&values[q_at - first..][..hidden]);
            self.k.copy_from_slice(&values[k_at - first..][..cached]);
            self.v.copy_from_slice(&values[v_at - first..][..cached]);
            for (values, bias) in [
                (&mut self.q, &layer.q_bias),
                (&mut self.k, &layer.k_bias),
                (&mut self.v, &layer.v_bias),
            ] {
                for (value, &b) in values.iter_mut().zip(bias) {
                    *value += b;
                }
            }
            nn::rotate(&mut self.q, dim, &cos, &sin);
            nn::rotate(&mut self.k, dim, &cos, &sin);
            let end = (pos + 1) * cached;
            self.keys[li][pos * cached..end].copy_from_slice(&self.k);
            self.values[li][pos * cached..end].copy_from_slice(&self.v);
            nn::attend(
                &mut self.attended,
                &self.q,
                &self.keys[li][..end],
                &self.values[li][..end],
                kv,
                dim,
                scale,
            );
            Self::block(matmul, layer.o, &self.attended, &mut self.x)?;

            // The feed-forward block: the gate and the input of its gated unit, then down.
            nn::rms_norm(
                &mut self.normed,
                &self.x,
                &layer.feed_forward_norm,
                self.eps,
            );
            for tensor in [layer.gate, layer.up] {
                matmul.set_input(tensor as usize, &self.normed);
            }
            matmul.multiply(&[layer.gate, layer.up], OutDtype::Float32)?;
            let (first, values) = span(matmul, &[layer.gate, layer.up]);
            self.gate
                .copy_from_slice(&values[gate_at - first..][..gate_len]);
            self.up.copy_from_slice(&values[up_at - first..][..up_len]);
            nn::gated(&mut self.active, &self.gate, &self.up);
            Self::block(matmul, layer.down, &self.active, &mut self.x)?;
        }
        self.positions += 1;
        nn::rms_norm(&mut self.normed, &self.x, &self.final_norm, self.eps);
        matmul.set_input(self.head as usize, &self.normed);
        matmul.multiply(&[self.head], OutDtype::Float32)?;
        Ok(matmul.output(self.head as usize).to_vec())
    }

    /// One block: its product with `input`, added to what the layer carries in `x`.
    fn block(matmul: &mut Matmul, tensor: u32, input: &[f32], x: &mut [f32]) -> Result<()> {
        matmul.set_input(tensor as usize, input);
        matmul.multiply(&[tensor], OutDtype::Float32)?;
        for (value, &p) in x.iter_mut().zip(matmul.output(tensor as usize)) {
            *value += p;
        }
        Ok(())
    }
}
