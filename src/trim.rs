//! Rewrites the model, in memory, so its last layer computes only the first token.
//!
//! bge-m3's vector is the last layer's output for the first token (CLS). The other tokens' outputs of that layer are
//! computed and thrown away. Every earlier layer is untouched and the last layer still reads every token (keys and values);
//! only its query, its feed-forward part and its normalisations run for one token instead of all of them. That is most of
//! one layer in 24.
//!
//! The weights are the ones in the file. The vector differs very slightly from the untrimmed model's (cosine about 0.9995):
//! the int8 model picks its quantisation range from the values it sees, and in the last layer it now sees one token's.
//!
//! The file is ONNX (protocol buffers). Only the few records that change are decoded; the rest is copied as it is.

use std::ops::Range;

const NODE: u64 = 1; // GraphProto.node
const INITIALIZER: u64 = 5; // GraphProto.initializer
const OUTPUT: u64 = 12; // GraphProto.output
const VALUE_INFO: u64 = 13; // GraphProto.value_info
const GRAPH: u64 = 7; // ModelProto.graph
const NODE_INPUT: u64 = 1;
const NODE_NAME: u64 = 3;

const STARTS: &str = "omni_cls_starts";
const ENDS: &str = "omni_cls_ends";
const AXES: &str = "omni_cls_axes";

/// One field of a message: its number, the whole record (tag included) and its payload.
struct Field {
    number: u64,
    wire: u8,
    whole: Range<usize>,
    payload: Range<usize>,
}

fn varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *buf.get(*pos)?;
        *pos += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(value);
        }
    }
    None
}

/// The fields of the message in `buf[range]`, or `None` if it is not a well-formed message.
fn fields(buf: &[u8], range: Range<usize>) -> Option<Vec<Field>> {
    let mut out = Vec::new();
    let mut pos = range.start;
    while pos < range.end {
        let start = pos;
        let tag = varint(buf, &mut pos)?;
        let wire = (tag & 7) as u8;
        let payload = match wire {
            0 => {
                let from = pos;
                varint(buf, &mut pos)?;
                from..pos
            }
            1 => {
                pos = pos.checked_add(8)?;
                pos - 8..pos
            }
            2 => {
                let len = usize::try_from(varint(buf, &mut pos)?).ok()?;
                let from = pos;
                pos = pos.checked_add(len)?;
                from..pos
            }
            5 => {
                pos = pos.checked_add(4)?;
                pos - 4..pos
            }
            _ => return None,
        };
        if pos > range.end {
            return None;
        }
        out.push(Field { number: tag >> 3, wire, whole: start..pos, payload });
    }
    Some(out)
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8 & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn put_bytes(out: &mut Vec<u8>, field: u64, bytes: &[u8]) {
    put_varint(out, (field << 3) | 2);
    put_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn put_number(out: &mut Vec<u8>, field: u64, v: u64) {
    put_varint(out, field << 3);
    put_varint(out, v);
}

/// A `Slice` node: `output = input[:, 0:1, :]`.
fn slice_node(name: &str, input: &str, output: &str) -> Vec<u8> {
    let mut n = Vec::new();
    for i in [input, STARTS, ENDS, AXES] {
        put_bytes(&mut n, 1, i.as_bytes());
    }
    put_bytes(&mut n, 2, output.as_bytes());
    put_bytes(&mut n, 3, name.as_bytes());
    put_bytes(&mut n, 4, b"Slice");
    n
}

/// A one-element int64 tensor.
fn int64_tensor(name: &str, value: i64) -> Vec<u8> {
    let mut t = Vec::new();
    put_number(&mut t, 1, 1); // dims: [1]
    put_number(&mut t, 2, 7); // data_type: INT64
    put_bytes(&mut t, 8, name.as_bytes());
    put_bytes(&mut t, 9, &value.to_le_bytes()); // raw_data
    t
}

/// The declaration of the output: `[batch_size, 1, dimension]` floats.
fn output_info(name: &str, dimension: usize) -> Vec<u8> {
    let mut batch = Vec::new();
    put_bytes(&mut batch, 2, b"batch_size");
    let mut one = Vec::new();
    put_number(&mut one, 1, 1);
    let mut width = Vec::new();
    put_number(&mut width, 1, dimension as u64);
    let mut shape = Vec::new();
    for d in [&batch, &one, &width] {
        put_bytes(&mut shape, 1, d);
    }
    let mut tensor = Vec::new();
    put_number(&mut tensor, 1, 1); // elem_type: FLOAT
    put_bytes(&mut tensor, 2, &shape);
    let mut ty = Vec::new();
    put_bytes(&mut ty, 1, &tensor);
    let mut info = Vec::new();
    put_bytes(&mut info, 1, name.as_bytes());
    put_bytes(&mut info, 2, &ty);
    info
}

fn text(buf: &[u8], range: Range<usize>) -> &str {
    std::str::from_utf8(&buf[range]).unwrap_or("")
}

/// The node in `buf[range]` with its input `from` replaced by `to`. `None` unless exactly one input was `from`.
fn rewire(buf: &[u8], range: Range<usize>, from: &str, to: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(range.len() + to.len());
    let mut replaced = 0;
    for f in fields(buf, range)? {
        if f.number == NODE_INPUT && f.wire == 2 && text(buf, f.payload.clone()) == from {
            put_bytes(&mut out, NODE_INPUT, to.as_bytes());
            replaced += 1;
        } else {
            out.extend_from_slice(&buf[f.whole]);
        }
    }
    (replaced == 1).then_some(out)
}

/// A piece of the new graph: bytes copied from the old one, or new bytes.
enum Piece {
    Old(Range<usize>),
    New(Vec<u8>),
}

/// The model with its last layer (`layers` in all) computing the first token only. The output `last_hidden_state` then has
/// shape `[batch, 1, dimension]`. An error means the file is not laid out as expected; the caller can run it unchanged.
pub fn trim_last_layer(model: &[u8], layers: usize, dimension: usize) -> Result<Vec<u8>, String> {
    if layers < 2 {
        return Err("the model has fewer than two layers".into());
    }
    let (last, before) = (layers - 1, layers - 2);
    // what the last layer reads: the layer before's output, as floats and quantised
    let hidden = format!("/encoder/layer.{before}/output/LayerNorm/Add_1_output_0");
    let hidden_q = format!("{hidden}_quantized");
    let (hidden_cls, hidden_q_cls) = (format!("{hidden}_omni_cls"), format!("{hidden_q}_omni_cls"));
    let query = format!("/encoder/layer.{last}/attention/self/query/MatMul_quant");
    let residual = format!("/encoder/layer.{last}/attention/output/Add");

    let top = fields(model, 0..model.len()).ok_or("the model file is not a valid ONNX file")?;
    let mut graphs = top.iter().filter(|f| f.number == GRAPH && f.wire == 2);
    let graph = graphs.next().ok_or("the model file has no graph")?;
    if graphs.next().is_some() {
        return Err("the model file has more than one graph".into());
    }

    let mut pieces: Vec<Piece> = Vec::new();
    let mut copy_from = graph.payload.start;
    let (mut did_query, mut did_residual, mut did_output) = (false, false, false);
    for f in fields(model, graph.payload.clone()).ok_or("the model's graph is not valid")? {
        let replacement: Option<Vec<Vec<u8>>> = match (f.number, f.wire) {
            (NODE, 2) => {
                let node = fields(model, f.payload.clone()).ok_or("a node of the model is not valid")?;
                let name = node.iter().find(|x| x.number == NODE_NAME && x.wire == 2).map(|x| text(model, x.payload.clone())).unwrap_or("");
                if name == query {
                    did_query = true;
                    let rewired = rewire(model, f.payload.clone(), &hidden_q, &hidden_q_cls).ok_or("the last layer's query does not read the layer before")?;
                    Some(vec![slice_node("omni_cls_slice_quantized", &hidden_q, &hidden_q_cls), slice_node("omni_cls_slice", &hidden, &hidden_cls), rewired])
                } else if name == residual {
                    did_residual = true;
                    Some(vec![rewire(model, f.payload.clone(), &hidden, &hidden_cls).ok_or("the last layer's residual does not read the layer before")?])
                } else {
                    None
                }
            }
            (OUTPUT, 2) => {
                let info = fields(model, f.payload.clone()).ok_or("the model's output declaration is not valid")?;
                if info.iter().any(|x| x.number == 1 && x.wire == 2 && text(model, x.payload.clone()) == "last_hidden_state") {
                    did_output = true;
                    let mut record = Vec::new();
                    put_bytes(&mut record, OUTPUT, &output_info("last_hidden_state", dimension));
                    pieces.push(Piece::Old(copy_from..f.whole.start));
                    pieces.push(Piece::New(record));
                    copy_from = f.whole.end;
                }
                None
            }
            // shapes recorded for intermediate values: they describe the untrimmed model, and the runtime works them out itself
            (VALUE_INFO, 2) => Some(Vec::new()),
            _ => None,
        };
        if let Some(nodes) = replacement {
            pieces.push(Piece::Old(copy_from..f.whole.start));
            for n in nodes {
                let mut record = Vec::with_capacity(n.len() + 8);
                put_bytes(&mut record, NODE, &n);
                pieces.push(Piece::New(record));
            }
            copy_from = f.whole.end;
        }
    }
    if !(did_query && did_residual && did_output) {
        return Err(format!("the model is not laid out as expected (query {did_query}, residual {did_residual}, output {did_output})"));
    }
    pieces.push(Piece::Old(copy_from..graph.payload.end));
    for (name, value) in [(STARTS, 0), (ENDS, 1), (AXES, 1)] {
        let mut record = Vec::new();
        put_bytes(&mut record, INITIALIZER, &int64_tensor(name, value));
        pieces.push(Piece::New(record));
    }

    let graph_len: usize = pieces.iter().map(|p| match p {
        Piece::Old(r) => r.len(),
        Piece::New(b) => b.len(),
    }).sum();
    let mut out = Vec::with_capacity(model.len() + 4096);
    out.extend_from_slice(&model[..graph.whole.start]);
    put_varint(&mut out, (GRAPH << 3) | 2);
    put_varint(&mut out, graph_len as u64);
    for p in pieces {
        match p {
            Piece::Old(r) => out.extend_from_slice(&model[r]),
            Piece::New(b) => out.extend_from_slice(&b),
        }
    }
    out.extend_from_slice(&model[graph.whole.end..]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(name: &str, inputs: &[&str]) -> Vec<u8> {
        let mut n = Vec::new();
        for i in inputs {
            put_bytes(&mut n, 1, i.as_bytes());
        }
        put_bytes(&mut n, 3, name.as_bytes());
        n
    }

    fn model(nodes: &[Vec<u8>], with_output: bool) -> Vec<u8> {
        let mut g = Vec::new();
        for n in nodes {
            put_bytes(&mut g, NODE, n);
        }
        put_bytes(&mut g, VALUE_INFO, b"stale shape");
        if with_output {
            let mut info = Vec::new();
            put_bytes(&mut info, 1, b"last_hidden_state");
            put_bytes(&mut g, OUTPUT, &info);
        }
        let mut m = Vec::new();
        put_number(&mut m, 1, 7); // ir_version
        put_bytes(&mut m, GRAPH, &g);
        put_bytes(&mut m, 8, b"opset");
        m
    }

    fn names_and_inputs(m: &[u8]) -> Vec<(String, Vec<String>)> {
        let top = fields(m, 0..m.len()).unwrap();
        let g = top.iter().find(|f| f.number == GRAPH).unwrap();
        fields(m, g.payload.clone())
            .unwrap()
            .iter()
            .filter(|f| f.number == NODE)
            .map(|f| {
                let n = fields(m, f.payload.clone()).unwrap();
                let name = n.iter().find(|x| x.number == 3).map(|x| text(m, x.payload.clone()).to_string()).unwrap();
                (name, n.iter().filter(|x| x.number == 1).map(|x| text(m, x.payload.clone()).to_string()).collect())
            })
            .collect()
    }

    #[test]
    fn rewires_the_last_layer_and_keeps_everything_else() {
        let h = "/encoder/layer.0/output/LayerNorm/Add_1_output_0";
        let hq = format!("{h}_quantized");
        let m = model(
            &[
                node("first", &["input_ids"]),
                node("/encoder/layer.1/attention/self/query/MatMul_quant", &[&hq, "w", "zp", "wzp"]),
                node("/encoder/layer.1/attention/self/key/MatMul_quant", &[&hq, "w2", "zp", "wzp"]),
                node("/encoder/layer.1/attention/output/Add", &["dense", h]),
            ],
            true,
        );
        let t = trim_last_layer(&m, 2, 1024).unwrap();
        let nodes = names_and_inputs(&t);
        let names: Vec<&str> = nodes.iter().map(|n| n.0.as_str()).collect();
        assert_eq!(
            names,
            ["first", "omni_cls_slice_quantized", "omni_cls_slice", "/encoder/layer.1/attention/self/query/MatMul_quant", "/encoder/layer.1/attention/self/key/MatMul_quant", "/encoder/layer.1/attention/output/Add"]
        );
        assert_eq!(nodes[3].1[0], format!("{hq}_omni_cls"));
        assert_eq!(nodes[4].1[0], hq, "keys still read every token");
        assert_eq!(nodes[5].1, ["dense".to_string(), format!("{h}_omni_cls")]);

        let top = fields(&t, 0..t.len()).unwrap();
        assert_eq!(top.iter().map(|f| f.number).collect::<Vec<_>>(), [1, GRAPH, 8], "fields around the graph are kept");
        let g = fields(&t, top[1].payload.clone()).unwrap();
        assert_eq!(g.iter().filter(|f| f.number == VALUE_INFO).count(), 0);
        assert_eq!(g.iter().filter(|f| f.number == INITIALIZER).count(), 3);
        assert_eq!(g.iter().filter(|f| f.number == OUTPUT).count(), 1);
    }

    #[test]
    fn an_unexpected_file_is_an_error_not_a_panic() {
        assert!(trim_last_layer(b"not a model", 24, 1024).is_err());
        assert!(trim_last_layer(&[], 24, 1024).is_err());
        assert!(trim_last_layer(&[0x3a, 0xff, 0xff, 0xff, 0xff, 0x0f], 24, 1024).is_err(), "a length past the end");
        let no_last_layer = model(&[node("first", &["input_ids"])], true);
        assert!(trim_last_layer(&no_last_layer, 24, 1024).is_err());
        let h = "/encoder/layer.0/output/LayerNorm/Add_1_output_0";
        let wrong_input = model(&[node("/encoder/layer.1/attention/self/query/MatMul_quant", &["other"]), node("/encoder/layer.1/attention/output/Add", &["dense", h])], true);
        assert!(trim_last_layer(&wrong_input, 2, 1024).is_err());
    }
}
