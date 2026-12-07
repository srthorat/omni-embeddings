mod common;
use omni_embeddings::model::{known_family, shape, InputKind, Pooling};

#[test]
fn prefixes_are_applied_and_whitespace_is_trimmed() {
    let spec = common::spec();
    assert_eq!(spec.prefixed("  hello \n", InputKind::Query), "q: hello");
    assert_eq!(spec.prefixed("hello", InputKind::Passage), "p: hello");
}

#[test]
fn dimension_rules() {
    let spec = common::spec();
    assert_eq!(spec.check_dimensions(None).unwrap(), 8);
    assert_eq!(spec.check_dimensions(Some(8)).unwrap(), 8);
    assert_eq!(spec.check_dimensions(Some(4)).unwrap(), 4);
    assert!(spec.check_dimensions(Some(6)).is_err());
    assert!(spec.check_dimensions(Some(0)).is_err());
    assert!(spec.check_dimensions(Some(16)).is_err());
}

#[test]
fn shape_shortens_and_normalises() {
    let v = shape(vec![3.0, 4.0, 12.0], 2, true);
    assert_eq!(v.len(), 2);
    assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
    assert_eq!(shape(vec![3.0, 4.0], 2, false), vec![3.0, 4.0]);
    assert_eq!(shape(vec![0.0, 0.0], 2, true), vec![0.0, 0.0], "a zero vector is left alone, not turned into NaN");
}

#[test]
fn known_families() {
    let e5 = known_family("intfloat/multilingual-e5-base").unwrap();
    assert_eq!(e5.pooling, Pooling::Mean);
    assert_eq!(e5.query_prefix, "query: ");
    assert_eq!(e5.passage_prefix, "passage: ");
    let m3 = known_family("BAAI/bge-m3").unwrap();
    assert_eq!(m3.pooling, Pooling::Cls);
    assert_eq!(m3.query_prefix, "");
    assert!(known_family("some/unknown-model").is_none(), "an unknown model is refused, not served with guessed settings");
}
