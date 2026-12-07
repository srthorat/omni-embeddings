mod common;
use omni_embeddings::model::{clean, shape};

#[test]
fn whitespace_around_a_text_is_removed() {
    assert_eq!(clean("  hello \n"), "hello");
    assert_eq!(clean("a  b"), "a  b", "inner whitespace is the tokenizer's business");
}

#[test]
fn only_the_full_dimension_is_allowed() {
    let spec = common::spec();
    assert_eq!(spec.check_dimensions(None).unwrap(), 8);
    assert_eq!(spec.check_dimensions(Some(8)).unwrap(), 8);
    for d in [0, 4, 7, 9, 16] {
        assert!(spec.check_dimensions(Some(d)).is_err(), "{d}");
    }
}

#[test]
fn shape_normalises_when_asked() {
    let v = shape(vec![3.0, 4.0], true);
    assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
    assert_eq!(shape(vec![3.0, 4.0], false), vec![3.0, 4.0]);
    assert_eq!(shape(vec![0.0, 0.0], true), vec![0.0, 0.0], "a zero vector is left alone, not turned into NaN");
}
