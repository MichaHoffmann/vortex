// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::LazyLock;

use arrow_array::Array as _;
use arrow_array::ArrayRef as ArrowArrayRef;
use arrow_array::StringArray;
use arrow_schema::DataType;
use arrow_schema::Field;
use parquet_variant_compute::json_to_variant;
use parquet_variant_compute::variant_to_json;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_functions::variant_shred::VariantShred;
use vortex_session::VortexSession;

use crate::InferredShredding;
use crate::ParquetVariant;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_functions::initialize(&session);
    crate::initialize(&session);
    session
});

fn variants(json: &[&str]) -> VortexResult<ArrayRef> {
    let json: ArrowArrayRef = Arc::new(StringArray::from(json.to_vec()));
    ParquetVariant::from_arrow_variant(&json_to_variant(&json)?, &SESSION.arrow())
}

/// The JSON of each row, whichever columns hold its values.
fn json(array: &ArrayRef) -> VortexResult<Vec<Option<String>>> {
    let unshredded = Field::new_struct(
        "",
        vec![
            Field::new("metadata", DataType::BinaryView, false),
            Field::new("value", DataType::BinaryView, true),
        ],
        array.dtype().is_nullable(),
    )
    .with_metadata(
        [(
            "ARROW:extension:name".to_owned(),
            "arrow.parquet.variant".to_owned(),
        )]
        .into_iter()
        .collect::<arrow_schema::Metadata>(),
    );
    let mut ctx = SESSION.create_execution_ctx();
    let arrow = array.clone().execute_arrow(Some(&unshredded), &mut ctx)?;
    let json = variant_to_json(&arrow)?;
    Ok((0..json.len())
        .map(|row| json.is_valid(row).then(|| json.value(row).to_owned()))
        .collect())
}

fn strings(names: &[&str]) -> DType {
    DType::struct_(
        names
            .iter()
            .map(|name| (*name, DType::Utf8(Nullability::Nullable))),
        Nullability::NonNullable,
    )
}

fn shred(array: ArrayRef, schema: DType) -> VortexResult<VariantArray> {
    VariantShred::try_new(array, schema)?
        .into_array()
        .execute::<VariantArray>(&mut SESSION.create_execution_ctx())
}

/// The dtype of each column of the root object.
fn columns(variant: &VariantArray) -> VortexResult<Vec<(String, DType)>> {
    let shredded = variant
        .shredded()
        .ok_or_else(|| vortex_err!("expected a shredded Variant"))?;
    let fields = shredded.dtype().as_struct_fields();
    Ok(fields
        .names()
        .iter()
        .zip(fields.fields())
        .map(|(name, dtype)| (name.as_ref().to_owned(), dtype))
        .collect())
}

fn utf8(name: &str) -> (String, DType) {
    (name.to_owned(), DType::Utf8(Nullability::Nullable))
}

#[test]
fn shredding_a_shredded_variant_moves_its_values_between_columns() -> VortexResult<()> {
    let rows = [
        r#"{"down":"a","keep":"k","n":1}"#,
        r#"{"down":"b","keep":"k","up":"x"}"#,
        r#"{"keep":"k","up":"y"}"#,
    ];
    let unshredded = variants(&rows)?;
    let expected = json(&unshredded)?;

    let first = shred(unshredded, strings(&["keep", "down"]))?;
    assert_eq!(columns(&first)?, [utf8("keep"), utf8("down")]);
    assert_eq!(json(&first.clone().into_array())?, expected);

    // `down` goes back into the residual values, and `up` comes out of them.
    let second = shred(first.into_array(), strings(&["keep", "up"]))?;
    assert_eq!(columns(&second)?, [utf8("keep"), utf8("up")]);
    assert_eq!(json(&second.clone().into_array())?, expected);

    // Shredding by the schema that it has changes nothing.
    let third = shred(second.into_array(), strings(&["keep", "up"]))?;
    assert_eq!(columns(&third)?, [utf8("keep"), utf8("up")]);
    assert_eq!(json(&third.into_array())?, expected);
    Ok(())
}

#[test]
fn shredding_a_shredded_variant_keeps_values_that_are_not_strings() -> VortexResult<()> {
    let rows = [
        r#"{"a":"x","o":{"p":"q","r":[1,"two"]}}"#,
        r#"{"a":1,"o":{"p":2}}"#,
        r#""not an object""#,
        r#"{"a":"y"}"#,
        "null",
    ];
    let unshredded = variants(&rows)?;
    let expected = json(&unshredded)?;
    let nested = DType::struct_(
        [
            ("a", DType::Utf8(Nullability::Nullable)),
            ("o", strings(&["p"]).as_nullable()),
        ],
        Nullability::NonNullable,
    );

    let first = shred(unshredded, nested.clone())?;
    assert_eq!(json(&first.clone().into_array())?, expected);
    // `a` also has a number, so it is not only its column, and `o` is not a string.
    let second = shred(first.into_array(), strings(&["a"]))?;
    assert_eq!(json(&second.clone().into_array())?, expected);
    let third = shred(second.into_array(), nested)?;
    assert_eq!(json(&third.into_array())?, expected);
    Ok(())
}

#[test]
fn shredding_unifies_chunks_that_are_shredded_differently() -> VortexResult<()> {
    let left = [r#"{"a":"1","b":"2"}"#, r#"{"a":"3"}"#];
    let right = [r#"{"a":"4","b":"5"}"#, r#"{"b":"6","c":"7"}"#];
    let plain = [r#"{"a":"8","c":"9"}"#];
    let expected = json(&variants(&[left.as_slice(), &right, &plain].concat())?)?;

    let chunks = ChunkedArray::try_new(
        vec![
            shred(variants(&left)?, strings(&["a"]))?.into_array(),
            shred(variants(&right)?, strings(&["b"]))?.into_array(),
            variants(&plain)?,
        ],
        DType::Variant(Nullability::NonNullable),
    )?
    .into_array();

    // `a` is a column in the first chunk and a residual value in the others.
    let shredded = shred(chunks, strings(&["a", "c"]))?;
    assert_eq!(columns(&shredded)?, [utf8("a"), utf8("c")]);
    assert_eq!(json(&shredded.into_array())?, expected);
    Ok(())
}

#[test]
fn inference_counts_a_field_in_its_column_and_in_residual_values() -> VortexResult<()> {
    // `a` is in 2 of 20 rows: once in a column, and once in a residual value.
    let mut left = vec![r#"{"dense":"d"}"#; 10];
    left[3] = r#"{"a":"x","dense":"d"}"#;
    let mut right = vec![r#"{"dense":"d"}"#; 10];
    right[7] = r#"{"a":"y","dense":"d","rare":"r"}"#;
    let sample = ChunkedArray::try_new(
        vec![
            shred(variants(&left)?, strings(&["a", "dense"]))?.into_array(),
            shred(variants(&right)?, strings(&["dense"]))?.into_array(),
        ],
        DType::Variant(Nullability::NonNullable),
    )?
    .into_array();
    let mut ctx = SESSION.create_execution_ctx();

    let exact = InferredShredding::default().with_min_presence_percent(10);
    assert_eq!(
        exact.infer_schema(&sample, &mut ctx)?,
        Some(strings(&["a", "dense"]).as_nullable())
    );
    let above = InferredShredding::default().with_min_presence_percent(11);
    assert_eq!(
        above.infer_schema(&sample, &mut ctx)?,
        Some(strings(&["dense"]).as_nullable())
    );
    Ok(())
}

#[test]
fn a_variant_schema_unshreds_a_shredded_variant() -> VortexResult<()> {
    let rows = [r#"{"a":"x","b":1}"#, r#""not an object""#, r#"{"a":"y"}"#];
    let unshredded = variants(&rows)?;
    let expected = json(&unshredded)?;

    let shredded = shred(unshredded, strings(&["a"]))?;
    let plain = shred(
        shredded.into_array(),
        DType::Variant(Nullability::NonNullable),
    )?;
    assert!(plain.shredded().is_none());
    assert_eq!(json(&plain.into_array())?, expected);
    Ok(())
}
