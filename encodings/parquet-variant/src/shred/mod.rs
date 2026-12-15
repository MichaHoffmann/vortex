// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shreds Parquet Variant storage.
//!
//! A reader of an unshredded Variant decodes every value to extract one field of it. Shredding
//! the fields that the values have in common moves each into a typed column of its own, which a
//! reader extracts without touching the rest.
//!
//! Shredding never changes what a Variant holds: a row whose value does not fit the schema keeps
//! it in the residual binary value. So the schema only has to fit most rows to be worth it, and
//! [`InferredShredding`] infers it from a sample.
//!
//! Vortex currently accepts UTF-8 shredding leaves at the root or nested in structs and lists.
//! Numeric schemas need a separate type-preservation decision. For example, parquet-rs permits a
//! scale-zero decimal to occupy an integer column, which would change its type on an untyped read.

mod infer;
mod reshred;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
pub use infer::InferredShredding;
use parquet_variant::Variant as PqVariant;
use parquet_variant_compute::shred_variant;
pub(crate) use reshred::reshred;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::dtype::DType;
use vortex_arrow::ArrowExportOptions;
use vortex_arrow::ArrowSessionExt;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::ParquetVariant;
use crate::ParquetVariantArrayExt;
use crate::ParquetVariantArraySlotsExt;

/// Shreds the unshredded storage `array` by `schema`.
///
/// The result holds the same values as `array`, in Parquet Variant storage with a shredded
/// child, and is `nullable` or not.
pub(crate) fn shred(
    array: &ArrayView<'_, ParquetVariant>,
    schema: &DType,
    nullable: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let shredding = shredding_type(schema)?;
    visit_rows(array, ctx, |_, _| Ok(()))?;
    let variants = array.to_arrow(&ArrowExportOptions::default(), ctx)?;
    let shredded = shred_variant(&variants, &shredding)?;

    let storage = ParquetVariant::from_arrow_variant_with_nullability(
        &shredded,
        nullable,
        &ctx.session().arrow(),
    )?;
    let storage = storage.as_::<ParquetVariant>();
    let Some(typed_value) = storage.typed_value() else {
        return Ok(storage.array().clone());
    };
    ParquetVariant::try_new(
        storage.parquet_variant_validity(),
        storage.metadata().clone(),
        storage.value().cloned(),
        Some(without_empty_values(typed_value, ctx)?),
    )
    .map(IntoArray::into_array)
}

/// Removes the `value` column of each field of the object `typed_value` that has no value in
/// it, at every depth.
///
/// The Arrow shredder gives every field a `value` column for the values that do not fit its
/// type. A field whose values all fit is then only its typed column, which is less to store and
/// to read.
fn without_empty_values(typed_value: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
    if !typed_value.dtype().is_struct() {
        return Ok(typed_value.clone());
    }
    let object = typed_value.clone().execute::<StructArray>(ctx)?;
    let fields = object
        .iter_unmasked_fields()
        .map(|field| {
            if !field.dtype().is_struct() {
                return Ok(field.clone());
            }
            let field = field.clone().execute::<StructArray>(ctx)?;
            let mut names = Vec::new();
            let mut children = Vec::new();
            for (name, child) in field.names().iter().zip(field.iter_unmasked_fields()) {
                match name.as_ref() {
                    "value" if child.all_invalid(ctx)? => continue,
                    "typed_value" => children.push(without_empty_values(child, ctx)?),
                    _ => children.push(child.clone()),
                }
                names.push(name.clone());
            }
            StructArray::try_new(names.into(), children, field.len(), field.validity()?)
                .map(IntoArray::into_array)
        })
        .collect::<VortexResult<Vec<_>>>()?;
    StructArray::try_new(
        object.names().clone(),
        fields,
        object.len(),
        object.validity()?,
    )
    .map(IntoArray::into_array)
}

/// Arrow's VariantArray::value and even try_value use the panicking Variant::new for
/// binary storage. Validate the bytes before handing them to the Arrow shredder.
fn visit_rows(
    array: &ArrayView<'_, ParquetVariant>,
    ctx: &mut ExecutionCtx,
    mut visit: impl FnMut(usize, PqVariant<'_, '_>) -> VortexResult<()>,
) -> VortexResult<()> {
    let value = array
        .value()
        .ok_or_else(|| vortex_err!("missing Variant value"))?;
    let valid = array
        .parquet_variant_validity()
        .execute_mask(array.len(), ctx)?;
    let present = value.validity()?.execute_mask(array.len(), ctx)?;
    let metadata = array.metadata().clone().execute::<VarBinViewArray>(ctx)?;
    let values = value.clone().execute::<VarBinViewArray>(ctx)?;
    let metadata = metadata.resolved_views();
    let values = values.resolved_views();
    for (row, (valid, present)) in valid.iter().zip(present.iter()).enumerate() {
        if valid {
            let value = if present {
                PqVariant::try_new(metadata.bytes(row), values.bytes(row))?
            } else {
                PqVariant::Null
            };
            visit(row, value)?;
        }
    }
    Ok(())
}

/// Converts a Vortex schema into the Arrow type accepted by the Parquet shredder.
pub(crate) fn shredding_type(dtype: &DType) -> VortexResult<DataType> {
    if let DType::Struct(fields, _) = dtype {
        vortex_ensure!(fields.nfields() > 0, "empty Variant shredding schema");
    }
    Ok(match dtype {
        DType::Utf8(_) => DataType::Utf8,
        DType::Struct(fields, _) => DataType::Struct(
            fields
                .names()
                .iter()
                .zip(fields.fields())
                .map(|(name, field)| Ok(Field::new(name.as_ref(), shredding_type(&field)?, true)))
                .collect::<VortexResult<Fields>>()?,
        ),
        DType::List(element, _) => DataType::List(Arc::new(Field::new_list_field(
            shredding_type(element)?,
            true,
        ))),
        _ => vortex_bail!(
            "unsupported dtype {dtype} in Vortex's Parquet Variant shredding schema (expected UTF-8, struct, or list)"
        ),
    })
}
