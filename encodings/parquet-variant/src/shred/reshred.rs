// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shreds a Variant that is shredded already.
//!
//! The values stay the same and only their columns change. A typed column that the new schema
//! leaves out goes back into the residual values, and the values that the schema adds come out
//! of them. So the Variant is unshredded, and shredded again by the new schema.
//!
//! A column that holds every value of a UTF-8 field of the root object needs neither step when
//! the schema keeps the field: it is the same column afterwards. Such columns are set aside
//! first, which leaves only the fields that change to unshred and shred. Often that leaves
//! nothing: no other typed column to unshred, or no residual value that the schema could shred.

use std::collections::BTreeMap;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::Variant;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_arrow::ArrowExportOptions;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_functions::builtins::ArrayFunctions;

use super::shred;
use crate::ParquetVariant;
use crate::ParquetVariantArrayExt;
use crate::ParquetVariantArraySlotsExt;
use crate::arrow::PrepareMode;
use crate::arrow::prepare_variant_for_export_with_mode;
use crate::arrow::unshred_storage;

/// The name of the column of a shredded field that holds its typed values.
const TYPED_VALUE: &str = "typed_value";
/// The name of the column of a shredded field that holds its values of other types.
const VALUE: &str = "value";

/// Shreds the shredded `variant` by `schema`.
///
/// The result holds the same values as `variant`, in Parquet Variant storage with a shredded
/// child, and is `nullable` or not.
pub(crate) fn reshred(
    variant: ArrayView<'_, Variant>,
    schema: &DType,
    nullable: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    // Chunks can be shredded differently. Unifying them gives one storage array to work on.
    let storage = prepare_variant_for_export_with_mode(
        variant.array().clone(),
        None,
        PrepareMode::Unify,
        ctx,
    )?;
    if schema.is_variant() {
        // No column is typed.
        return unshred_storage(
            &storage.as_::<ParquetVariant>(),
            &ArrowExportOptions::default(),
            ctx,
        );
    }
    let kept = |name: &FieldName| matches!(schema, DType::Struct(fields, _) if fields.field(name).is_some_and(|field| field.is_utf8()));
    let columns = Utf8Columns::take(storage.as_::<ParquetVariant>(), kept, ctx)?;
    let rest = columns.unshredded_rest(ctx)?;
    let rest = rest.as_::<ParquetVariant>();

    // The schema can only shred what the residual values hold. They hold nothing of it if
    // there were none and each of its fields is a column that was set aside.
    let every_field_kept = matches!(
        schema,
        DType::Struct(fields, _) if fields.nfields() == columns.fields.len()
    );
    let no_residual = match storage.as_::<ParquetVariant>().value() {
        Some(value) => value.all_invalid(ctx)?,
        None => true,
    };
    let shredded = if every_field_kept && no_residual {
        rest.array().clone()
    } else {
        shred(&rest, schema, nullable, ctx)?
    };
    columns.put(shredded.as_::<ParquetVariant>(), schema, ctx)
}

/// The UTF-8 fields taken out of the root object of Parquet Variant storage.
pub(super) struct Utf8Columns {
    /// The column of each field, which holds every value of the field.
    pub(super) fields: Vec<(FieldName, ArrayRef)>,
    /// The rows that are objects, which no longer shows in a row whose fields were all taken.
    pub(super) objects: Validity,
    /// The storage without the fields.
    rest: ArrayRef,
}

impl Utf8Columns {
    /// Takes the fields that `take` selects out of the root object of `storage`.
    ///
    /// A field is only taken if its column holds all of its values: a field that also has
    /// values of other types stays in the storage.
    pub(super) fn take(
        storage: ArrayView<'_, ParquetVariant>,
        take: impl Fn(&FieldName) -> bool,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let untouched = |storage: ArrayView<'_, ParquetVariant>| Self {
            fields: Vec::new(),
            objects: Validity::AllInvalid,
            rest: storage.array().clone(),
        };
        let Some(typed_value) = storage
            .typed_value()
            .filter(|typed| typed.dtype().is_struct())
        else {
            return Ok(untouched(storage));
        };
        let object = typed_value.clone().execute::<StructArray>(ctx)?;
        let objects = object.validity()?;

        let mut taken = Vec::new();
        let mut names = Vec::new();
        let mut fields = Vec::new();
        for (name, field) in object.names().iter().zip(object.iter_unmasked_fields()) {
            match utf8_column(field, &objects, ctx)? {
                Some(column) if take(name) => taken.push((name.clone(), column)),
                _ => {
                    names.push(name.clone());
                    fields.push(field.clone());
                }
            }
        }
        if taken.is_empty() {
            return Ok(untouched(storage));
        }

        let typed_value = (!fields.is_empty())
            .then(|| StructArray::try_new(names.into(), fields, object.len(), objects.clone()))
            .transpose()?;
        // Storage with neither column has no rows to visit. An absent value is a null one.
        let value = storage.value().cloned().unwrap_or_else(|| {
            let null = Scalar::null(DType::Binary(Nullability::Nullable));
            ConstantArray::new(null, object.len()).into_array()
        });
        let rest = ParquetVariant::try_new(
            storage.parquet_variant_validity(),
            storage.metadata().clone(),
            Some(value),
            typed_value.map(IntoArray::into_array),
        )?;
        Ok(Self {
            fields: taken,
            objects,
            rest: rest.into_array(),
        })
    }

    /// Returns the storage without the fields and without a typed column of its own.
    pub(super) fn unshredded_rest(&self, ctx: &mut ExecutionCtx) -> VortexResult<ArrayRef> {
        let rest = self.rest.as_::<ParquetVariant>();
        if rest.typed_value().is_none() {
            return Ok(self.rest.clone());
        }
        unshred_storage(&rest, &ArrowExportOptions::default(), ctx)
    }

    /// Puts the fields back into `storage`: the unshredded rest, shredded by `schema` or not.
    ///
    /// A column has no value in the rows that were shredded differently before. Shredding the
    /// rest found the values of those rows in the residual values.
    fn put(
        self,
        storage: ArrayView<'_, ParquetVariant>,
        schema: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        if self.fields.is_empty() {
            return Ok(storage.array().clone());
        }
        let len = storage.len();
        let mut columns = self.fields.into_iter().collect::<BTreeMap<_, _>>();
        let mut value = storage.value().cloned();
        let typed_value = match storage.typed_value() {
            Some(typed_value) => {
                let object = typed_value.clone().execute::<StructArray>(ctx)?;
                let fields = object
                    .names()
                    .iter()
                    .zip(object.iter_unmasked_fields())
                    .map(|(name, field)| match columns.remove(name) {
                        Some(column) => put_utf8_column(field, column, ctx),
                        None => Ok(field.clone()),
                    })
                    .collect::<VortexResult<Vec<_>>>()?;
                // An object whose fields were all taken had no residual value, which the rest
                // shows as a null and not as an object.
                let shredded = object.validity()?.execute_mask(len, ctx)?;
                let taken = self.objects.execute_mask(len, ctx)?;
                let residual = &shredded | &!&taken;
                if !residual.all_true()
                    && let Some(values) = value
                {
                    let residual = Validity::from_mask(residual, Nullability::Nullable);
                    value = Some(values.mask(residual.to_array(len))?);
                }
                let objects = Validity::from_mask(&shredded | &taken, Nullability::Nullable);
                StructArray::try_new(object.names().clone(), fields, len, objects)?
            }
            None => {
                let DType::Struct(schema, _) = schema else {
                    vortex_bail!("expected an object schema, found {schema}");
                };
                let fields = schema
                    .names()
                    .iter()
                    .map(|name| {
                        let column = columns
                            .remove(name)
                            .ok_or_else(|| vortex_err!("no column for field {name}"))?;
                        StructArray::try_from_iter([(TYPED_VALUE, column)])
                            .map(IntoArray::into_array)
                    })
                    .collect::<VortexResult<Vec<_>>>()?;
                StructArray::try_new(schema.names().clone(), fields, len, self.objects)?
            }
        };
        ParquetVariant::try_new(
            storage.parquet_variant_validity(),
            storage.metadata().clone(),
            value,
            Some(typed_value.into_array()),
        )
        .map(IntoArray::into_array)
    }
}

/// Returns the column of the shredded `field` if it holds every value of the field as UTF-8.
fn utf8_column(
    field: &ArrayRef,
    objects: &Validity,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    if !field.dtype().is_struct() {
        return Ok(None);
    }
    let field = field.clone().execute::<StructArray>(ctx)?;
    let Some(column) = field
        .unmasked_field_by_name_opt(TYPED_VALUE)
        .filter(|column| column.dtype().is_utf8())
    else {
        return Ok(None);
    };
    if let Some(value) = field.unmasked_field_by_name_opt(VALUE)
        && !value.all_invalid(ctx)?
    {
        return Ok(None);
    }
    // The column has a value only where the object and the field do.
    let mut column = column.clone();
    for validity in [objects, &field.validity()?] {
        if !validity.definitely_no_nulls() {
            let valid = validity.to_array(column.len());
            column = column.mask(valid)?;
        }
    }
    Ok(Some(column))
}

/// Puts `column` into the shredded `field`, beside the values that shredding found for it.
fn put_utf8_column(
    field: &ArrayRef,
    column: ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let field = field.clone().execute::<StructArray>(ctx)?;
    let children = field
        .names()
        .iter()
        .zip(field.iter_unmasked_fields())
        .map(|(name, child)| {
            if name.as_ref() != TYPED_VALUE {
                Ok(child.clone())
            } else if child.all_invalid(ctx)? {
                Ok(column.clone())
            } else {
                column.is_not_null()?.zip(column.clone(), child.clone())
            }
        })
        .collect::<VortexResult<Vec<_>>>()?;
    // A field has no value in a row where both of its columns are null.
    let validity = Validity::from(field.dtype().nullability());
    StructArray::try_new(field.names().clone(), children, field.len(), validity)
        .map(IntoArray::into_array)
}

#[cfg(test)]
mod tests;
