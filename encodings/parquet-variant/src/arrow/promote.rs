// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Resolve shadowed strings without invalidating unrelated typed fields.

use parquet_variant::ObjectBuilder;
use parquet_variant::ParentState;
use parquet_variant::ReadOnlyMetadataBuilder;
use parquet_variant::ValueBuilder;
use parquet_variant::Variant;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Struct;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_error::VortexResult;
use vortex_mask::Mask;

/// Differently shredded chunks can leave a residual string beside a null-padded
/// typed column. Fill just those gaps and leave the object validity intact so
/// subsequent inference and reshredding can still use complete columns.
pub(super) fn shadowed_strings(
    typed: &ArrayRef,
    residual: &VarBinViewArray,
    residual_valid: &Mask,
    metadata: &VarBinViewArray,
    conflicts: &[usize],
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<(ArrayRef, ArrayRef)>> {
    let object = typed.clone().execute::<StructArray>(ctx)?;
    let fields = object.struct_fields();
    let mut patches = vec![Vec::new(); fields.nfields()];
    let mut replacements = Vec::with_capacity(conflicts.len());
    let values = residual.resolved_views();
    let dictionaries = metadata.resolved_views();
    for &row in conflicts {
        let Variant::Object(rest) = Variant::try_new(dictionaries.bytes(row), values.bytes(row))?
        else {
            return Ok(None);
        };
        let mut dictionary = ReadOnlyMetadataBuilder::new(&rest.metadata);
        let mut bytes = ValueBuilder::new();
        let mut builder =
            ObjectBuilder::new(ParentState::variant(&mut bytes, &mut dictionary), false);
        let mut keep_residual = !residual.dtype().is_nullable();
        for entry in rest.iter_try() {
            let (name, value) = entry?;
            let Some(index) = fields.find(name) else {
                keep_residual = true;
                builder.try_insert_bytes(name, value)?;
                continue;
            };
            let text = match value {
                Variant::String(text) => text,
                Variant::ShortString(text) => text.as_str(),
                _ => return Ok(None),
            };
            patches[index].push((row, text.as_bytes()));
        }
        builder.finish();
        replacements.push((row, keep_residual.then(|| bytes.into_inner())));
    }

    // Only decode fields with conflicts. Preserve the original wrapper, including
    // any all-null residual child. Partial and nested fields need the general merge.
    let mut columns = object.iter_unmasked_fields().cloned().collect::<Vec<_>>();
    for (column, updates) in columns.iter_mut().zip(patches) {
        if updates.is_empty() {
            continue;
        }
        let Some(wrapper) = column.as_opt::<Struct>() else {
            return Ok(None);
        };
        let Some(index) = wrapper.struct_fields().find("typed_value") else {
            return Ok(None);
        };
        let strings = wrapper.unmasked_field(index);
        if !strings.dtype().is_utf8() || !column.all_valid(ctx)? {
            return Ok(None);
        }
        if let Some(raw) = wrapper.unmasked_field_by_name_opt("value")
            && !raw.all_invalid(ctx)?
        {
            return Ok(None);
        }
        let valid = strings.validity()?.execute_mask(strings.len(), ctx)?;
        if updates.iter().all(|(row, _)| valid.value(*row)) {
            continue;
        }
        let strings = strings.clone().execute::<VarBinViewArray>(ctx)?;
        let views = strings.resolved_views();
        let mut updates = updates.into_iter().peekable();
        let patched = VarBinViewArray::from_iter(
            valid.iter().enumerate().map(|(row, present)| {
                let patch = updates.next_if(|(idx, _)| *idx == row);
                // As in the general object merge, a typed scalar wins a collision.
                if present {
                    Some(views.bytes(row))
                } else {
                    patch.map(|(_, value)| value)
                }
            }),
            strings.dtype().clone(),
        );
        let mut children = wrapper.iter_unmasked_fields().cloned().collect::<Vec<_>>();
        children[index] = patched.into_array();
        *column = StructArray::try_new(
            wrapper.names().clone(),
            children,
            wrapper.len(),
            wrapper.validity()?,
        )?
        .into_array();
    }
    let typed = StructArray::try_new(
        object.names().clone(),
        columns,
        object.len(),
        object.validity()?,
    )?;
    let mut replacements = replacements.iter().peekable();
    let residual = VarBinViewArray::from_iter(
        residual_valid.iter().enumerate().map(|(row, present)| {
            if let Some((_, bytes)) = replacements.next_if(|(idx, _)| *idx == row) {
                bytes.as_deref()
            } else {
                present.then(|| values.bytes(row))
            }
        }),
        residual.dtype().clone(),
    );
    Ok(Some((residual.into_array(), typed.into_array())))
}
