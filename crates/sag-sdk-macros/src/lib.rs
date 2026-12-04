//! Procedural macros for the Sagittarius Engine gameplay SDK (`sag-sdk`).
//!
//! Provides ergonomic, lifetime-free attribute macros per `TDD-004` & `TDD-006`:
//! - `#[sag_component(version = 1, replicate = OwnerPredicted)]` (with `#[quantize(...)]`, `#[range(...)]`, `#[renamed_from(...)]`)
//! - `#[sag_config(path = "configs/dash.ron")]` (preserving `#[range(min..max)]` bounds & `offset_of!` binary layout)
//! - `#[sag_system(group = FixedSimPlugins, reads = [...], writes = [...])]` (supporting both v2 `SagColumnView` slice functions & v1 batch rows)
//! - `#[sag_plugin(name = "...", version = "...")]`

use proc_macro::TokenStream;
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::{
    parse_macro_input, Attribute, Expr, ExprLit, ExprRange, ExprUnary, Fields, FnArg, Ident,
    ItemFn, ItemStruct, Lit, LitInt, LitStr, Meta, Token, Type, UnOp,
};

/// Collects simple trait names already listed inside `#[derive(...)]` attributes.
fn collect_existing_derives(attrs: &[Attribute]) -> Vec<String> {
    let mut found = Vec::new();
    for attr in attrs {
        if attr.path().is_ident("derive") {
            let _ = attr.parse_nested_meta(|meta| {
                if let Some(last) = meta.path.segments.last() {
                    found.push(last.ident.to_string());
                }
                Ok(())
            });
        }
    }
    found
}

/// Returns true if an existing `#[serde(...)]` attribute already specifies `crate = ...`.
fn has_serde_crate_attr(attrs: &[Attribute]) -> bool {
    for attr in attrs {
        if attr.path().is_ident("serde") {
            let mut found = false;
            let _ = attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("crate") {
                    found = true;
                }
                if meta.input.peek(Token![=]) {
                    let _ = meta.value()?.parse::<syn::Expr>()?;
                } else if meta.input.peek(syn::token::Paren) {
                    let content;
                    syn::parenthesized!(content in meta.input);
                    let _: proc_macro2::TokenStream = content.parse()?;
                }
                Ok(())
            });
            if found {
                return true;
            }
        }
    }
    false
}

/// Builds missing `Clone, Debug, Serialize, Deserialize` derives without duplicating existing ones.
fn build_missing_derives(attrs: &[Attribute]) -> proc_macro2::TokenStream {
    let existing = collect_existing_derives(attrs);
    let mut missing: Vec<proc_macro2::TokenStream> = Vec::new();
    let mut added_serde = false;

    if !existing.iter().any(|d| d == "Clone") {
        missing.push(quote!(Clone));
    }
    if !existing.iter().any(|d| d == "Debug") {
        missing.push(quote!(Debug));
    }
    if !existing.iter().any(|d| d == "Serialize") {
        missing.push(quote!(::sag_sdk::serde::Serialize));
        added_serde = true;
    }
    if !existing.iter().any(|d| d == "Deserialize") {
        missing.push(quote!(::sag_sdk::serde::Deserialize));
        added_serde = true;
    }

    let derive_attr = if missing.is_empty() {
        quote!()
    } else {
        quote!(#[derive(#(#missing),*)])
    };

    let serde_crate_attr = if added_serde && !has_serde_crate_attr(attrs) {
        quote!(#[serde(crate = "::sag_sdk::serde")])
    } else {
        quote!()
    };

    quote! {
        #derive_attr
        #serde_crate_attr
    }
}

fn append_bytemuck_crate_attr_if_needed(attrs: &mut Vec<Attribute>) {
    let existing = collect_existing_derives(attrs);
    let has_bytemuck_derive = existing.iter().any(|d| d == "Pod" || d == "Zeroable");
    let has_bytemuck_attr = attrs.iter().any(|a| a.path().is_ident("bytemuck"));
    if has_bytemuck_derive && !has_bytemuck_attr {
        attrs.push(syn::parse_quote!(#[bytemuck(crate = "::sag_sdk::bytemuck")]));
    }
}

#[derive(Clone)]
enum ParsedQuantize {
    Range { bits: u8, min: f64, max: f64 },
    SmallestThree { bits_per_comp: u8 },
}

#[derive(Clone, Default)]
struct ExtractedFieldAttrs {
    range: Option<(f64, f64)>,
    renamed_from: Option<String>,
    quantize: Option<ParsedQuantize>,
}

fn eval_f64_expr(expr: &Expr) -> Option<f64> {
    match expr {
        Expr::Lit(ExprLit { lit: Lit::Float(f), .. }) => f.base10_parse::<f64>().ok(),
        Expr::Lit(ExprLit { lit: Lit::Int(i), .. }) => i.base10_parse::<f64>().ok(),
        Expr::Unary(ExprUnary {
            op: UnOp::Neg(_),
            expr: inner,
            ..
        }) => eval_f64_expr(inner).map(|v| -v),
        _ => None,
    }
}

fn parse_range_expr(expr: &Expr) -> Option<(f64, f64)> {
    if let Expr::Range(ExprRange {
        start: Some(lo),
        end: Some(hi),
        ..
    }) = expr
    {
        let min = eval_f64_expr(lo)?;
        let max = eval_f64_expr(hi)?;
        return Some((min, max));
    }
    None
}

struct QuantizeAttrArgs {
    parsed: ParsedQuantize,
}

impl Parse for QuantizeAttrArgs {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut bits: Option<u8> = None;
        let mut range: Option<(f64, f64)> = None;
        let mut smallest_three: Option<u8> = None;

        while !input.is_empty() {
            let key: Ident = input.parse()?;
            let _eq: Token![=] = input.parse()?;
            match key.to_string().as_str() {
                "bits" => {
                    let lit: LitInt = input.parse()?;
                    let b: u8 = lit.base10_parse()?;
                    if !(1..=31).contains(&b) {
                        return Err(syn::Error::new(
                            lit.span(),
                            "quantize `bits` must be in 1..=31",
                        ));
                    }
                    bits = Some(b);
                }
                "range" => {
                    let expr: Expr = input.parse()?;
                    let (lo, hi) = parse_range_expr(&expr).ok_or_else(|| {
                        syn::Error::new_spanned(&expr, "expected numeric range literal `min..max`")
                    })?;
                    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                        return Err(syn::Error::new_spanned(
                            &expr,
                            "quantize range `min` must be strictly less than `max`",
                        ));
                    }
                    range = Some((lo, hi));
                }
                "smallest_three" => {
                    let lit: LitInt = input.parse()?;
                    let b: u8 = lit.base10_parse()?;
                    if !(4..=15).contains(&b) {
                        return Err(syn::Error::new(
                            lit.span(),
                            "quantize `smallest_three` bits must be in 4..=15",
                        ));
                    }
                    smallest_three = Some(b);
                }
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!(
                            "unknown #[quantize] argument `{other}`; expected `bits`, `range`, or `smallest_three`"
                        ),
                    ));
                }
            }
            if input.peek(Token![,]) {
                let _comma: Token![,] = input.parse()?;
            } else {
                break;
            }
        }

        if let Some(st_bits) = smallest_three {
            Ok(Self {
                parsed: ParsedQuantize::SmallestThree {
                    bits_per_comp: st_bits,
                },
            })
        } else if let (Some(b), Some((min, max))) = (bits, range) {
            Ok(Self {
                parsed: ParsedQuantize::Range { bits: b, min, max },
            })
        } else {
            Err(syn::Error::new(
                proc_macro2::Span::call_site(),
                "#[quantize(...)] requires either `(bits = N, range = min..max)` or `(smallest_three = N)`",
            ))
        }
    }
}

fn extract_and_strip_field_attrs(fields: &mut Fields) -> syn::Result<Vec<ExtractedFieldAttrs>> {
    let mut out = Vec::new();
    let iter: Box<dyn Iterator<Item = &mut syn::Field>> = match fields {
        Fields::Named(named) => Box::new(named.named.iter_mut()),
        Fields::Unnamed(unnamed) => Box::new(unnamed.unnamed.iter_mut()),
        Fields::Unit => return Ok(out),
    };

    for field in iter {
        let mut info = ExtractedFieldAttrs::default();
        let mut kept_attrs = Vec::with_capacity(field.attrs.len());

        for attr in field.attrs.drain(..) {
            if attr.path().is_ident("range") {
                let expr: Expr = attr.parse_args()?;
                if let Some((min, max)) = parse_range_expr(&expr) {
                    info.range = Some((min, max));
                } else {
                    return Err(syn::Error::new_spanned(
                        &expr,
                        "expected numeric range `#[range(min..max)]`",
                    ));
                }
            } else if attr.path().is_ident("renamed_from") {
                match &attr.meta {
                    Meta::List(_) => {
                        let lit: LitStr = attr.parse_args()?;
                        info.renamed_from = Some(lit.value());
                    }
                    Meta::NameValue(nv) => {
                        if let Expr::Lit(ExprLit {
                            lit: Lit::Str(s), ..
                        }) = &nv.value
                        {
                            info.renamed_from = Some(s.value());
                        } else {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "expected string literal in `#[renamed_from = \"old\"]`",
                            ));
                        }
                    }
                    Meta::Path(_) => {
                        return Err(syn::Error::new_spanned(
                            &attr,
                            "expected `#[renamed_from(\"old_name\")]`",
                        ));
                    }
                }
            } else if attr.path().is_ident("quantize") {
                let q: QuantizeAttrArgs = attr.parse_args()?;
                info.quantize = Some(q.parsed);
            } else {
                kept_attrs.push(attr);
            }
        }
        field.attrs = kept_attrs;
        out.push(info);
    }

    Ok(out)
}

/// Formats a `syn::Type` into a clean canonical string for runtime schema reflection.
fn format_type_string(ty: &syn::Type) -> String {
    quote!(#ty)
        .to_string()
        .replace(" :: ", "::")
        .replace(" < ", "<")
        .replace(" >", ">")
        .replace(" , ", ", ")
        .replace(" ; ", "; ")
        .replace("[ ", "[")
        .replace(" ]", "]")
        .replace("& ", "&")
}

/// Emits `::sag_sdk::FieldMeta` initializers for every field in a struct.
fn build_field_descriptors(fields: &Fields) -> Vec<proc_macro2::TokenStream> {
    match fields {
        Fields::Named(named) => named
            .named
            .iter()
            .map(|f| {
                let name = f
                    .ident
                    .as_ref()
                    .map(|i| i.to_string())
                    .unwrap_or_default();
                let ty_str = format_type_string(&f.ty);
                quote! {
                    ::sag_sdk::FieldMeta {
                        name: #name,
                        ty: #ty_str,
                    }
                }
            })
            .collect(),
        Fields::Unnamed(unnamed) => unnamed
            .unnamed
            .iter()
            .enumerate()
            .map(|(idx, f)| {
                let name = idx.to_string();
                let ty_str = format_type_string(&f.ty);
                quote! {
                    ::sag_sdk::FieldMeta {
                        name: #name,
                        ty: #ty_str,
                    }
                }
            })
            .collect(),
        Fields::Unit => Vec::new(),
    }
}

fn build_field_schemas(
    struct_ident: &Ident,
    has_generics: bool,
    fields: &Fields,
    extracted: &[ExtractedFieldAttrs],
) -> Vec<proc_macro2::TokenStream> {
    let mut out = Vec::new();
    match fields {
        Fields::Named(named) => {
            for (idx, f) in named.named.iter().enumerate() {
                let Some(f_ident) = &f.ident else { continue };
                let name = f_ident.to_string();
                let f_ty = &f.ty;
                let ty_str = format_type_string(f_ty);
                let ext = &extracted[idx];

                let (offset_expr, size_expr) = if has_generics {
                    (quote!(0u16), quote!(0u16))
                } else {
                    (
                        quote!(::core::mem::offset_of!(#struct_ident, #f_ident) as u16),
                        quote!(::core::mem::size_of::<#f_ty>() as u16),
                    )
                };

                let range_tok = match ext.range {
                    Some((min, max)) => quote!(::core::option::Option::Some((#min, #max))),
                    None => quote!(::core::option::Option::None),
                };
                let renamed_tok = match &ext.renamed_from {
                    Some(old) => quote!(::core::option::Option::Some(#old)),
                    None => quote!(::core::option::Option::None),
                };
                let quant_tok = match &ext.quantize {
                    Some(ParsedQuantize::Range { bits, min, max }) => quote!(
                        ::core::option::Option::Some(::sag_sdk::QuantizeSpec::Range {
                            bits: #bits,
                            min: #min,
                            max: #max,
                        })
                    ),
                    Some(ParsedQuantize::SmallestThree { bits_per_comp }) => quote!(
                        ::core::option::Option::Some(::sag_sdk::QuantizeSpec::SmallestThree {
                            bits_per_comp: #bits_per_comp,
                        })
                    ),
                    None => quote!(::core::option::Option::None),
                };

                out.push(quote! {
                    ::sag_sdk::FieldSchemaMeta {
                        name: #name,
                        ty: #ty_str,
                        byte_offset: #offset_expr,
                        byte_size: #size_expr,
                        range: #range_tok,
                        renamed_from: #renamed_tok,
                        quantize: #quant_tok,
                    }
                });
            }
        }
        Fields::Unnamed(unnamed) => {
            for (idx, f) in unnamed.unnamed.iter().enumerate() {
                let name = idx.to_string();
                let idx_member = syn::Index::from(idx);
                let f_ty = &f.ty;
                let ty_str = format_type_string(f_ty);
                let ext = &extracted[idx];

                let (offset_expr, size_expr) = if has_generics {
                    (quote!(0u16), quote!(0u16))
                } else {
                    (
                        quote!(::core::mem::offset_of!(#struct_ident, #idx_member) as u16),
                        quote!(::core::mem::size_of::<#f_ty>() as u16),
                    )
                };
                let range_tok = match ext.range {
                    Some((min, max)) => quote!(::core::option::Option::Some((#min, #max))),
                    None => quote!(::core::option::Option::None),
                };
                let renamed_tok = match &ext.renamed_from {
                    Some(old) => quote!(::core::option::Option::Some(#old)),
                    None => quote!(::core::option::Option::None),
                };
                let quant_tok = match &ext.quantize {
                    Some(ParsedQuantize::Range { bits, min, max }) => quote!(
                        ::core::option::Option::Some(::sag_sdk::QuantizeSpec::Range {
                            bits: #bits,
                            min: #min,
                            max: #max,
                        })
                    ),
                    Some(ParsedQuantize::SmallestThree { bits_per_comp }) => quote!(
                        ::core::option::Option::Some(::sag_sdk::QuantizeSpec::SmallestThree {
                            bits_per_comp: #bits_per_comp,
                        })
                    ),
                    None => quote!(::core::option::Option::None),
                };

                out.push(quote! {
                    ::sag_sdk::FieldSchemaMeta {
                        name: #name,
                        ty: #ty_str,
                        byte_offset: #offset_expr,
                        byte_size: #size_expr,
                        range: #range_tok,
                        renamed_from: #renamed_tok,
                        quantize: #quant_tok,
                    }
                });
            }
        }
        Fields::Unit => {}
    }
    out
}

/// Emits `impl ::sag_sdk::QuantizeCodec` if every field on a non-generic named struct has `#[quantize(...)]`.
fn maybe_build_quantize_codec(
    struct_ident: &Ident,
    has_generics: bool,
    fields: &Fields,
    extracted: &[ExtractedFieldAttrs],
) -> proc_macro2::TokenStream {
    if has_generics || extracted.is_empty() || !extracted.iter().all(|e| e.quantize.is_some()) {
        return quote!();
    }
    let Fields::Named(named) = fields else {
        return quote!();
    };

    let mut total_bits = 0usize;
    let mut pack_stmts = Vec::new();
    let mut unpack_inits = Vec::new();

    for (idx, f) in named.named.iter().enumerate() {
        let Some(f_ident) = &f.ident else {
            return quote!();
        };
        let ty_str = format_type_string(&f.ty);
        let f_ty = &f.ty;
        match extracted[idx].quantize.as_ref().unwrap() {
            ParsedQuantize::Range { bits, min, max } => {
                let min_f32 = *min as f32;
                let max_f32 = *max as f32;
                if ty_str == "[f32; 2]" {
                    total_bits += 2 * (*bits as usize);
                    pack_stmts.push(quote! {
                        writer.pack_f32_range(self.#f_ident[0], #min_f32, #max_f32, #bits);
                        writer.pack_f32_range(self.#f_ident[1], #min_f32, #max_f32, #bits);
                    });
                    unpack_inits.push(quote! {
                        #f_ident: [
                            reader.unpack_f32_range(#min_f32, #max_f32, #bits)?,
                            reader.unpack_f32_range(#min_f32, #max_f32, #bits)?,
                        ],
                    });
                } else if ty_str == "[f32; 3]" {
                    total_bits += 3 * (*bits as usize);
                    pack_stmts.push(quote! {
                        writer.pack_f32_range(self.#f_ident[0], #min_f32, #max_f32, #bits);
                        writer.pack_f32_range(self.#f_ident[1], #min_f32, #max_f32, #bits);
                        writer.pack_f32_range(self.#f_ident[2], #min_f32, #max_f32, #bits);
                    });
                    unpack_inits.push(quote! {
                        #f_ident: [
                            reader.unpack_f32_range(#min_f32, #max_f32, #bits)?,
                            reader.unpack_f32_range(#min_f32, #max_f32, #bits)?,
                            reader.unpack_f32_range(#min_f32, #max_f32, #bits)?,
                        ],
                    });
                } else if ty_str == "Vec2" || ty_str.ends_with("::Vec2") {
                    total_bits += 2 * (*bits as usize);
                    pack_stmts.push(quote! {
                        writer.pack_f32_range(self.#f_ident.x, #min_f32, #max_f32, #bits);
                        writer.pack_f32_range(self.#f_ident.y, #min_f32, #max_f32, #bits);
                    });
                    unpack_inits.push(quote! {
                        #f_ident: <#f_ty>::new(
                            reader.unpack_f32_range(#min_f32, #max_f32, #bits)?,
                            reader.unpack_f32_range(#min_f32, #max_f32, #bits)?,
                        ),
                    });
                } else if ty_str == "Vec3" || ty_str.ends_with("::Vec3") {
                    total_bits += 3 * (*bits as usize);
                    pack_stmts.push(quote! {
                        writer.pack_f32_range(self.#f_ident.x, #min_f32, #max_f32, #bits);
                        writer.pack_f32_range(self.#f_ident.y, #min_f32, #max_f32, #bits);
                        writer.pack_f32_range(self.#f_ident.z, #min_f32, #max_f32, #bits);
                    });
                    unpack_inits.push(quote! {
                        #f_ident: <#f_ty>::new(
                            reader.unpack_f32_range(#min_f32, #max_f32, #bits)?,
                            reader.unpack_f32_range(#min_f32, #max_f32, #bits)?,
                            reader.unpack_f32_range(#min_f32, #max_f32, #bits)?,
                        ),
                    });
                } else {
                    total_bits += *bits as usize;
                    pack_stmts.push(quote! {
                        writer.pack_f32_range(self.#f_ident as f32, #min_f32, #max_f32, #bits);
                    });
                    unpack_inits.push(quote! {
                        #f_ident: reader.unpack_f32_range(#min_f32, #max_f32, #bits)? as _,
                    });
                }
            }
            ParsedQuantize::SmallestThree { bits_per_comp } => {
                total_bits += 2 + 3 * (*bits_per_comp as usize);
                pack_stmts.push(quote! {
                    writer.pack_quat_smallest_three(self.#f_ident, #bits_per_comp);
                });
                unpack_inits.push(quote! {
                    #f_ident: reader.unpack_quat_smallest_three(#bits_per_comp)?,
                });
            }
        }
    }

    quote! {
        impl ::sag_sdk::QuantizeCodec for #struct_ident {
            const QUANTIZED_BITS: usize = #total_bits;

            fn pack_quantized(&self, writer: &mut ::sag_sdk::BitWriter) {
                #(#pack_stmts)*
            }

            fn unpack_quantized(reader: &mut ::sag_sdk::BitReader<'_>) -> ::core::option::Option<Self> {
                ::core::option::Option::Some(Self {
                    #(#unpack_inits)*
                })
            }
        }
    }
}

struct SagComponentArgs {
    version: u32,
    replicate_str: String,
    replicate_mode_tok: proc_macro2::TokenStream,
}

impl Parse for SagComponentArgs {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut version = 1u32;
        let mut replicate_str = String::from("None");
        let mut replicate_mode_tok = quote!(::sag_sdk::ReplicationMode::None);

        while !input.is_empty() {
            let key: Ident = input.parse()?;
            let _eq: Token![=] = input.parse()?;
            match key.to_string().as_str() {
                "version" => {
                    let lit: LitInt = input.parse()?;
                    version = lit.base10_parse()?;
                }
                "replicate" => {
                    let (val, span) = if input.peek(LitStr) {
                        let lit: LitStr = input.parse()?;
                        (lit.value(), lit.span())
                    } else {
                        let ident: Ident = input.parse()?;
                        (ident.to_string(), ident.span())
                    };
                    replicate_mode_tok = match val.as_str() {
                        "None" => quote!(::sag_sdk::ReplicationMode::None),
                        "ServerOnly" => quote!(::sag_sdk::ReplicationMode::ServerOnly),
                        "OwnerOnly" => quote!(::sag_sdk::ReplicationMode::OwnerOnly),
                        "OwnerPredicted" => quote!(::sag_sdk::ReplicationMode::OwnerPredicted),
                        "ServerAuthoritative" | "ServerAuth" => {
                            quote!(::sag_sdk::ReplicationMode::ServerAuthoritative)
                        }
                        other => {
                            return Err(syn::Error::new(
                                span,
                                format!(
                                    "invalid replication policy `{other}`; expected one of: \
                                     None, ServerOnly, OwnerOnly, OwnerPredicted, ServerAuthoritative"
                                ),
                            ));
                        }
                    };
                    replicate_str = val;
                }
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!(
                            "unknown sag_component argument `{other}`; expected `version` or `replicate`"
                        ),
                    ));
                }
            }
            if input.peek(Token![,]) {
                let _comma: Token![,] = input.parse()?;
            } else {
                break;
            }
        }

        Ok(Self {
            version,
            replicate_str,
            replicate_mode_tok,
        })
    }
}

/// Marks a struct as a Sagittarius ECS component with runtime reflection, binary field offsets,
/// and optional `QuantizeCodec` generation (`TDD-004`, `TDD-006`).
#[proc_macro_attribute]
pub fn sag_component(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(attr as SagComponentArgs);
    let mut input = parse_macro_input!(item as ItemStruct);

    let extra_derives = build_missing_derives(&input.attrs);
    append_bytemuck_crate_attr_if_needed(&mut input.attrs);
    let extracted = match extract_and_strip_field_attrs(&mut input.fields) {
        Ok(v) => v,
        Err(e) => return e.to_compile_error().into(),
    };
    let field_metas = build_field_descriptors(&input.fields);

    let ident = &input.ident;
    let has_generics = !input.generics.params.is_empty();
    let field_schemas = build_field_schemas(ident, has_generics, &input.fields, &extracted);
    let quantize_impl = maybe_build_quantize_codec(ident, has_generics, &input.fields, &extracted);

    let component_name = ident.to_string();
    let version = args.version;
    let replicate = args.replicate_str;
    let replicate_mode = args.replicate_mode_tok;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let expanded = quote! {
        #extra_derives
        #input

        impl #impl_generics ::sag_sdk::SagComponentMeta for #ident #ty_generics #where_clause {
            const COMPONENT_NAME: &'static str = #component_name;
            const SCHEMA_VERSION: u32 = #version;
            const REPLICATE_POLICY: &'static str = #replicate;
            const REPLICATION_MODE: ::sag_sdk::ReplicationMode = #replicate_mode;

            fn field_descriptors() -> ::std::vec::Vec<::sag_sdk::FieldMeta> {
                ::std::vec![#(#field_metas),*]
            }

            fn field_schemas() -> ::std::vec::Vec<::sag_sdk::FieldSchemaMeta> {
                ::std::vec![#(#field_schemas),*]
            }
        }

        #quantize_impl
    };

    TokenStream::from(expanded)
}

struct SagConfigArgs {
    path: String,
}

impl Parse for SagConfigArgs {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut path = String::new();

        while !input.is_empty() {
            let key: Ident = input.parse()?;
            let _eq: Token![=] = input.parse()?;
            match key.to_string().as_str() {
                "path" => {
                    let lit: LitStr = input.parse()?;
                    path = lit.value();
                }
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!("unknown sag_config argument `{other}`; expected `path`"),
                    ));
                }
            }
            if input.peek(Token![,]) {
                let _comma: Token![,] = input.parse()?;
            } else {
                break;
            }
        }

        Ok(Self { path })
    }
}

/// Marks a struct as a hot-reloadable Sagittarius configuration resource (`ConfigHandle(u16)` compatible).
#[proc_macro_attribute]
pub fn sag_config(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(attr as SagConfigArgs);
    let mut input = parse_macro_input!(item as ItemStruct);

    let extra_derives = build_missing_derives(&input.attrs);
    append_bytemuck_crate_attr_if_needed(&mut input.attrs);
    let extracted = match extract_and_strip_field_attrs(&mut input.fields) {
        Ok(v) => v,
        Err(e) => return e.to_compile_error().into(),
    };
    let field_metas = build_field_descriptors(&input.fields);

    let ident = &input.ident;
    let has_generics = !input.generics.params.is_empty();
    let field_schemas = build_field_schemas(ident, has_generics, &input.fields, &extracted);

    let config_name = ident.to_string();
    let config_path = args.path;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let expanded = quote! {
        #extra_derives
        #input

        impl #impl_generics ::sag_sdk::SagConfigMeta for #ident #ty_generics #where_clause {
            const CONFIG_NAME: &'static str = #config_name;
            const CONFIG_PATH: &'static str = #config_path;

            fn field_descriptors() -> ::std::vec::Vec<::sag_sdk::FieldMeta> {
                ::std::vec![#(#field_metas),*]
            }

            fn field_schemas() -> ::std::vec::Vec<::sag_sdk::FieldSchemaMeta> {
                ::std::vec![#(#field_schemas),*]
            }
        }
    };

    TokenStream::from(expanded)
}

fn parse_ident_or_str_list(input: ParseStream) -> syn::Result<Vec<String>> {
    let content;
    syn::bracketed!(content in input);
    let mut items = Vec::new();
    while !content.is_empty() {
        if content.peek(LitStr) {
            let lit: LitStr = content.parse()?;
            items.push(lit.value());
        } else {
            let path: syn::Path = content.parse()?;
            let s = quote!(#path).to_string().replace(" :: ", "::");
            items.push(s);
        }
        if content.peek(Token![,]) {
            let _comma: Token![,] = content.parse()?;
        } else {
            break;
        }
    }
    Ok(items)
}

struct SagSystemArgs {
    group: String,
    reads: Vec<String>,
    writes: Vec<String>,
    without: Vec<String>,
    before: Vec<String>,
    after: Vec<String>,
}

impl Parse for SagSystemArgs {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut group = String::from("FixedSimPlugins");
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        let mut without = Vec::new();
        let mut before = Vec::new();
        let mut after = Vec::new();

        while !input.is_empty() {
            let key: Ident = input.parse()?;
            let _eq: Token![=] = input.parse()?;
            match key.to_string().as_str() {
                "group" => {
                    if input.peek(LitStr) {
                        let lit: LitStr = input.parse()?;
                        group = lit.value();
                    } else {
                        let ident: Ident = input.parse()?;
                        group = ident.to_string();
                    }
                }
                "reads" => {
                    reads = parse_ident_or_str_list(input)?;
                }
                "writes" => {
                    writes = parse_ident_or_str_list(input)?;
                }
                "without" => {
                    without = parse_ident_or_str_list(input)?;
                }
                "before" => {
                    before = parse_ident_or_str_list(input)?;
                }
                "after" => {
                    after = parse_ident_or_str_list(input)?;
                }
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!(
                            "unknown sag_system argument `{other}`; expected `group`, `reads`, `writes`, `without`, `before`, or `after`"
                        ),
                    ));
                }
            }
            if input.peek(Token![,]) {
                let _comma: Token![,] = input.parse()?;
            } else {
                break;
            }
        }

        Ok(Self {
            group,
            reads,
            writes,
            without,
            before,
            after,
        })
    }
}

enum SliceParamKind {
    Shared(Type),
    Mutable(Type),
}

/// Checks if a function signature matches `fn(ctx: &mut SagSystemCtx, &[A], &mut [B], ...)`
/// so we can emit a zero-unsafe columnar trampoline `<fn_name>_exec_columns`.
fn try_parse_columnar_params(sig: &syn::Signature) -> Option<Vec<SliceParamKind>> {
    let mut iter = sig.inputs.iter();
    let first = iter.next()?;
    let FnArg::Typed(first_pat) = first else {
        return None;
    };
    let Type::Reference(first_ref) = &*first_pat.ty else {
        return None;
    };
    first_ref.mutability?;
    let Type::Path(ctx_path) = &*first_ref.elem else {
        return None;
    };
    let last_seg = ctx_path.path.segments.last()?;
    if last_seg.ident != "SagSystemCtx" {
        return None;
    }

    let mut cols = Vec::new();
    for arg in iter {
        let FnArg::Typed(pat_ty) = arg else {
            return None;
        };
        let Type::Reference(r) = &*pat_ty.ty else {
            return None;
        };
        let Type::Slice(slice_ty) = &*r.elem else {
            return None;
        };
        let elem_ty = (*slice_ty.elem).clone();
        if r.mutability.is_some() {
            cols.push(SliceParamKind::Mutable(elem_ty));
        } else {
            cols.push(SliceParamKind::Shared(elem_ty));
        }
    }
    Some(cols)
}

/// Marks a function as a Sagittarius gameplay system and generates `<fn_name>_descriptor() -> SystemMeta`
/// (plus `<fn_name>_exec_columns` when using the v2.0 `SagSystemCtx` columnar slice signature).
#[proc_macro_attribute]
pub fn sag_system(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(attr as SagSystemArgs);
    let input_fn = parse_macro_input!(item as ItemFn);

    let fn_ident = &input_fn.sig.ident;
    let fn_name = fn_ident.to_string();
    let desc_ident = Ident::new(&format!("{}_descriptor", fn_ident), fn_ident.span());
    let dag_desc_ident = Ident::new(&format!("{}_dag_descriptor", fn_ident), fn_ident.span());
    let vis = &input_fn.vis;
    let group = args.group;
    let reads = args.reads;
    let writes = args.writes;
    let without = args.without;
    let before = args.before;
    let after = args.after;

    let columnar_trampoline = if let Some(col_params) = try_parse_columnar_params(&input_fn.sig) {
        let exec_ident = Ident::new(&format!("{}_exec_columns", fn_ident), fn_ident.span());
        let expected_len = col_params.len();
        let mut bindings = Vec::with_capacity(expected_len);
        let mut call_args = Vec::with_capacity(expected_len);

        for (idx, kind) in col_params.into_iter().enumerate() {
            let var_ident = Ident::new(&format!("__col_{idx}"), fn_ident.span());
            match kind {
                SliceParamKind::Shared(elem_ty) => {
                    bindings.push(quote! {
                        let #var_ident: &[#elem_ty] = unsafe { cols[#idx].as_slice::<#elem_ty>(row_count) };
                    });
                    call_args.push(quote!(#var_ident));
                }
                SliceParamKind::Mutable(elem_ty) => {
                    bindings.push(quote! {
                        let #var_ident: &mut [#elem_ty] = unsafe { cols[#idx].as_slice_mut::<#elem_ty>(row_count) };
                    });
                    call_args.push(quote!(#var_ident));
                }
            }
        }

        quote! {
            #[allow(dead_code)]
            #vis fn #exec_ident(
                ctx: &mut ::sag_sdk::SagSystemCtx<'_>,
                cols: &mut [::sag_sdk::RawColBorrow],
            ) {
                assert_eq!(
                    cols.len(),
                    #expected_len,
                    "column count mismatch invoking system `{}`",
                    #fn_name
                );
                ::sag_sdk::assert_disjoint_mut_borrows(cols);
                let row_count = ctx.len();
                #(#bindings)*
                #fn_ident(ctx, #(#call_args),*);
            }
        }
    } else {
        quote!()
    };

    let expanded = quote! {
        #input_fn

        #[allow(dead_code)]
        #vis fn #desc_ident() -> ::sag_sdk::SystemMeta {
            ::sag_sdk::SystemMeta {
                name: #fn_name,
                group: #group,
                reads: &[#(#reads),*],
                writes: &[#(#writes),*],
            }
        }

        #[allow(dead_code)]
        #vis fn #dag_desc_ident() -> ::sag_sdk::SystemDagMeta {
            ::sag_sdk::SystemDagMeta {
                name: #fn_name,
                group: #group,
                reads: &[#(#reads),*],
                writes: &[#(#writes),*],
                without: &[#(#without),*],
                before: &[#(#before),*],
                after: &[#(#after),*],
            }
        }

        #columnar_trampoline
    };

    TokenStream::from(expanded)
}

struct SagPluginArgs {
    name: Option<String>,
    version: Option<String>,
}

impl Parse for SagPluginArgs {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut name = None;
        let mut version = None;

        while !input.is_empty() {
            let key: Ident = input.parse()?;
            let _eq: Token![=] = input.parse()?;
            match key.to_string().as_str() {
                "name" => {
                    let lit: LitStr = input.parse()?;
                    name = Some(lit.value());
                }
                "version" => {
                    let lit: LitStr = input.parse()?;
                    version = Some(lit.value());
                }
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!(
                            "unknown sag_plugin argument `{other}`; expected `name` or `version`"
                        ),
                    ));
                }
            }
            if input.peek(Token![,]) {
                let _comma: Token![,] = input.parse()?;
            } else {
                break;
            }
        }

        Ok(Self { name, version })
    }
}

/// Marks a plugin entry struct cleanly and implements `sag_sdk::SagPluginMeta`.
#[proc_macro_attribute]
pub fn sag_plugin(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(attr as SagPluginArgs);
    let input = parse_macro_input!(item as ItemStruct);

    let ident = &input.ident;
    let plugin_name = args.name.unwrap_or_else(|| ident.to_string());
    let plugin_version = args.version.unwrap_or_else(|| String::from("0.1.0"));
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let expanded = quote! {
        #input

        impl #impl_generics ::sag_sdk::SagPluginMeta for #ident #ty_generics #where_clause {
            const PLUGIN_NAME: &'static str = #plugin_name;
            const PLUGIN_VERSION: &'static str = #plugin_version;
        }
    };

    TokenStream::from(expanded)
}
