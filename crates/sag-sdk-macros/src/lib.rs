//! Procedural macros for the Sagittarius Engine gameplay SDK (`sag-sdk`).
//!
//! Provides ergonomic, lifetime-free attribute macros per TDD-004:
//! - `#[sag_component(version = 1, replicate = "OwnerPredicted")]`
//! - `#[sag_config(path = "configs/dash.ron")]`
//! - `#[sag_system(group = "FixedSimPlugins", reads = [...], writes = [...])]`
//! - `#[sag_plugin]`

use proc_macro::TokenStream;
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::{parse_macro_input, Attribute, Fields, Ident, ItemFn, ItemStruct, LitInt, LitStr, Token};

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

/// Strips helper field attributes such as `#[range(...)]` so downstream rustc accepts the struct.
fn strip_helper_field_attrs(fields: &mut Fields) {
    match fields {
        Fields::Named(named) => {
            for field in &mut named.named {
                field.attrs.retain(|attr| !attr.path().is_ident("range"));
            }
        }
        Fields::Unnamed(unnamed) => {
            for field in &mut unnamed.unnamed {
                field.attrs.retain(|attr| !attr.path().is_ident("range"));
            }
        }
        Fields::Unit => {}
    }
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

struct SagComponentArgs {
    version: u32,
    replicate: String,
}

impl Parse for SagComponentArgs {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut version = 1u32;
        let mut replicate = String::from("None");

        while !input.is_empty() {
            let key: Ident = input.parse()?;
            let _eq: Token![=] = input.parse()?;
            match key.to_string().as_str() {
                "version" => {
                    let lit: LitInt = input.parse()?;
                    version = lit.base10_parse()?;
                }
                "replicate" => {
                    if input.peek(LitStr) {
                        let lit: LitStr = input.parse()?;
                        replicate = lit.value();
                    } else {
                        let ident: Ident = input.parse()?;
                        replicate = ident.to_string();
                    }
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

        Ok(Self { version, replicate })
    }
}

/// Marks a struct as a Sagittarius ECS component with runtime reflection metadata.
///
/// Automatically derives `Clone`, `Debug`, `serde::Serialize`, and `serde::Deserialize`
/// (when not already present) and implements `sag_sdk::SagComponentMeta`.
///
/// # Example
/// ```ignore
/// #[sag_component(version = 1, replicate = "OwnerPredicted")]
/// pub struct DashState {
///     pub remaining_cd: f32,
///     pub active_timer: f32,
/// }
/// ```
#[proc_macro_attribute]
pub fn sag_component(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(attr as SagComponentArgs);
    let mut input = parse_macro_input!(item as ItemStruct);

    let extra_derives = build_missing_derives(&input.attrs);
    strip_helper_field_attrs(&mut input.fields);
    let field_metas = build_field_descriptors(&input.fields);

    let ident = &input.ident;
    let component_name = ident.to_string();
    let version = args.version;
    let replicate = args.replicate;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let expanded = quote! {
        #extra_derives
        #input

        impl #impl_generics ::sag_sdk::SagComponentMeta for #ident #ty_generics #where_clause {
            const COMPONENT_NAME: &'static str = #component_name;
            const SCHEMA_VERSION: u32 = #version;
            const REPLICATE_POLICY: &'static str = #replicate;

            fn field_descriptors() -> ::std::vec::Vec<::sag_sdk::FieldMeta> {
                ::std::vec![#(#field_metas),*]
            }
        }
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

/// Marks a struct as a hot-reloadable Sagittarius configuration resource.
///
/// Automatically derives `Clone`, `Debug`, `serde::Serialize`, and `serde::Deserialize`
/// (when not already present), strips optional `#[range(...)]` field annotations, and
/// implements `sag_sdk::SagConfigMeta`.
///
/// # Example
/// ```ignore
/// #[sag_config(path = "configs/dash.ron")]
/// pub struct DashConfig {
///     #[range(5.0..40.0)] pub impulse_speed: f32,
///     #[range(0.1..5.0)]  pub cooldown_sec: f32,
/// }
/// ```
#[proc_macro_attribute]
pub fn sag_config(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(attr as SagConfigArgs);
    let mut input = parse_macro_input!(item as ItemStruct);

    let extra_derives = build_missing_derives(&input.attrs);
    strip_helper_field_attrs(&mut input.fields);
    let field_metas = build_field_descriptors(&input.fields);

    let ident = &input.ident;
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
}

impl Parse for SagSystemArgs {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut group = String::from("FixedSimPlugins");
        let mut reads = Vec::new();
        let mut writes = Vec::new();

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
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!(
                            "unknown sag_system argument `{other}`; expected `group`, `reads`, or `writes`"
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
        })
    }
}

/// Marks a function as a Sagittarius gameplay system and generates a companion
/// `<fn_name>_descriptor() -> sag_sdk::SystemMeta` metadata function.
///
/// # Example
/// ```ignore
/// #[sag_system(group = "FixedSimPlugins", reads = [DashConfig, InputState], writes = [DashState, Velocity])]
/// pub fn tick_dash(rows: &mut [EntityBatchRow]) { ... }
/// ```
#[proc_macro_attribute]
pub fn sag_system(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(attr as SagSystemArgs);
    let input_fn = parse_macro_input!(item as ItemFn);

    let fn_ident = &input_fn.sig.ident;
    let fn_name = fn_ident.to_string();
    let desc_ident = Ident::new(&format!("{}_descriptor", fn_ident), fn_ident.span());
    let vis = &input_fn.vis;
    let group = args.group;
    let reads = args.reads;
    let writes = args.writes;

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
///
/// # Example
/// ```ignore
/// #[sag_plugin]
/// #[derive(Default)]
/// pub struct PlayerDashPlugin;
/// ```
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
