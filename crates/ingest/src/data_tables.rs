//! Zero-copy tree-sitter `included_ranges` exclusion for giant (`>= pipeline::MIN_LPT_BYTES`)
//! pure static data tables across all 31 programming/scripting/functional/HCL grammars in
//! Vorpal (with all 49 `SupportLang` variants exhaustively classified).
//!
//! Why this exists: generated parser tables (`tree-sitter-*/src/parser.c`, ANTLR/JFlex/Happy
//! tables), Unicode/CJK/ICU lookup tables (`unicodedata_db.h`, `golang.org/x/text/unicode/tables.go`,
//! `unicode-normalization`, `idna/uts46data.py`), firmware/RF calibration blobs, and static
//! emoji/i18n/doc maps expand ~40× into multi-GiB CSTs and millions of garbage refs while
//! containing zero code definitions. Excluding the container interior via tree-sitter's native
//! `set_included_ranges` skips those bytes in O(1) with zero source copy, while every
//! surrounding AST node retains its exact byte offset and `(row, column)` in the unmodified
//! source buffer.
//!
//! Safety invariants (per-language `TableProfile`, derived strictly from each grammar's spec):
//! - Threshold is `crate::pipeline::MIN_LPT_BYTES` (128 KiB), the pipeline's existing
//!   large-file scheduling boundary.
//! - Comments, strings, raw strings, triple-quoted strings, char literals (lifetime- and
//!   prime/transpose-safe for Rust/Julia/Haskell/OCaml), and preprocessor directives are
//!   skipped lexically.
//! - Every excluded interior must have balanced delimiters, zero statements (`;` except OCaml's
//!   list/array element separator), zero preprocessor directives (`#` in C-family/C#), zero
//!   lambdas/closures/methods (`){`, `]{`, `|{`, `=>`/`->`, `:=`), zero string interpolations,
//!   and zero language definition/control keywords, leaving a grammar-valid empty container.

use vorpal_core::tree_sitter::{TSPoint, TSRange};
use vorpal_lang_registry::SgLang;
use vorpal_language::SupportLang;

#[derive(Clone, Copy)]
enum CommentStyle {
  /// `//` line (optionally with `\` splice in C/C++/ObjC) + non-nested `/* ... */`.
  CStyle { backslash_splice: bool },
  /// `//` line + nested `/* ... /* ... */ ... */` (Rust, Swift, Kotlin, Scala).
  CStyleNested,
  /// `//` line only (Zig).
  SlashLineOnly,
  /// `//` line, `#` line, and non-nested `/* ... */` (PHP, HCL).
  SlashHashBlock,
  /// `#` line and non-nested `/* ... */` (Nix).
  HashAndCBlock,
  /// `#` line only (Python, Ruby, Elixir, Bash, Perl, R).
  HashLineOnly,
  /// `#` line + nested `#= ... =#` (Julia).
  JuliaStyle,
  /// `#` line + `<# ... #>` block (PowerShell).
  PowerShellStyle,
  /// `%` line only (Erlang).
  PercentLineOnly,
  /// `--` line + `--[=[...]=]` long block comments (Lua).
  LuaStyle,
  /// `--` line + nested `{- ... -}` block comments (Haskell).
  HaskellStyle,
  /// Nested `(* ... *)` block comments (OCaml).
  OCamlStyle,
}

#[derive(Clone, Copy)]
enum StringFlavor {
  /// `"..."` and `'...'` with `\` escapes (C, ObjC, PHP, Solidity, Erlang, R).
  Standard,
  /// Standard + C++ `R"delim(...)delim"` raw strings.
  Cpp,
  /// `"..."`, `r#"..."#`/`br#"..."#`/`cr#"..."#`, and lifetime-safe `'x'` char literals.
  Rust,
  /// `"..."`, `'...'`, `"""..."""`, `'''...'''`; aborts on `f"`/`F"`/`f'`/`F'` inside tables.
  Python,
  /// `"..."`, `'...'`, and `` `...` `` template literals (aborts on `` ` `` inside tables).
  JsTs,
  /// `"..."`, `'...'`, and raw backtick `` `...` `` strings (no `\` escapes).
  Go,
  /// `"..."`, `'...'`, and `"""..."""` text blocks (Java).
  Java,
  /// `"..."`, `'...'`, verbatim `@"..."` (`""` escape), and raw `"""..."""` (C#).
  CSharp,
  /// `"..."`, `'...'`, and `\\` multiline line-raw strings (Zig).
  Zig,
  /// `"..."` and `"""..."""` (no `'...'`); aborts on `\(` interpolation inside tables.
  Swift,
  /// `"..."`, `'...'`, `"""..."""`, `'''...'''`, and raw `r"..."`/`r'...'` (Dart).
  Dart,
  /// `"..."`, `'...'`; aborts on `#{` interpolation inside `"..."` inside tables (Ruby).
  Ruby,
  /// `"..."`, `'...'`, and `[=[...]=]` long bracket strings (Lua).
  Lua,
  /// `"..."`, `'...'`, `"""..."""`; aborts on `#{` interpolation inside `"..."` (Elixir).
  Elixir,
  /// `"..."`, `"""..."""`, and transpose-safe `'x'` char literals (Julia).
  Julia,
  /// `"..."` (`\` escape, aborts on `$`/`` ` `` inside table) and verbatim `'...'` (Bash).
  Bash,
  /// `"..."` and prime-safe `'x'` char literals (Haskell).
  Haskell,
  /// `"..."`, `"""..."""`, `'...'`; aborts on `$` interpolation inside tables (Kotlin).
  Kotlin,
  /// `"..."`, `"""..."""`, and symbol-safe `'x'` char literals (Scala).
  Scala,
  /// `"..."`, `{|...|}` quoted strings, and prime/typevar-safe `'x'` (OCaml).
  OCaml,
  /// `"..."` and `''...''` indented strings; aborts on `${` inside tables (Nix).
  Nix,
  /// `'...'` (raw with `\'`/`\\`) and `"..."` (aborts on `$`/`@` inside tables) (Perl).
  Perl,
  /// `'...'` (`''` escape) and `"..."` (`` ` `` escape; aborts on `$` inside tables) (PowerShell).
  PowerShell,
  /// `"..."`; aborts on `${` / `%{` template interpolation inside tables (HCL).
  Hcl,
}

#[derive(Clone, Copy)]
enum PrefixOpener {
  None,
  /// Rust `&[` (`static T: &[u16] = &[ ... ];`).
  RustRefBracket,
  /// Objective-C `@[` and `@{`.
  ObjcAt,
  /// Elixir `%{`.
  ElixirPercentBrace,
  /// Erlang `#{`.
  ErlangHashBrace,
  /// Dart `const [` and `const {`.
  DartConst,
  /// Zig `.{` and `[...]Type{`.
  ZigComposite,
  /// Go composite literal `<type>{` (`[]T{`, `[...]T{`, `[N]T{`, `map[K]V{`).
  GoComposite,
  /// Java / C# array creation `new <type>[] {` (requires `]` before `{` so anonymous
  /// classes `new Foo() { ... }` are never matched).
  NewArrayBrace,
  /// PowerShell `@(` array literal.
  PowerShellAtParen,
  /// Stdlib collection factory literal `<name>(` (Kotlin `intArrayOf(`, Scala `Array(`, R `c(`).
  NamedCallParen(&'static [&'static [u8]]),
}

#[derive(Clone, Copy)]
enum TrailerStyle {
  /// Semicolon- or comma-terminated (`;`, `,`).
  SemiOrComma,
  /// Newline / ASI / expression-terminated (`\n`, `\r`, `;`, `,`, `)`, EOF, plus optional
  /// TS `as const`, Ruby `.freeze`, or Erlang `.`).
  NewlineOrExpr {
    allow_as_const: bool,
    allow_freeze: bool,
    allow_dot: bool,
  },
}

#[derive(Clone, Copy)]
struct TableProfile {
  comments: CommentStyle,
  strings: StringFlavor,
  /// Skip line-start `#` directives in outer scan and abort on `#` inside tables (C/C++/ObjC/C#).
  hash_preprocessor: bool,
  /// Direct opening delimiters accepted immediately after trigger (`=` / `<-` / `->`).
  direct_openers: &'static [u8],
  prefix_opener: PrefixOpener,
  trailer: TrailerStyle,
  /// Allow `;` inside the table (OCaml list/array element separator).
  allow_semicolon_inside: bool,
  /// Support OCaml `[| ... |]` arrays (leaving `[||]`).
  allow_ocaml_array: bool,
  /// Also trigger on `<-` (R assignment) or `->` (Erlang function clause `tbl() -> [ ... ].`).
  allow_r_assign: bool,
  allow_erlang_arrow: bool,
  /// Also trigger on Elixir module attribute `@ident [` / `@ident %{`.
  allow_elixir_attr: bool,
  forbid_fat_arrow: bool,
  forbid_thin_arrow: bool,
  forbid_pipe_brace: bool,
  /// Extra single-byte forbidden tokens inside the container (e.g. `{`/`}` for Kotlin/Scala/R/Bash/PS,
  /// `\` for Haskell lambdas, `:` for Nix lambdas, `|`/`&`/`$` for Bash).
  forbid_extra_bytes: &'static [u8],
  forbid_keywords: &'static [&'static [u8]],
}

const fn base_profile(comments: CommentStyle, strings: StringFlavor) -> TableProfile {
  TableProfile {
    comments,
    strings,
    hash_preprocessor: false,
    direct_openers: b"",
    prefix_opener: PrefixOpener::None,
    trailer: TrailerStyle::SemiOrComma,
    allow_semicolon_inside: false,
    allow_ocaml_array: false,
    allow_r_assign: false,
    allow_erlang_arrow: false,
    allow_elixir_attr: false,
    forbid_fat_arrow: false,
    forbid_thin_arrow: false,
    forbid_pipe_brace: false,
    forbid_extra_bytes: b"",
    forbid_keywords: &[],
  }
}

/// Exhaustive classification of ALL 49 `SupportLang` variants:
/// - 31 programming / scripting / functional / HCL grammars carry a grammar-verified `TableProfile`.
/// - 18 markup / data-serialization / schema-IDL / build-recipe grammars return `None` because
///   their keys/rules ARE the extracted outline or they have no static data-table literal syntax.
fn profile_for(lang: SupportLang) -> Option<TableProfile> {
  match lang {
    SupportLang::C => Some(TableProfile {
      hash_preprocessor: true,
      direct_openers: b"{",
      ..base_profile(CommentStyle::CStyle { backslash_splice: true }, StringFlavor::Standard)
    }),
    SupportLang::Cpp => Some(TableProfile {
      hash_preprocessor: true,
      direct_openers: b"{",
      ..base_profile(CommentStyle::CStyle { backslash_splice: true }, StringFlavor::Cpp)
    }),
    SupportLang::ObjectiveC => Some(TableProfile {
      hash_preprocessor: true,
      direct_openers: b"{",
      prefix_opener: PrefixOpener::ObjcAt,
      ..base_profile(CommentStyle::CStyle { backslash_splice: true }, StringFlavor::Standard)
    }),
    SupportLang::Rust => Some(TableProfile {
      direct_openers: b"[",
      prefix_opener: PrefixOpener::RustRefBracket,
      forbid_fat_arrow: true,
      forbid_thin_arrow: true,
      forbid_pipe_brace: true,
      forbid_keywords: &[
        b"fn", b"impl", b"trait", b"struct", b"enum", b"mod", b"return", b"async", b"move",
        b"loop", b"while", b"for", b"match",
      ],
      ..base_profile(CommentStyle::CStyleNested, StringFlavor::Rust)
    }),
    SupportLang::Python => Some(TableProfile {
      direct_openers: b"[({",
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_keywords: &[b"def", b"class", b"lambda", b"yield", b"await", b"return", b"import"],
      ..base_profile(CommentStyle::HashLineOnly, StringFlavor::Python)
    }),
    SupportLang::JavaScript => Some(TableProfile {
      direct_openers: b"[{",
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_fat_arrow: true,
      forbid_keywords: &[b"function", b"class", b"return", b"yield", b"await"],
      ..base_profile(CommentStyle::CStyle { backslash_splice: false }, StringFlavor::JsTs)
    }),
    SupportLang::TypeScript | SupportLang::Tsx => Some(TableProfile {
      direct_openers: b"[{",
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: true,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_fat_arrow: true,
      forbid_keywords: &[b"function", b"class", b"return", b"yield", b"await"],
      ..base_profile(CommentStyle::CStyle { backslash_splice: false }, StringFlavor::JsTs)
    }),
    SupportLang::Go => Some(TableProfile {
      prefix_opener: PrefixOpener::GoComposite,
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_keywords: &[
        b"func", b"return", b"defer", b"go", b"if", b"for", b"switch", b"select", b"struct",
        b"interface", b"type", b"chan",
      ],
      ..base_profile(CommentStyle::CStyle { backslash_splice: false }, StringFlavor::Go)
    }),
    SupportLang::Java => Some(TableProfile {
      direct_openers: b"{",
      prefix_opener: PrefixOpener::NewArrayBrace,
      forbid_thin_arrow: true,
      forbid_keywords: &[
        b"class", b"interface", b"enum", b"return", b"void", b"for", b"while", b"switch", b"try",
      ],
      ..base_profile(CommentStyle::CStyle { backslash_splice: false }, StringFlavor::Java)
    }),
    SupportLang::CSharp => Some(TableProfile {
      hash_preprocessor: true,
      direct_openers: b"{[",
      prefix_opener: PrefixOpener::NewArrayBrace,
      forbid_fat_arrow: true,
      forbid_keywords: &[
        b"class", b"struct", b"interface", b"enum", b"delegate", b"return", b"for", b"foreach",
        b"while", b"switch",
      ],
      ..base_profile(CommentStyle::CStyle { backslash_splice: false }, StringFlavor::CSharp)
    }),
    SupportLang::Zig => Some(TableProfile {
      prefix_opener: PrefixOpener::ZigComposite,
      forbid_keywords: &[
        b"fn", b"struct", b"enum", b"union", b"return", b"while", b"for", b"switch",
      ],
      ..base_profile(CommentStyle::SlashLineOnly, StringFlavor::Zig)
    }),
    SupportLang::Swift => Some(TableProfile {
      direct_openers: b"[",
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_thin_arrow: true,
      forbid_keywords: &[
        b"func", b"class", b"struct", b"enum", b"protocol", b"return", b"while", b"for", b"switch",
        b"guard",
      ],
      ..base_profile(CommentStyle::CStyleNested, StringFlavor::Swift)
    }),
    SupportLang::Dart => Some(TableProfile {
      direct_openers: b"[{",
      prefix_opener: PrefixOpener::DartConst,
      forbid_fat_arrow: true,
      forbid_keywords: &[
        b"class", b"mixin", b"enum", b"return", b"void", b"for", b"while", b"switch", b"async",
      ],
      ..base_profile(CommentStyle::CStyle { backslash_splice: false }, StringFlavor::Dart)
    }),
    SupportLang::Php => Some(TableProfile {
      direct_openers: b"[",
      forbid_keywords: &[
        b"function", b"fn", b"class", b"interface", b"trait", b"return", b"for", b"foreach",
        b"while", b"switch",
      ],
      ..base_profile(CommentStyle::SlashHashBlock, StringFlavor::Standard)
    }),
    SupportLang::Ruby => Some(TableProfile {
      direct_openers: b"[{",
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: true,
        allow_dot: false,
      },
      forbid_thin_arrow: true,
      forbid_keywords: &[
        b"def", b"class", b"module", b"lambda", b"proc", b"do", b"end", b"return",
      ],
      ..base_profile(CommentStyle::HashLineOnly, StringFlavor::Ruby)
    }),
    SupportLang::Lua => Some(TableProfile {
      direct_openers: b"{",
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_keywords: &[b"function", b"return", b"end", b"local", b"for", b"while", b"repeat"],
      ..base_profile(CommentStyle::LuaStyle, StringFlavor::Lua)
    }),
    SupportLang::Elixir => Some(TableProfile {
      direct_openers: b"[",
      prefix_opener: PrefixOpener::ElixirPercentBrace,
      allow_elixir_attr: true,
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_thin_arrow: true,
      forbid_keywords: &[b"fn", b"def", b"defp", b"defmodule", b"defmacro", b"do", b"end"],
      ..base_profile(CommentStyle::HashLineOnly, StringFlavor::Elixir)
    }),
    SupportLang::Julia => Some(TableProfile {
      direct_openers: b"[",
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_thin_arrow: true,
      forbid_keywords: &[
        b"function", b"struct", b"module", b"macro", b"return", b"do", b"end", b"for", b"while",
      ],
      ..base_profile(CommentStyle::JuliaStyle, StringFlavor::Julia)
    }),
    SupportLang::Solidity => Some(TableProfile {
      direct_openers: b"[",
      forbid_keywords: &[
        b"function", b"contract", b"library", b"interface", b"struct", b"enum", b"return", b"for",
        b"while",
      ],
      ..base_profile(CommentStyle::CStyle { backslash_splice: false }, StringFlavor::Standard)
    }),
    SupportLang::Bash => Some(TableProfile {
      direct_openers: b"(",
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_extra_bytes: b"|&{}$`",
      forbid_keywords: &[
        b"function", b"case", b"for", b"while", b"until", b"if", b"then", b"fi", b"do", b"done",
      ],
      ..base_profile(CommentStyle::HashLineOnly, StringFlavor::Bash)
    }),
    SupportLang::Erlang => Some(TableProfile {
      direct_openers: b"[{",
      prefix_opener: PrefixOpener::ErlangHashBrace,
      allow_erlang_arrow: true,
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: true,
      },
      forbid_thin_arrow: true,
      forbid_keywords: &[
        b"fun", b"case", b"of", b"receive", b"try", b"catch", b"if", b"begin", b"end",
      ],
      ..base_profile(CommentStyle::PercentLineOnly, StringFlavor::Standard)
    }),
    SupportLang::Haskell => Some(TableProfile {
      direct_openers: b"[",
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_fat_arrow: true,
      forbid_thin_arrow: true,
      forbid_extra_bytes: b"\\",
      forbid_keywords: &[
        b"let", b"in", b"where", b"case", b"of", b"do", b"data", b"type", b"newtype", b"class",
        b"instance", b"module", b"import",
      ],
      ..base_profile(CommentStyle::HaskellStyle, StringFlavor::Haskell)
    }),
    SupportLang::Kotlin => Some(TableProfile {
      prefix_opener: PrefixOpener::NamedCallParen(&[
        b"arrayOf",
        b"intArrayOf",
        b"byteArrayOf",
        b"shortArrayOf",
        b"longArrayOf",
        b"charArrayOf",
        b"floatArrayOf",
        b"doubleArrayOf",
        b"booleanArrayOf",
        b"uintArrayOf",
        b"ushortArrayOf",
        b"ubyteArrayOf",
        b"ulongArrayOf",
        b"listOf",
        b"mutableListOf",
        b"mapOf",
        b"mutableMapOf",
        b"setOf",
      ]),
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_thin_arrow: true,
      forbid_extra_bytes: b"{}",
      forbid_keywords: &[
        b"fun", b"class", b"object", b"interface", b"return", b"when", b"for", b"while", b"if",
        b"try",
      ],
      ..base_profile(CommentStyle::CStyleNested, StringFlavor::Kotlin)
    }),
    SupportLang::Scala => Some(TableProfile {
      prefix_opener: PrefixOpener::NamedCallParen(&[
        b"Array",
        b"IArray",
        b"Seq",
        b"IndexedSeq",
        b"Vector",
        b"List",
        b"Map",
        b"Set",
      ]),
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_fat_arrow: true,
      forbid_extra_bytes: b"{}",
      forbid_keywords: &[
        b"def", b"class", b"trait", b"object", b"return", b"match", b"for", b"while", b"if",
        b"try",
      ],
      ..base_profile(CommentStyle::CStyleNested, StringFlavor::Scala)
    }),
    SupportLang::OCaml => Some(TableProfile {
      direct_openers: b"[",
      allow_semicolon_inside: true,
      allow_ocaml_array: true,
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_thin_arrow: true,
      forbid_keywords: &[
        b"fun", b"function", b"let", b"in", b"match", b"with", b"module", b"struct", b"sig",
        b"type", b"val", b"begin", b"end", b"if", b"then", b"for", b"while", b"try",
      ],
      ..base_profile(CommentStyle::OCamlStyle, StringFlavor::OCaml)
    }),
    SupportLang::Nix => Some(TableProfile {
      direct_openers: b"[",
      forbid_extra_bytes: b":",
      forbid_keywords: &[
        b"let", b"in", b"with", b"rec", b"inherit", b"import", b"if", b"then", b"else",
      ],
      ..base_profile(CommentStyle::HashAndCBlock, StringFlavor::Nix)
    }),
    SupportLang::Perl => Some(TableProfile {
      direct_openers: b"([{",
      forbid_keywords: &[
        b"sub", b"package", b"my", b"our", b"local", b"return", b"eval", b"do", b"use",
        b"require", b"for", b"foreach", b"while", b"if",
      ],
      ..base_profile(CommentStyle::HashLineOnly, StringFlavor::Perl)
    }),
    SupportLang::PowerShell => Some(TableProfile {
      prefix_opener: PrefixOpener::PowerShellAtParen,
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_extra_bytes: b"{}",
      forbid_keywords: &[
        b"function", b"filter", b"class", b"enum", b"return", b"for", b"foreach", b"while",
        b"switch", b"if",
      ],
      ..base_profile(CommentStyle::PowerShellStyle, StringFlavor::PowerShell)
    }),
    SupportLang::R => Some(TableProfile {
      prefix_opener: PrefixOpener::NamedCallParen(&[b"c", b"list"]),
      allow_r_assign: true,
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_extra_bytes: b"{}",
      forbid_keywords: &[b"function", b"return", b"for", b"while", b"repeat", b"if"],
      ..base_profile(CommentStyle::HashLineOnly, StringFlavor::Standard)
    }),
    SupportLang::Hcl => Some(TableProfile {
      direct_openers: b"[{",
      trailer: TrailerStyle::NewlineOrExpr {
        allow_as_const: false,
        allow_freeze: false,
        allow_dot: false,
      },
      forbid_keywords: &[
        b"for", b"resource", b"module", b"data", b"variable", b"output", b"locals", b"provider",
      ],
      ..base_profile(CommentStyle::SlashHashBlock, StringFlavor::Hcl)
    }),

    // Non-code-table grammars (explicitly enumerated — no catch-all `_` so new grammars force a decision):
    // - Data serialization / markup / doc formats where keys/headings/selectors ARE the outline:
    SupportLang::Json
    | SupportLang::Yaml
    | SupportLang::Toml
    | SupportLang::Xml
    | SupportLang::Ini
    | SupportLang::Markdown
    | SupportLang::Css
    | SupportLang::JsDoc
    // - Markup hosts (embedded `<script>` blocks parse via JS/TS injections):
    | SupportLang::Html
    | SupportLang::Vue
    | SupportLang::Svelte
    | SupportLang::Astro
    // - Schema IDLs / query / build-recipe languages without static literal table containers:
    | SupportLang::GraphQL
    | SupportLang::Proto
    | SupportLang::Sql
    | SupportLang::Dockerfile
    | SupportLang::Make
    | SupportLang::CMake => None,
  }
}

/// Compute tree-sitter `included_ranges` that skip giant (`>= pipeline::MIN_LPT_BYTES`) pure
/// static data tables in `source`, returning `None` when no qualifying table exists or the
/// language has no static-table profile.
pub(crate) fn static_data_table_included_ranges(
  lang: SgLang,
  source: &str,
) -> Option<Vec<TSRange>> {
  let SgLang::Builtin(builtin) = lang else {
    return None;
  };
  let profile = profile_for(builtin)?;
  static_data_table_included_ranges_with_min(profile, source, crate::pipeline::MIN_LPT_BYTES as usize)
}

#[inline]
fn is_ident_byte(b: u8) -> bool {
  b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_ident_start(b: u8) -> bool {
  b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
fn is_horiz_ws(b: u8) -> bool {
  matches!(b, b' ' | b'\t' | 0x0b | 0x0c)
}

#[inline]
fn is_ws(b: u8) -> bool {
  matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

#[inline]
fn matching_close(open: u8) -> u8 {
  match open {
    b'{' => b'}',
    b'[' => b']',
    b'(' => b')',
    _ => unreachable!("only container openers are passed"),
  }
}

#[inline]
fn advance_ts_point(
  bytes: &[u8],
  pos: &mut usize,
  row: &mut usize,
  col: &mut usize,
  target: usize,
) -> TSPoint {
  let slice = &bytes[*pos..target];
  let nl = slice.iter().filter(|&&b| b == b'\n').count();
  if nl == 0 {
    *col += slice.len();
  } else {
    *row += nl;
    let last_nl = slice.iter().rposition(|&b| b == b'\n').expect("nl > 0");
    *col = slice.len() - 1 - last_nl;
  }
  *pos = target;
  TSPoint::new(*row, *col)
}

// ---- Comment skippers ---------------------------------------------------------------------

fn skip_to_eol(bytes: &[u8], mut i: usize, backslash_splice: bool) -> usize {
  let n = bytes.len();
  while i < n {
    if backslash_splice && bytes[i] == b'\\' && i + 1 < n {
      if bytes[i + 1] == b'\n' {
        i += 2;
        continue;
      }
      if bytes[i + 1] == b'\r' && i + 2 < n && bytes[i + 2] == b'\n' {
        i += 3;
        continue;
      }
    }
    if bytes[i] == b'\n' {
      return i + 1;
    }
    i += 1;
  }
  n
}

fn skip_delimited_block_comment(
  bytes: &[u8],
  mut i: usize,
  open: [u8; 2],
  close: [u8; 2],
  nested: bool,
) -> Option<usize> {
  let n = bytes.len();
  let mut depth = 1usize;
  while i + 1 < n {
    if nested && bytes[i] == open[0] && bytes[i + 1] == open[1] {
      depth += 1;
      i += 2;
      continue;
    }
    if bytes[i] == close[0] && bytes[i + 1] == close[1] {
      depth -= 1;
      i += 2;
      if depth == 0 {
        return Some(i);
      }
      continue;
    }
    i += 1;
  }
  None
}

fn try_skip_lua_long_bracket(bytes: &[u8], i: usize) -> Option<Option<usize>> {
  let n = bytes.len();
  if bytes.get(i) != Some(&b'[') {
    return None;
  }
  let mut j = i + 1;
  while j < n && bytes[j] == b'=' {
    j += 1;
  }
  if bytes.get(j) != Some(&b'[') {
    return None;
  }
  let eqs = j - (i + 1);
  let mut k = j + 1;
  while k < n {
    if bytes[k] == b']' {
      let mut m = k + 1;
      while m < n && m - (k + 1) < eqs && bytes[m] == b'=' {
        m += 1;
      }
      if m - (k + 1) == eqs && bytes.get(m) == Some(&b']') {
        return Some(Some(m + 1));
      }
    }
    k += 1;
  }
  Some(None)
}

fn try_skip_comment(
  bytes: &[u8],
  i: usize,
  style: CommentStyle,
) -> Option<Result<(usize, bool), ()>> {
  let n = bytes.len();
  let b = *bytes.get(i)?;
  let next_b = bytes.get(i + 1).copied();
  match style {
    CommentStyle::CStyle { backslash_splice } => {
      if b == b'/' && next_b == Some(b'/') {
        return Some(Ok((skip_to_eol(bytes, i + 2, backslash_splice), true)));
      }
      if b == b'/' && next_b == Some(b'*') {
        return Some(
          skip_delimited_block_comment(bytes, i + 2, *b"/*", *b"*/", false)
            .map(|e| (e, false))
            .ok_or(()),
        );
      }
    }
    CommentStyle::CStyleNested => {
      if b == b'/' && next_b == Some(b'/') {
        return Some(Ok((skip_to_eol(bytes, i + 2, false), true)));
      }
      if b == b'/' && next_b == Some(b'*') {
        return Some(
          skip_delimited_block_comment(bytes, i + 2, *b"/*", *b"*/", true)
            .map(|e| (e, false))
            .ok_or(()),
        );
      }
    }
    CommentStyle::SlashLineOnly => {
      if b == b'/' && next_b == Some(b'/') {
        return Some(Ok((skip_to_eol(bytes, i + 2, false), true)));
      }
    }
    CommentStyle::SlashHashBlock => {
      if b == b'/' && next_b == Some(b'/') {
        return Some(Ok((skip_to_eol(bytes, i + 2, false), true)));
      }
      if b == b'/' && next_b == Some(b'*') {
        return Some(
          skip_delimited_block_comment(bytes, i + 2, *b"/*", *b"*/", false)
            .map(|e| (e, false))
            .ok_or(()),
        );
      }
      if b == b'#' && next_b != Some(b'[') {
        return Some(Ok((skip_to_eol(bytes, i + 1, false), true)));
      }
    }
    CommentStyle::HashAndCBlock => {
      if b == b'#' {
        return Some(Ok((skip_to_eol(bytes, i + 1, false), true)));
      }
      if b == b'/' && next_b == Some(b'*') {
        return Some(
          skip_delimited_block_comment(bytes, i + 2, *b"/*", *b"*/", false)
            .map(|e| (e, false))
            .ok_or(()),
        );
      }
    }
    CommentStyle::HashLineOnly => {
      if b == b'#' {
        return Some(Ok((skip_to_eol(bytes, i + 1, false), true)));
      }
    }
    CommentStyle::JuliaStyle => {
      if b == b'#' {
        if next_b == Some(b'=') {
          return Some(
            skip_delimited_block_comment(bytes, i + 2, *b"#=", *b"=#", true)
              .map(|e| (e, false))
              .ok_or(()),
          );
        }
        return Some(Ok((skip_to_eol(bytes, i + 1, false), true)));
      }
    }
    CommentStyle::PowerShellStyle => {
      if b == b'<' && next_b == Some(b'#') {
        return Some(
          skip_delimited_block_comment(bytes, i + 2, *b"<#", *b"#>", false)
            .map(|e| (e, false))
            .ok_or(()),
        );
      }
      if b == b'#' {
        return Some(Ok((skip_to_eol(bytes, i + 1, false), true)));
      }
    }
    CommentStyle::PercentLineOnly => {
      if b == b'%' {
        return Some(Ok((skip_to_eol(bytes, i + 1, false), true)));
      }
    }
    CommentStyle::LuaStyle => {
      if b == b'-' && next_b == Some(b'-') {
        if i + 2 < n
          && let Some(res) = try_skip_lua_long_bracket(bytes, i + 2)
        {
          return Some(res.map(|e| (e, false)).ok_or(()));
        }
        return Some(Ok((skip_to_eol(bytes, i + 2, false), true)));
      }
    }
    CommentStyle::HaskellStyle => {
      if b == b'{' && next_b == Some(b'-') {
        return Some(
          skip_delimited_block_comment(bytes, i + 2, *b"{-", *b"-}", true)
            .map(|e| (e, false))
            .ok_or(()),
        );
      }
      if b == b'-' && next_b == Some(b'-') {
        return Some(Ok((skip_to_eol(bytes, i + 2, false), true)));
      }
    }
    CommentStyle::OCamlStyle => {
      if b == b'(' && next_b == Some(b'*') {
        return Some(
          skip_delimited_block_comment(bytes, i + 2, *b"(*", *b"*)", true)
            .map(|e| (e, false))
            .ok_or(()),
        );
      }
    }
  }
  None
}

// ---- String / char literal skippers -------------------------------------------------------

#[derive(Clone, Copy)]
enum InterpGuard {
  None,
  HashBrace,       // `#{` (Ruby, Elixir)
  SwiftBackslash,  // `\(` (Swift)
  Dollar,          // `$` (Kotlin, PowerShell)
  DollarOrBacktick,// `$` or `` ` `` (Bash)
  DollarOrAt,      // `$` or `@` (Perl)
  DollarBrace,     // `${` (Nix)
  HclTemplate,     // `${` or `%{` (HCL)
}

fn skip_escaped_quoted_with(
  bytes: &[u8],
  mut i: usize,
  quote: u8,
  escape_byte: u8,
  guard: InterpGuard,
) -> Option<usize> {
  let n = bytes.len();
  while i < n {
    let b = bytes[i];
    if b == escape_byte {
      if matches!(guard, InterpGuard::SwiftBackslash) && bytes.get(i + 1) == Some(&b'(') {
        return None;
      }
      i += 2;
      continue;
    }
    match guard {
      InterpGuard::None | InterpGuard::SwiftBackslash => {}
      InterpGuard::HashBrace => {
        if b == b'#' && bytes.get(i + 1) == Some(&b'{') {
          return None;
        }
      }
      InterpGuard::Dollar => {
        if b == b'$' {
          return None;
        }
      }
      InterpGuard::DollarOrBacktick => {
        if b == b'$' || b == b'`' {
          return None;
        }
      }
      InterpGuard::DollarOrAt => {
        if b == b'$' || b == b'@' {
          return None;
        }
      }
      InterpGuard::DollarBrace => {
        if b == b'$' && bytes.get(i + 1) == Some(&b'{') {
          return None;
        }
      }
      InterpGuard::HclTemplate => {
        if (b == b'$' || b == b'%') && bytes.get(i + 1) == Some(&b'{') {
          return None;
        }
      }
    }
    if b == quote {
      return Some(i + 1);
    }
    i += 1;
  }
  None
}

fn skip_triple_quoted_with(
  bytes: &[u8],
  mut i: usize,
  quote: u8,
  allow_backslash_escape: bool,
  guard: InterpGuard,
) -> Option<usize> {
  let n = bytes.len();
  while i < n {
    let b = bytes[i];
    if allow_backslash_escape && b == b'\\' {
      if matches!(guard, InterpGuard::SwiftBackslash) && bytes.get(i + 1) == Some(&b'(') {
        return None;
      }
      i += 2;
      continue;
    }
    match guard {
      InterpGuard::HashBrace if b == b'#' && bytes.get(i + 1) == Some(&b'{') => return None,
      InterpGuard::Dollar if b == b'$' => return None,
      _ => {}
    }
    if b == quote && i + 2 < n && bytes[i + 1] == quote && bytes[i + 2] == quote {
      return Some(i + 3);
    }
    i += 1;
  }
  None
}

fn try_skip_cpp_raw_string(bytes: &[u8], quote_idx: usize) -> Option<Option<usize>> {
  if quote_idx == 0 || bytes[quote_idx - 1] != b'R' {
    return None;
  }
  let prefix_ok = match quote_idx {
    1 => true,
    2 => !is_ident_byte(bytes[0]) || matches!(bytes[0], b'u' | b'U' | b'L'),
    3 => {
      !is_ident_byte(bytes[1])
        || (matches!(bytes[1], b'u' | b'U' | b'L') && !is_ident_byte(bytes[0]))
        || (bytes[0] == b'u' && bytes[1] == b'8')
    }
    _ => {
      let p1 = bytes[quote_idx - 2];
      let p2 = bytes[quote_idx - 3];
      !is_ident_byte(p1)
        || (matches!(p1, b'u' | b'U' | b'L') && !is_ident_byte(p2))
        || (p2 == b'u' && p1 == b'8' && !is_ident_byte(bytes[quote_idx - 4]))
    }
  };
  if !prefix_ok {
    return None;
  }
  let n = bytes.len();
  let mut i = quote_idx + 1;
  let delim_start = i;
  while i < n && i - delim_start <= 16 {
    let b = bytes[i];
    if b == b'(' {
      let delim = &bytes[delim_start..i];
      let mut j = i + 1;
      while j < n {
        if bytes[j] == b')' {
          let after_paren = j + 1;
          let end_quote = after_paren + delim.len();
          if end_quote < n
            && &bytes[after_paren..end_quote] == delim
            && bytes[end_quote] == b'"'
          {
            return Some(Some(end_quote + 1));
          }
        }
        j += 1;
      }
      return Some(None);
    }
    if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'\\' | b')' | b'"') {
      return None;
    }
    i += 1;
  }
  None
}

fn try_skip_rust_raw_string(bytes: &[u8], i: usize) -> Option<Option<usize>> {
  if i > 0 && is_ident_byte(bytes[i - 1]) {
    return None;
  }
  let n = bytes.len();
  let r_pos = match bytes[i] {
    b'r' => i,
    b'b' | b'c' if bytes.get(i + 1) == Some(&b'r') => i + 1,
    _ => return None,
  };
  let mut j = r_pos + 1;
  while j < n && bytes[j] == b'#' {
    j += 1;
  }
  if bytes.get(j) != Some(&b'"') {
    return None;
  }
  let hashes = j - (r_pos + 1);
  let mut k = j + 1;
  while k < n {
    if bytes[k] == b'"' {
      let mut m = k + 1;
      while m < n && m - (k + 1) < hashes && bytes[m] == b'#' {
        m += 1;
      }
      if m - (k + 1) == hashes {
        return Some(Some(m));
      }
    }
    k += 1;
  }
  Some(None)
}

/// Skip a single-quoted char literal ONLY if it is genuinely a char literal (never a Rust
/// lifetime `'a`, Julia transpose `A'`, Haskell/OCaml identifier prime `x'`, or Scala symbol).
fn try_skip_safe_char_literal(bytes: &[u8], i: usize) -> Option<usize> {
  if i > 0 && is_ident_byte(bytes[i - 1]) {
    return None;
  }
  let n = bytes.len();
  if i + 2 >= n {
    return None;
  }
  let b1 = bytes[i + 1];
  if b1 == b'\\' {
    let mut j = i + 2;
    let limit = (i + 16).min(n);
    while j < limit {
      if bytes[j] == b'\n' || bytes[j] == b'\r' {
        return None;
      }
      if bytes[j] == b'\'' && j > i + 2 {
        return Some(j + 1);
      }
      j += 1;
    }
    return None;
  }
  if b1 == b'\'' || b1 == b'\n' || b1 == b'\r' {
    return None;
  }
  let char_len = if b1 < 0x80 {
    1
  } else if b1 & 0xE0 == 0xC0 {
    2
  } else if b1 & 0xF0 == 0xE0 {
    3
  } else if b1 & 0xF8 == 0xF0 {
    4
  } else {
    return None;
  };
  let close = i + 1 + char_len;
  if close < n && bytes[close] == b'\'' {
    Some(close + 1)
  } else {
    None
  }
}

fn try_skip_ocaml_quoted_string(bytes: &[u8], i: usize) -> Option<Option<usize>> {
  let n = bytes.len();
  if bytes.get(i) != Some(&b'{') {
    return None;
  }
  let mut j = i + 1;
  while j < n && (bytes[j].is_ascii_lowercase() || bytes[j] == b'_') {
    j += 1;
  }
  if bytes.get(j) != Some(&b'|') {
    return None;
  }
  let tag = &bytes[i + 1..j];
  let mut k = j + 1;
  while k < n {
    if bytes[k] == b'|' {
      let end_tag = k + 1 + tag.len();
      if end_tag < n && &bytes[k + 1..end_tag] == tag && bytes[end_tag] == b'}' {
        return Some(Some(end_tag + 1));
      }
    }
    k += 1;
  }
  Some(None)
}

fn skip_nix_indented_string(bytes: &[u8], mut i: usize, inside_table: bool) -> Option<usize> {
  let n = bytes.len();
  while i < n {
    if bytes[i] == b'\'' && bytes.get(i + 1) == Some(&b'\'') {
      // `'''` or `''$` or `''\<char>` are Nix escape sequences inside indented strings.
      if matches!(bytes.get(i + 2), Some(b'\'' | b'$')) {
        i += 3;
        continue;
      }
      if bytes.get(i + 2) == Some(&b'\\') {
        i += 4;
        continue;
      }
      return Some(i + 2);
    }
    if inside_table && bytes[i] == b'$' && bytes.get(i + 1) == Some(&b'{') {
      return None;
    }
    i += 1;
  }
  None
}

fn python_string_prefix_flags(bytes: &[u8], quote_idx: usize) -> (bool, bool) {
  let mut start = quote_idx;
  while start > 0 && bytes[start - 1].is_ascii_alphabetic() && quote_idx - start < 3 {
    start -= 1;
  }
  if start > 0 && is_ident_byte(bytes[start - 1]) {
    return (false, false);
  }
  let prefix = &bytes[start..quote_idx];
  if prefix.is_empty()
    || !prefix
      .iter()
      .all(|&c| matches!(c, b'r' | b'R' | b'b' | b'B' | b'u' | b'U' | b'f' | b'F'))
  {
    return (false, false);
  }
  let is_f = prefix.iter().any(|&c| matches!(c, b'f' | b'F'));
  let is_r = prefix.iter().any(|&c| matches!(c, b'r' | b'R'));
  (is_f, is_r)
}

fn is_dart_raw_prefix(bytes: &[u8], quote_idx: usize) -> bool {
  quote_idx > 0
    && bytes[quote_idx - 1] == b'r'
    && (quote_idx == 1 || !is_ident_byte(bytes[quote_idx - 2]))
}

fn skip_doubled_quote_string(bytes: &[u8], mut i: usize, quote: u8) -> Option<usize> {
  let n = bytes.len();
  while i < n {
    if bytes[i] == quote {
      if bytes.get(i + 1) == Some(&quote) {
        i += 2;
        continue;
      }
      return Some(i + 1);
    }
    i += 1;
  }
  None
}

fn skip_csharp_raw_string(bytes: &[u8], quote_idx: usize) -> Option<usize> {
  let n = bytes.len();
  let mut q = quote_idx;
  while q < n && bytes[q] == b'"' {
    q += 1;
  }
  let count = q - quote_idx;
  let mut i = q;
  while i + count <= n {
    if bytes[i] == b'"' && bytes[i..i + count].iter().all(|&b| b == b'"') {
      return Some(i + count);
    }
    i += 1;
  }
  None
}

fn skip_js_template_literal_outer(bytes: &[u8], mut i: usize) -> Option<usize> {
  let n = bytes.len();
  // Iterative state machine mirroring nested `` `...${ ... `...` ... }...` `` without recursion,
  // preventing stack overflow on pathological >=128 KiB files with deeply nested templates.
  let mut interp_braces: Vec<usize> = Vec::new();
  let mut in_template = true;
  while i < n {
    if in_template {
      match bytes[i] {
        b'\\' => i += 2,
        b'`' => {
          i += 1;
          if interp_braces.is_empty() {
            return Some(i);
          }
          in_template = false;
        }
        b'$' if bytes.get(i + 1) == Some(&b'{') => {
          interp_braces.push(1);
          in_template = false;
          i += 2;
        }
        _ => i += 1,
      }
    } else {
      match bytes[i] {
        b'{' => {
          if let Some(depth) = interp_braces.last_mut() {
            *depth += 1;
          }
          i += 1;
        }
        b'}' => {
          i += 1;
          if let Some(depth) = interp_braces.last_mut() {
            *depth -= 1;
            if *depth == 0 {
              interp_braces.pop();
              in_template = true;
            }
          }
        }
        b'"' | b'\'' => {
          i = skip_escaped_quoted_with(bytes, i + 1, bytes[i], b'\\', InterpGuard::None)?;
        }
        b'`' => {
          in_template = true;
          i += 1;
        }
        b'/' if bytes.get(i + 1) == Some(&b'/') => {
          i = skip_to_eol(bytes, i + 2, false);
        }
        b'/' if bytes.get(i + 1) == Some(&b'*') => {
          i = skip_delimited_block_comment(bytes, i + 2, *b"/*", *b"*/", false)?;
        }
        _ => i += 1,
      }
    }
  }
  None
}

fn skip_raw_delimited(bytes: &[u8], mut i: usize, quote: u8) -> Option<usize> {
  let n = bytes.len();
  while i < n {
    if bytes[i] == quote {
      return Some(i + 1);
    }
    i += 1;
  }
  None
}

fn try_skip_string(
  bytes: &[u8],
  i: usize,
  flavor: StringFlavor,
  inside_table: bool,
) -> Option<Result<usize, ()>> {
  let n = bytes.len();
  let b = *bytes.get(i)?;
  match flavor {
    StringFlavor::Standard => match b {
      b'"' | b'\'' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b, b'\\', InterpGuard::None).ok_or(()))
      }
      _ => None,
    },
    StringFlavor::Cpp => match b {
      b'"' => {
        if let Some(res) = try_skip_cpp_raw_string(bytes, i) {
          return Some(res.ok_or(()));
        }
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', InterpGuard::None).ok_or(()))
      }
      b'\'' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b'\'', b'\\', InterpGuard::None).ok_or(()))
      }
      _ => None,
    },
    StringFlavor::Rust => match b {
      b'r' | b'b' | b'c' => try_skip_rust_raw_string(bytes, i).map(|res| res.ok_or(())),
      b'"' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', InterpGuard::None).ok_or(()))
      }
      b'\'' => try_skip_safe_char_literal(bytes, i).map(Ok),
      _ => None,
    },
    StringFlavor::Python => match b {
      b'"' | b'\'' => {
        let (is_f, _is_r) = python_string_prefix_flags(bytes, i);
        if inside_table && is_f {
          return Some(Err(()));
        }
        if i + 2 < n && bytes[i + 1] == b && bytes[i + 2] == b {
          return Some(
            skip_triple_quoted_with(bytes, i + 3, b, true, InterpGuard::None).ok_or(()),
          );
        }
        Some(skip_escaped_quoted_with(bytes, i + 1, b, b'\\', InterpGuard::None).ok_or(()))
      }
      _ => None,
    },
    StringFlavor::JsTs => match b {
      b'"' | b'\'' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b, b'\\', InterpGuard::None).ok_or(()))
      }
      b'`' => {
        if inside_table {
          return Some(Err(()));
        }
        Some(skip_js_template_literal_outer(bytes, i + 1).ok_or(()))
      }
      _ => None,
    },
    StringFlavor::Go => match b {
      b'"' | b'\'' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b, b'\\', InterpGuard::None).ok_or(()))
      }
      b'`' => Some(skip_raw_delimited(bytes, i + 1, b'`').ok_or(())),
      _ => None,
    },
    StringFlavor::Java => match b {
      b'"' => {
        if i + 2 < n && bytes[i + 1] == b'"' && bytes[i + 2] == b'"' {
          return Some(
            skip_triple_quoted_with(bytes, i + 3, b'"', true, InterpGuard::None).ok_or(()),
          );
        }
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', InterpGuard::None).ok_or(()))
      }
      b'\'' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b'\'', b'\\', InterpGuard::None).ok_or(()))
      }
      _ => None,
    },
    StringFlavor::CSharp => match b {
      b'@' if bytes.get(i + 1) == Some(&b'"') => {
        Some(skip_doubled_quote_string(bytes, i + 2, b'"').ok_or(()))
      }
      b'@' if bytes.get(i + 1) == Some(&b'$') && bytes.get(i + 2) == Some(&b'"') => Some(Err(())),
      b'$' if bytes.get(i + 1) == Some(&b'@') && bytes.get(i + 2) == Some(&b'"') => Some(Err(())),
      b'$' if inside_table && matches!(bytes.get(i + 1), Some(b'"' | b'@')) => Some(Err(())),
      b'"' => {
        if i + 2 < n && bytes[i + 1] == b'"' && bytes[i + 2] == b'"' {
          return Some(skip_csharp_raw_string(bytes, i).ok_or(()));
        }
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', InterpGuard::None).ok_or(()))
      }
      b'\'' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b'\'', b'\\', InterpGuard::None).ok_or(()))
      }
      _ => None,
    },
    StringFlavor::Zig => match b {
      b'\\' if bytes.get(i + 1) == Some(&b'\\') => Some(Ok(skip_to_eol(bytes, i + 2, false))),
      b'"' | b'\'' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b, b'\\', InterpGuard::None).ok_or(()))
      }
      _ => None,
    },
    StringFlavor::Swift => match b {
      b'"' => {
        let guard = if inside_table {
          InterpGuard::SwiftBackslash
        } else {
          InterpGuard::None
        };
        if i + 2 < n && bytes[i + 1] == b'"' && bytes[i + 2] == b'"' {
          return Some(skip_triple_quoted_with(bytes, i + 3, b'"', true, guard).ok_or(()));
        }
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', guard).ok_or(()))
      }
      _ => None,
    },
    StringFlavor::Dart => match b {
      b'"' | b'\'' => {
        let is_raw = is_dart_raw_prefix(bytes, i);
        if i + 2 < n && bytes[i + 1] == b && bytes[i + 2] == b {
          return Some(
            skip_triple_quoted_with(bytes, i + 3, b, !is_raw, InterpGuard::None).ok_or(()),
          );
        }
        if is_raw {
          return Some(skip_raw_delimited(bytes, i + 1, b).ok_or(()));
        }
        Some(skip_escaped_quoted_with(bytes, i + 1, b, b'\\', InterpGuard::None).ok_or(()))
      }
      _ => None,
    },
    StringFlavor::Ruby => match b {
      b'"' => {
        let guard = if inside_table {
          InterpGuard::HashBrace
        } else {
          InterpGuard::None
        };
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', guard).ok_or(()))
      }
      b'\'' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b'\'', b'\\', InterpGuard::None).ok_or(()))
      }
      _ => None,
    },
    StringFlavor::Lua => match b {
      b'"' | b'\'' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b, b'\\', InterpGuard::None).ok_or(()))
      }
      b'[' => try_skip_lua_long_bracket(bytes, i).map(|res| res.ok_or(())),
      _ => None,
    },
    StringFlavor::Elixir => match b {
      b'"' => {
        let guard = if inside_table {
          InterpGuard::HashBrace
        } else {
          InterpGuard::None
        };
        if i + 2 < n && bytes[i + 1] == b'"' && bytes[i + 2] == b'"' {
          return Some(skip_triple_quoted_with(bytes, i + 3, b'"', true, guard).ok_or(()));
        }
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', guard).ok_or(()))
      }
      b'\'' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b'\'', b'\\', InterpGuard::None).ok_or(()))
      }
      _ => None,
    },
    StringFlavor::Julia => match b {
      b'"' => {
        if i + 2 < n && bytes[i + 1] == b'"' && bytes[i + 2] == b'"' {
          return Some(
            skip_triple_quoted_with(bytes, i + 3, b'"', true, InterpGuard::None).ok_or(()),
          );
        }
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', InterpGuard::None).ok_or(()))
      }
      b'\'' => try_skip_safe_char_literal(bytes, i).map(Ok),
      _ => None,
    },
    StringFlavor::Bash => match b {
      b'"' => {
        let guard = if inside_table {
          InterpGuard::DollarOrBacktick
        } else {
          InterpGuard::None
        };
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', guard).ok_or(()))
      }
      b'\'' => Some(skip_raw_delimited(bytes, i + 1, b'\'').ok_or(())),
      _ => None,
    },
    StringFlavor::Haskell => match b {
      b'"' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', InterpGuard::None).ok_or(()))
      }
      b'\'' => try_skip_safe_char_literal(bytes, i).map(Ok),
      _ => None,
    },
    StringFlavor::Kotlin => match b {
      b'"' => {
        let guard = if inside_table {
          InterpGuard::Dollar
        } else {
          InterpGuard::None
        };
        if i + 2 < n && bytes[i + 1] == b'"' && bytes[i + 2] == b'"' {
          return Some(skip_triple_quoted_with(bytes, i + 3, b'"', false, guard).ok_or(()));
        }
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', guard).ok_or(()))
      }
      b'\'' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b'\'', b'\\', InterpGuard::None).ok_or(()))
      }
      _ => None,
    },
    StringFlavor::Scala => match b {
      b'"' => {
        if i + 2 < n && bytes[i + 1] == b'"' && bytes[i + 2] == b'"' {
          return Some(
            skip_triple_quoted_with(bytes, i + 3, b'"', false, InterpGuard::None).ok_or(()),
          );
        }
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', InterpGuard::None).ok_or(()))
      }
      b'\'' => try_skip_safe_char_literal(bytes, i).map(Ok),
      _ => None,
    },
    StringFlavor::OCaml => match b {
      b'"' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', InterpGuard::None).ok_or(()))
      }
      b'{' => try_skip_ocaml_quoted_string(bytes, i).map(|res| res.ok_or(())),
      b'\'' => try_skip_safe_char_literal(bytes, i).map(Ok),
      _ => None,
    },
    StringFlavor::Nix => match b {
      b'"' => {
        let guard = if inside_table {
          InterpGuard::DollarBrace
        } else {
          InterpGuard::None
        };
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', guard).ok_or(()))
      }
      b'\'' if bytes.get(i + 1) == Some(&b'\'') => {
        Some(skip_nix_indented_string(bytes, i + 2, inside_table).ok_or(()))
      }
      _ => None,
    },
    StringFlavor::Perl => match b {
      b'"' => {
        let guard = if inside_table {
          InterpGuard::DollarOrAt
        } else {
          InterpGuard::None
        };
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', guard).ok_or(()))
      }
      b'\'' => {
        Some(skip_escaped_quoted_with(bytes, i + 1, b'\'', b'\\', InterpGuard::None).ok_or(()))
      }
      _ => None,
    },
    StringFlavor::PowerShell => match b {
      b'"' => {
        let guard = if inside_table {
          InterpGuard::Dollar
        } else {
          InterpGuard::None
        };
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'`', guard).ok_or(()))
      }
      b'\'' => Some(skip_doubled_quote_string(bytes, i + 1, b'\'').ok_or(())),
      _ => None,
    },
    StringFlavor::Hcl => match b {
      b'"' => {
        let guard = if inside_table {
          InterpGuard::HclTemplate
        } else {
          InterpGuard::None
        };
        Some(skip_escaped_quoted_with(bytes, i + 1, b'"', b'\\', guard).ok_or(()))
      }
      _ => None,
    },
  }
}

fn skip_ws_and_comments(bytes: &[u8], mut i: usize, style: CommentStyle) -> Option<usize> {
  let n = bytes.len();
  while i < n {
    if is_ws(bytes[i]) {
      i += 1;
      continue;
    }
    if let Some(res) = try_skip_comment(bytes, i, style) {
      i = res.ok()?.0;
      continue;
    }
    break;
  }
  Some(i)
}

fn skip_horiz_ws_and_comments(
  bytes: &[u8],
  mut i: usize,
  style: CommentStyle,
) -> Option<(usize, bool)> {
  let n = bytes.len();
  while i < n {
    if is_horiz_ws(bytes[i]) {
      i += 1;
      continue;
    }
    if let Some(res) = try_skip_comment(bytes, i, style) {
      let (next, saw_nl) = res.ok()?;
      if saw_nl {
        return Some((next, true));
      }
      i = next;
      continue;
    }
    break;
  }
  Some((i, false))
}

fn matches_word(bytes: &[u8], pos: usize, word: &[u8]) -> bool {
  bytes.get(pos..pos + word.len()) == Some(word)
    && !bytes.get(pos + word.len()).copied().is_some_and(is_ident_byte)
}

fn match_table_opener(bytes: &[u8], after_eq: usize, profile: TableProfile) -> Option<usize> {
  let i = skip_ws_and_comments(bytes, after_eq, profile.comments)?;
  let b = *bytes.get(i)?;
  if profile.direct_openers.contains(&b) {
    return Some(i);
  }
  match profile.prefix_opener {
    PrefixOpener::None => None,
    PrefixOpener::RustRefBracket => {
      if b == b'&' {
        let j = skip_ws_and_comments(bytes, i + 1, profile.comments)?;
        (bytes.get(j) == Some(&b'[')).then_some(j)
      } else {
        None
      }
    }
    PrefixOpener::ObjcAt => {
      (b == b'@' && matches!(bytes.get(i + 1), Some(b'[' | b'{'))).then_some(i + 1)
    }
    PrefixOpener::ElixirPercentBrace => {
      (b == b'%' && bytes.get(i + 1) == Some(&b'{')).then_some(i + 1)
    }
    PrefixOpener::ErlangHashBrace => {
      (b == b'#' && bytes.get(i + 1) == Some(&b'{')).then_some(i + 1)
    }
    PrefixOpener::PowerShellAtParen => {
      (b == b'@' && bytes.get(i + 1) == Some(&b'(')).then_some(i + 1)
    }
    PrefixOpener::DartConst => {
      if matches_word(bytes, i, b"const") {
        let j = skip_ws_and_comments(bytes, i + 5, profile.comments)?;
        matches!(bytes.get(j), Some(b'[' | b'{')).then_some(j)
      } else {
        None
      }
    }
    PrefixOpener::ZigComposite => {
      if b == b'.' && bytes.get(i + 1) == Some(&b'{') {
        return Some(i + 1);
      }
      if b == b'[' {
        let mut j = i + 1;
        let limit = (i + 128).min(bytes.len());
        let mut saw_rbrack = false;
        while j < limit {
          match bytes[j] {
            b']' => {
              saw_rbrack = true;
              j += 1;
            }
            b'{' if saw_rbrack => return Some(j),
            b'\n' | b'\r' | b';' | b'(' | b')' => return None,
            _ => j += 1,
          }
        }
      }
      None
    }
    PrefixOpener::GoComposite => {
      let starts_composite = b == b'[' || matches_word(bytes, i, b"map");
      if !starts_composite {
        return None;
      }
      let mut j = i;
      let limit = (i + 160).min(bytes.len());
      let mut br_depth = 0usize;
      while j < limit {
        match bytes[j] {
          b'[' => {
            br_depth += 1;
            j += 1;
          }
          b']' => {
            if br_depth == 0 {
              return None;
            }
            br_depth -= 1;
            j += 1;
          }
          b'{' if br_depth == 0 => return Some(j),
          b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
            let start = j;
            while j < limit && is_ident_byte(bytes[j]) {
              j += 1;
            }
            if matches!(&bytes[start..j], b"func" | b"struct" | b"interface" | b"chan") {
              return None;
            }
          }
          b'0'..=b'9' | b'.' | b'*' | b' ' | b'\t' => j += 1,
          _ => return None,
        }
      }
      None
    }
    PrefixOpener::NewArrayBrace => {
      if !matches_word(bytes, i, b"new") {
        return None;
      }
      let mut j = i + 3;
      let limit = (i + 160).min(bytes.len());
      let mut last_non_ws = 0u8;
      while j < limit {
        let c = bytes[j];
        if is_ws(c) {
          j += 1;
          continue;
        }
        if c == b'{' {
          return (last_non_ws == b']').then_some(j);
        }
        if matches!(c, b';' | b'(' | b')' | b'=' | b'}') {
          return None;
        }
        last_non_ws = c;
        j += 1;
      }
      None
    }
    PrefixOpener::NamedCallParen(names) => {
      if !is_ident_start(b) {
        return None;
      }
      let mut j = i;
      while j < bytes.len() && is_ident_byte(bytes[j]) {
        j += 1;
      }
      let word = &bytes[i..j];
      if !names.contains(&word) {
        return None;
      }
      // Allow optional Kotlin/Scala type arguments `<T>` / `[T]` before `(`.
      let mut k = skip_ws_and_comments(bytes, j, profile.comments)?;
      if matches!(bytes.get(k), Some(b'<' | b'[')) {
        let open_ty = bytes[k];
        let close_ty = if open_ty == b'<' { b'>' } else { b']' };
        let limit = (k + 64).min(bytes.len());
        let mut depth = 1usize;
        k += 1;
        while k < limit && depth > 0 {
          if bytes[k] == open_ty {
            depth += 1;
          } else if bytes[k] == close_ty {
            depth -= 1;
          } else if matches!(bytes[k], b';' | b'\n' | b'{' | b'}') {
            return None;
          }
          k += 1;
        }
        if depth != 0 {
          return None;
        }
        k = skip_ws_and_comments(bytes, k, profile.comments)?;
      }
      (bytes.get(k) == Some(&b'(')).then_some(k)
    }
  }
}

fn check_trailer(bytes: &[u8], after_close: usize, profile: TableProfile) -> bool {
  match profile.trailer {
    TrailerStyle::SemiOrComma => {
      let Some(after) = skip_ws_and_comments(bytes, after_close, profile.comments) else {
        return false;
      };
      matches!(bytes.get(after), Some(b';' | b','))
    }
    TrailerStyle::NewlineOrExpr {
      allow_as_const,
      allow_freeze,
      allow_dot,
    } => {
      let Some((after, saw_nl)) = skip_horiz_ws_and_comments(bytes, after_close, profile.comments)
      else {
        return false;
      };
      if saw_nl || after >= bytes.len() {
        return true;
      }
      match bytes[after] {
        b'\n' | b'\r' | b';' | b',' | b')' => true,
        b'.' if allow_dot => true,
        b'a' if allow_as_const && matches_word(bytes, after, b"as") => {
          skip_ws_and_comments(bytes, after + 2, profile.comments)
            .is_some_and(|p| matches_word(bytes, p, b"const"))
        }
        b'.' if allow_freeze => matches_word(bytes, after + 1, b"freeze"),
        _ => false,
      }
    }
  }
}

/// Scan a pure static data container starting at `open` (`{`, `[`, or `(`).
/// Returns `Some((close, keep_end, resume_start))` where `keep_end..resume_start` is the
/// excluded byte span (normally `open + 1 .. close`, or `open + 2 .. close - 1` for OCaml
/// `[| ... |]`).
fn scan_pure_container(
  bytes: &[u8],
  open: usize,
  profile: TableProfile,
) -> Option<(usize, usize, usize)> {
  let n = bytes.len();
  let open_byte = bytes[open];
  let close_byte = matching_close(open_byte);
  let is_ocaml_array =
    profile.allow_ocaml_array && open_byte == b'[' && bytes.get(open + 1) == Some(&b'|');
  let mut i = if is_ocaml_array { open + 2 } else { open + 1 };
  let mut primary_depth = 1usize;
  let mut curly = usize::from(open_byte == b'{');
  let mut square = usize::from(open_byte == b'[');
  let mut paren = usize::from(open_byte == b'(');
  let mut last_non_ws: u8 = open_byte;
  let check_kw = !profile.forbid_keywords.is_empty();
  let check_extra = !profile.forbid_extra_bytes.is_empty();

  while i < n {
    let b = bytes[i];
    if is_ws(b) {
      i += 1;
      continue;
    }
    if let Some(res) = try_skip_comment(bytes, i, profile.comments) {
      i = res.ok()?.0;
      continue;
    }
    if let Some(res) = try_skip_string(bytes, i, profile.strings, true) {
      i = res.ok()?;
      last_non_ws = b'"';
      continue;
    }
    if check_kw && is_ident_start(b) {
      let start = i;
      i += 1;
      while i < n && is_ident_byte(bytes[i]) {
        i += 1;
      }
      let word = &bytes[start..i];
      if profile.forbid_keywords.contains(&word) {
        return None;
      }
      last_non_ws = bytes[i - 1];
      continue;
    }
    if check_extra && profile.forbid_extra_bytes.contains(&b) {
      return None;
    }
    match b {
      b';' if !profile.allow_semicolon_inside => return None,
      b'#' if profile.hash_preprocessor => return None,
      b':' if bytes.get(i + 1) == Some(&b'=') => return None,
      b'=' if profile.forbid_fat_arrow && bytes.get(i + 1) == Some(&b'>') => return None,
      b'-' if profile.forbid_thin_arrow && bytes.get(i + 1) == Some(&b'>') => return None,
      b'{' => {
        if matches!(last_non_ws, b')' | b']')
          || (profile.forbid_pipe_brace && last_non_ws == b'|')
        {
          return None;
        }
        curly += 1;
        if open_byte == b'{' {
          primary_depth += 1;
        }
        last_non_ws = b'{';
        i += 1;
      }
      b'}' => {
        curly = curly.checked_sub(1)?;
        if close_byte == b'}' {
          primary_depth -= 1;
          if primary_depth == 0 {
            if curly == 0 && square == 0 && paren == 0 && check_trailer(bytes, i + 1, profile) {
              return Some((i, open + 1, i));
            }
            return None;
          }
        }
        last_non_ws = b'}';
        i += 1;
      }
      b'[' => {
        square += 1;
        if open_byte == b'[' {
          primary_depth += 1;
        }
        last_non_ws = b'[';
        i += 1;
      }
      b']' => {
        square = square.checked_sub(1)?;
        if close_byte == b']' {
          primary_depth -= 1;
          if primary_depth == 0 {
            if curly == 0 && square == 0 && paren == 0 && check_trailer(bytes, i + 1, profile) {
              if is_ocaml_array {
                if i >= open + 3 && bytes[i - 1] == b'|' {
                  return Some((i, open + 2, i - 1));
                }
                return None;
              }
              return Some((i, open + 1, i));
            }
            return None;
          }
        }
        last_non_ws = b']';
        i += 1;
      }
      b'(' => {
        paren += 1;
        if open_byte == b'(' {
          primary_depth += 1;
        }
        last_non_ws = b'(';
        i += 1;
      }
      b')' => {
        paren = paren.checked_sub(1)?;
        if close_byte == b')' {
          primary_depth -= 1;
          if primary_depth == 0 {
            if curly == 0 && square == 0 && paren == 0 && check_trailer(bytes, i + 1, profile) {
              return Some((i, open + 1, i));
            }
            return None;
          }
        }
        last_non_ws = b')';
        i += 1;
      }
      _ => {
        last_non_ws = b;
        i += 1;
      }
    }
  }
  None
}

fn static_data_table_included_ranges_with_min(
  profile: TableProfile,
  source: &str,
  min_bytes: usize,
) -> Option<Vec<TSRange>> {
  let bytes = source.as_bytes();
  let n = bytes.len();
  if n < min_bytes {
    return None;
  }
  // Each entry is `(keep_end, resume_start)` to exclude `keep_end..resume_start`.
  let mut spans: Vec<(usize, usize)> = Vec::new();
  let mut i = 0usize;
  let mut at_line_start = true;
  let mut prev_non_ws: u8 = 0;
  let hash_splice = matches!(
    profile.comments,
    CommentStyle::CStyle {
      backslash_splice: true
    }
  );

  let try_consume_table = |after_trigger: usize, spans: &mut Vec<(usize, usize)>| -> Option<(usize, u8)> {
    let open = match_table_opener(bytes, after_trigger, profile)?;
    if let Some((close, keep_end, resume_start)) = scan_pure_container(bytes, open, profile) {
      if close + 1 - open >= min_bytes && resume_start > keep_end {
        spans.push((keep_end, resume_start));
      }
      return Some((close + 1, bytes[close]));
    }
    Some((open + 1, bytes[open]))
  };

  while i < n {
    let b = bytes[i];
    if profile.hash_preprocessor && at_line_start && b == b'#' {
      i = skip_to_eol(bytes, i + 1, hash_splice);
      at_line_start = true;
      prev_non_ws = 0;
      continue;
    }
    if b == b'\n' {
      at_line_start = true;
      i += 1;
      continue;
    }
    if is_horiz_ws(b) || b == b'\r' {
      i += 1;
      continue;
    }
    if let Some(res) = try_skip_comment(bytes, i, profile.comments) {
      let Ok((next, saw_nl)) = res else {
        break;
      };
      at_line_start = saw_nl;
      i = next;
      continue;
    }
    if let Some(res) = try_skip_string(bytes, i, profile.strings, false) {
      let Ok(next) = res else {
        break;
      };
      at_line_start = false;
      prev_non_ws = b'"';
      i = next;
      continue;
    }
    if b == b'=' {
      let is_plain_assign = !matches!(
        prev_non_ws,
        b'=' | b'!' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^' | b'~'
          | b':'
      ) && !matches!(bytes.get(i + 1), Some(b'=' | b'>'));
      at_line_start = false;
      prev_non_ws = b'=';
      if is_plain_assign && let Some((next, last)) = try_consume_table(i + 1, &mut spans) {
        i = next;
        prev_non_ws = last;
        continue;
      }
      i += 1;
      continue;
    }
    if profile.allow_r_assign && b == b'<' && bytes.get(i + 1) == Some(&b'-') {
      at_line_start = false;
      prev_non_ws = b'-';
      if let Some((next, last)) = try_consume_table(i + 2, &mut spans) {
        i = next;
        prev_non_ws = last;
        continue;
      }
      i += 2;
      continue;
    }
    if profile.allow_erlang_arrow && b == b'-' && bytes.get(i + 1) == Some(&b'>') {
      at_line_start = false;
      prev_non_ws = b'>';
      if let Some((next, last)) = try_consume_table(i + 2, &mut spans) {
        i = next;
        prev_non_ws = last;
        continue;
      }
      i += 2;
      continue;
    }
    if profile.allow_elixir_attr && at_line_start && b == b'@' {
      let mut j = i + 1;
      while j < n && is_ident_byte(bytes[j]) {
        j += 1;
      }
      if j > i + 1
        && bytes.get(j).copied().is_some_and(is_horiz_ws)
        && let Some((next, last)) = try_consume_table(j, &mut spans)
      {
        at_line_start = false;
        i = next;
        prev_non_ws = last;
        continue;
      }
    }
    at_line_start = false;
    prev_non_ws = b;
    i += 1;
  }

  if spans.is_empty() {
    return None;
  }
  let mut ranges = Vec::with_capacity(spans.len() + 1);
  let (mut pos, mut row, mut col) = (0usize, 0usize, 0usize);
  let mut seg_start_byte = 0usize;
  let mut seg_start_point = TSPoint::new(0, 0);
  for (keep_end, resume_start) in spans {
    let seg_end_point = advance_ts_point(bytes, &mut pos, &mut row, &mut col, keep_end);
    ranges.push(TSRange {
      start_byte: seg_start_byte,
      end_byte: keep_end,
      start_point: seg_start_point,
      end_point: seg_end_point,
    });
    seg_start_byte = resume_start;
    seg_start_point = advance_ts_point(bytes, &mut pos, &mut row, &mut col, resume_start);
  }
  let tail_end_point = advance_ts_point(bytes, &mut pos, &mut row, &mut col, n);
  ranges.push(TSRange {
    start_byte: seg_start_byte,
    end_byte: n,
    start_point: seg_start_point,
    end_point: tail_end_point,
  });
  Some(ranges)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::OutlineExtractor;

  fn pad_rows(row_fmt: impl Fn(usize) -> String, min_bytes: usize) -> String {
    let mut s = String::with_capacity(min_bytes + 4096);
    let mut i = 0usize;
    while s.len() < min_bytes {
      s.push_str(&row_fmt(i));
      i += 1;
    }
    s
  }

  #[test]
  fn all_31_supported_grammars_exclude_giant_tables_cleanly_with_exact_spans() {
    let min = crate::pipeline::MIN_LPT_BYTES as usize;
    let extractor = OutlineExtractor::new().unwrap();
    let num_rows = pad_rows(|i| format!("  {i}, {}, {}, {},\n", i + 1, i + 2, i + 3), min);
    let no_trail_num_rows = format!(
      "{}  0\n",
      pad_rows(|i| format!("  {i}, {}, {}, {},\n", i + 1, i + 2, i + 3), min)
    );
    let semi_rows = pad_rows(|i| format!("  {i}; {}; {}; {};\n", i + 1, i + 2, i + 3), min);
    let ws_rows = pad_rows(|i| format!("  {i} {} {} {}\n", i + 1, i + 2, i + 3), min);
    let pair_rows = pad_rows(|i| format!("  \"k{i}\": {i},\n"), min);
    let php_rows = pad_rows(|i| format!("  'k{i}' => {i},\n"), min);
    let ex_rows = pad_rows(|i| format!("  \"k{i}\" => {i},\n"), min);
    let c_rows = pad_rows(|i| format!("  [{i}] = {{ ACTIONS({i}), STATE({i}) }},\n"), min);

    // Every single grammar enabled in `profile_for` (all 31!) is verified end-to-end:
    // 1. Triggers `included_ranges` exclusion (2 ranges).
    // 2. Parses with ZERO tree-sitter ERROR nodes.
    // 3. Preserves `before_fn` and `after_fn` with exact original byte offset & line number.
    // 4. Preserves raw `source_xxh3` and bit-identical zero-copy owned-vs-borrowed `.vpb`.
    let cases: Vec<(&str, SupportLang, String, &str, &str)> = vec![
      (
        "table.c",
        SupportLang::C,
        format!(
          "int before_fn(int x) {{ return x + 1; }}\n\
           static const unsigned short tbl[][2] = {{\n{c_rows}}};\n\
           int after_fn(int y) {{ return before_fn(y); }}\n"
        ),
        "before_fn",
        "int after_fn",
      ),
      (
        "table.cpp",
        SupportLang::Cpp,
        format!(
          "int before_fn(int x) {{ return x + 1; }}\n\
           static constexpr int tbl[] = {{\n{num_rows}}};\n\
           int after_fn(int y) {{ return before_fn(y); }}\n"
        ),
        "before_fn",
        "int after_fn",
      ),
      (
        "table.m",
        SupportLang::ObjectiveC,
        format!(
          "int before_fn(int x) {{ return x + 1; }}\n\
           static const int tbl[] = {{\n{num_rows}}};\n\
           int after_fn(int y) {{ return before_fn(y); }}\n"
        ),
        "before_fn",
        "int after_fn",
      ),
      (
        "table.rs",
        SupportLang::Rust,
        format!(
          "pub fn before_fn(x: u32) -> u32 {{ x + 1 }}\n\
           pub static TBL: &[u32] = &[\n{num_rows}];\n\
           pub fn after_fn(y: u32) -> u32 {{ before_fn(y) }}\n"
        ),
        "before_fn",
        "pub fn after_fn",
      ),
      (
        "table.py",
        SupportLang::Python,
        format!(
          "def before_fn(x):\n    return x + 1\n\
           TOPICS = {{\n{pair_rows}}}\n\
           def after_fn(y):\n    return before_fn(y)\n"
        ),
        "before_fn",
        "def after_fn",
      ),
      (
        "table_tuple.py",
        SupportLang::Python,
        format!(
          "def before_fn(x):\n    return x + 1\n\
           DATA = (\n{num_rows})\n\
           def after_fn(y):\n    return before_fn(y)\n"
        ),
        "before_fn",
        "def after_fn",
      ),
      (
        "table.js",
        SupportLang::JavaScript,
        format!(
          "export function before_fn(x) {{ return x + 1; }}\n\
           export const TBL = [\n{num_rows}];\n\
           export function after_fn(y) {{ return before_fn(y); }}\n"
        ),
        "before_fn",
        "export function after_fn",
      ),
      (
        "table.ts",
        SupportLang::TypeScript,
        format!(
          "export function before_fn(x: number): number {{ return x + 1; }}\n\
           export const TBL = {{\n{pair_rows}}} as const;\n\
           export function after_fn(y: number): number {{ return before_fn(y); }}\n"
        ),
        "before_fn",
        "export function after_fn",
      ),
      (
        "table.tsx",
        SupportLang::Tsx,
        format!(
          "export function before_fn(x: number): number {{ return x + 1; }}\n\
           export const TBL = [\n{num_rows}]\n\
           export function after_fn(y: number): number {{ return before_fn(y); }}\n"
        ),
        "before_fn",
        "export function after_fn",
      ),
      (
        "table.go",
        SupportLang::Go,
        format!(
          "package tbl\n\
           func before_fn(x int) int {{ return x + 1 }}\n\
           var unicodeTable = []uint32{{\n{num_rows}}}\n\
           func after_fn(y int) int {{ return before_fn(y) }}\n"
        ),
        "before_fn",
        "func after_fn",
      ),
      (
        "Table.java",
        SupportLang::Java,
        format!(
          "public class Table {{\n\
           static int before_fn(int x) {{ return x + 1; }}\n\
           static final int[] TBL = new int[] {{\n{num_rows}}};\n\
           static int after_fn(int y) {{ return before_fn(y); }}\n}}\n"
        ),
        "before_fn",
        "static int after_fn",
      ),
      (
        "Table.cs",
        SupportLang::CSharp,
        format!(
          "public class Table {{\n\
           public static int before_fn(int x) {{ return x + 1; }}\n\
           public static readonly int[] Tbl = new int[] {{\n{num_rows}}};\n\
           public static int after_fn(int y) {{ return before_fn(y); }}\n}}\n"
        ),
        "before_fn",
        "public static int after_fn",
      ),
      (
        "table.zig",
        SupportLang::Zig,
        format!(
          "pub fn before_fn(x: u32) u32 {{ return x + 1; }}\n\
           pub const tbl = [_]u32{{\n{num_rows}}};\n\
           pub fn after_fn(y: u32) u32 {{ return before_fn(y); }}\n"
        ),
        "before_fn",
        "pub fn after_fn",
      ),
      (
        "table.swift",
        SupportLang::Swift,
        format!(
          "func before_fn(_ x: Int) -> Int {{ return x + 1 }}\n\
           let tbl: [Int] = [\n{num_rows}]\n\
           func after_fn(_ y: Int) -> Int {{ return before_fn(y) }}\n"
        ),
        "before_fn",
        "func after_fn",
      ),
      (
        "table.dart",
        SupportLang::Dart,
        format!(
          "int before_fn(int x) {{ return x + 1; }}\n\
           const List<int> tbl = const [\n{num_rows}];\n\
           int after_fn(int y) {{ return before_fn(y); }}\n"
        ),
        "before_fn",
        "int after_fn",
      ),
      (
        "table.php",
        SupportLang::Php,
        format!(
          "<?php\n\
           function before_fn($x) {{ return $x + 1; }}\n\
           $tbl = [\n{php_rows}];\n\
           function after_fn($y) {{ return before_fn($y); }}\n"
        ),
        "before_fn",
        "function after_fn",
      ),
      (
        "table.rb",
        SupportLang::Ruby,
        format!(
          "def before_fn(x)\n  x + 1\nend\n\
           TBL = [\n{num_rows}].freeze\n\
           def after_fn(y)\n  before_fn(y)\nend\n"
        ),
        "before_fn",
        "def after_fn",
      ),
      (
        "table.lua",
        SupportLang::Lua,
        format!(
          "local function before_fn(x) return x + 1 end\n\
           local tbl = {{\n{num_rows}}}\n\
           local function after_fn(y) return before_fn(y) end\n"
        ),
        "before_fn",
        "local function after_fn",
      ),
      (
        "table.ex",
        SupportLang::Elixir,
        format!(
          "defmodule Tbl do\n\
             def before_fn(x), do: x + 1\n\
             @tbl %{{{ex_rows}}}\n\
             def after_fn(y), do: before_fn(y)\n\
           end\n"
        ),
        "before_fn",
        "def after_fn",
      ),
      (
        "table.jl",
        SupportLang::Julia,
        format!(
          "function before_fn(x)\n  return x + 1\nend\n\
           const TBL = [\n{num_rows}]\n\
           function after_fn(y)\n  return before_fn(y)\nend\n"
        ),
        "before_fn",
        "function after_fn",
      ),
      (
        "Table.sol",
        SupportLang::Solidity,
        format!(
          "pragma solidity ^0.8.0;\n\
           contract Table {{\n\
             function before_fn(uint x) public pure returns (uint) {{ return x + 1; }}\n\
             uint[] tbl = [\n{no_trail_num_rows}];\n\
             function after_fn(uint y) public pure returns (uint) {{ return before_fn(y); }}\n\
           }}\n"
        ),
        "before_fn",
        "function after_fn",
      ),
      (
        "table.sh",
        SupportLang::Bash,
        format!(
          "before_fn() {{ echo \"$1\"; }}\n\
           TBL=(\n{ws_rows})\n\
           after_fn() {{ before_fn \"$1\"; }}\n"
        ),
        "before_fn",
        "after_fn()",
      ),
      (
        "table.erl",
        SupportLang::Erlang,
        format!(
          "-module(table).\n\
           before_fn(X) -> X + 1.\n\
           tbl() -> [\n{no_trail_num_rows}].\n\
           after_fn(Y) -> before_fn(Y).\n"
        ),
        "before_fn",
        "after_fn(Y)",
      ),
      (
        "Table.hs",
        SupportLang::Haskell,
        format!(
          "module Table where\n\
           before_fn x = x + 1\n\
           tbl = [\n{no_trail_num_rows}]\n\
           after_fn y = before_fn y\n"
        ),
        "before_fn",
        "after_fn y",
      ),
      (
        "Table.kt",
        SupportLang::Kotlin,
        format!(
          "fun before_fn(x: Int): Int = x + 1\n\
           val tbl = intArrayOf(\n{no_trail_num_rows})\n\
           fun after_fn(y: Int): Int = before_fn(y)\n"
        ),
        "before_fn",
        "fun after_fn",
      ),
      (
        "Table.scala",
        SupportLang::Scala,
        format!(
          "object Table {{\n\
             def before_fn(x: Int): Int = x + 1\n\
             val tbl = Array(\n{no_trail_num_rows})\n\
             def after_fn(y: Int): Int = before_fn(y)\n\
           }}\n"
        ),
        "before_fn",
        "def after_fn",
      ),
      (
        "table.ml",
        SupportLang::OCaml,
        format!(
          "let before_fn x = x + 1\n\
           let tbl = [|\n{semi_rows}|]\n\
           let after_fn y = before_fn y\n"
        ),
        "before_fn",
        "let after_fn",
      ),
      (
        "table.nix",
        SupportLang::Nix,
        format!(
          "{{\n\
             before_fn = x: x + 1;\n\
             tbl = [\n{ws_rows}];\n\
             after_fn = y: before_fn y;\n\
           }}\n"
        ),
        "before_fn",
        "after_fn =",
      ),
      (
        "table.pl",
        SupportLang::Perl,
        format!(
          "sub before_fn {{ return $_[0] + 1; }}\n\
           my @tbl = (\n{num_rows});\n\
           sub after_fn {{ return before_fn($_[0]); }}\n"
        ),
        "before_fn",
        "sub after_fn",
      ),
      (
        "table.ps1",
        SupportLang::PowerShell,
        format!(
          "function before_fn($x) {{ return $x + 1 }}\n\
           $tbl = @(\n{no_trail_num_rows})\n\
           function after_fn($y) {{ return before_fn $y }}\n"
        ),
        "before_fn",
        "function after_fn",
      ),
      (
        "table.R",
        SupportLang::R,
        format!(
          "before_fn <- function(x) {{ x + 1 }}\n\
           tbl <- c(\n{no_trail_num_rows})\n\
           after_fn <- function(y) {{ before_fn(y) }}\n"
        ),
        "before_fn",
        "after_fn <-",
      ),
      (
        "table.tf",
        SupportLang::Hcl,
        format!(
          "variable \"before_fn\" {{ default = 1 }}\n\
           locals {{\n  tbl = [\n{num_rows}]\n}}\n\
           variable \"after_fn\" {{ default = 2 }}\n"
        ),
        "before_fn",
        "variable \"after_fn\"",
      ),
    ];

    // Confirm our test matrix covers EVERY grammar with a `TableProfile`.
    let mut tested_langs = std::collections::HashSet::new();
    for &(_, lang, _, _, _) in &cases {
      tested_langs.insert(lang);
    }
    for &lang in SupportLang::all_variants() {
      if profile_for(lang).is_some() {
        assert!(
          tested_langs.contains(&lang),
          "grammar {lang:?} has a TableProfile but no end-to-end test case"
        );
      }
    }

    for (path, lang, src, before_name, after_needle) in cases {
      let sg = SgLang::Builtin(lang);
      if !sg.is_enabled() {
        continue;
      }
      let ranges = static_data_table_included_ranges(sg, &src)
        .unwrap_or_else(|| panic!("{path}: expected table exclusion ranges"));
      assert_eq!(ranges.len(), 2, "{path}: expected 2 ranges");

      let prod = extractor
        .extract_product(path, &src)
        .unwrap_or_else(|| panic!("{path}: extraction returned None"));
      assert_eq!(
        prod.error_nodes, 0,
        "{path}: excluded table must parse with 0 ERROR nodes (got {})",
        prod.error_nodes
      );
      assert_eq!(
        prod.source_xxh3,
        xxhash_rust::xxh3::xxh3_64(src.as_bytes()),
        "{path}: source_xxh3 must hash original un-elided bytes"
      );

      let mut all_entries: Vec<(&str, usize, usize)> = Vec::new();
      for item in &prod.items {
        all_entries.push((
          item.entry.name.as_ref(),
          item.entry.range.byte_offset.start,
          item.entry.range.start.line,
        ));
        for m in &item.members {
          all_entries.push((
            m.entry.name.as_ref(),
            m.entry.range.byte_offset.start,
            m.entry.range.start.line,
          ));
        }
      }
      assert!(
        all_entries.iter().any(|(n, _, _)| *n == before_name),
        "{path}: {before_name} missing in {all_entries:?}"
      );
      let after_entry = all_entries
        .iter()
        .find(|(n, _, _)| *n == "after_fn")
        .unwrap_or_else(|| panic!("{path}: after_fn missing in {all_entries:?}"));
      let expected_start = src.find(after_needle).unwrap();
      let expected_line = src[..expected_start].bytes().filter(|&b| b == b'\n').count();
      assert_eq!(after_entry.2, expected_line, "{path}: after_fn line mismatch");
      assert!(
        after_entry.1 >= expected_start && after_entry.1 <= expected_start + after_needle.len(),
        "{path}: after_fn byte offset {} out of expected anchor {expected_start}",
        after_entry.1
      );

      let mut expected_vpb = Vec::new();
      extractor.extract_product_encoded(path, &src, src.len() as u64, 77, &mut expected_vpb);
      let mut owned_buf = src.clone();
      let orig_ptr = owned_buf.as_ptr();
      let orig_cap = owned_buf.capacity();
      let mut actual_vpb = Vec::new();
      extractor.extract_product_encoded_owned(
        path,
        &mut owned_buf,
        src.len() as u64,
        77,
        &mut actual_vpb,
      );
      assert_eq!(actual_vpb, expected_vpb, "{path}: owned vs borrowed .vpb diverged");
      assert_eq!(owned_buf.as_ptr(), orig_ptr, "{path}: owned buffer reallocated");
      assert_eq!(owned_buf.capacity(), orig_cap, "{path}: owned capacity changed");
    }
  }

  #[test]
  fn safety_guards_reject_code_closures_macros_and_interpolations() {
    let pad = "0, 1, 2, 3, 4, 5, 6, 7,\n".repeat(8);
    let check_rejected = |lang: SupportLang, src: &str, why: &str| {
      let profile = profile_for(lang).expect("profile");
      assert!(
        static_data_table_included_ranges_with_min(profile, src, 64).is_none(),
        "{lang:?} should NOT exclude ({why})"
      );
    };

    check_rejected(
      SupportLang::C,
      &format!("static int t[] = {{\n{pad}#ifdef FOO\n  99,\n#endif\n}};\n"),
      "#ifdef inside initializer",
    );
    check_rejected(
      SupportLang::C,
      &format!("int x = {{\n{pad}({{ int a = 1; a; }})\n}};\n"),
      "GNU statement expression",
    );
    check_rejected(
      SupportLang::Cpp,
      &format!("auto t = {{\n{pad}[]() {{ return 1 }}\n}};\n"),
      "C++ lambda",
    );
    check_rejected(
      SupportLang::C,
      &format!("#define BIG_TBL static int t[] = {{ \\\n{}0 }};\n", "  1, 2, 3, 4, \\\n".repeat(10)),
      "inside #define macro",
    );
    check_rejected(
      SupportLang::C,
      &format!("/* static int t[] = {{\n{pad}}}; */\n"),
      "inside block comment",
    );
    check_rejected(
      SupportLang::Cpp,
      &format!("const char *r = R\"RAW(static int t[] = {{\n{pad}}};)RAW\";\n"),
      "inside C++ raw string",
    );

    let rust_ok = format!("pub static TBL: &'static [u32] = &[\n{pad}];\n");
    assert!(
      static_data_table_included_ranges_with_min(profile_for(SupportLang::Rust).unwrap(), &rust_ok, 64)
        .is_some(),
      "Rust &'static lifetime must not block valid static array table"
    );
    check_rejected(
      SupportLang::Rust,
      &format!("const T: &[fn()] = &[\n{pad}|| {{ do_work() }},\n];\n"),
      "Rust closure block inside array",
    );
    check_rejected(
      SupportLang::TypeScript,
      &format!("const obj = {{\n  a: 1,\n  /* {pad} */\n  run() {{ return helper(); }}\n}};\n"),
      "TS object method",
    );
    check_rejected(
      SupportLang::JavaScript,
      &format!("const handlers = [\n{pad}(x) => handle(x)\n];\n"),
      "JS arrow function",
    );
    check_rejected(
      SupportLang::JavaScript,
      &format!("const tpl = [\n{pad}`val=${{compute()}}`\n];\n"),
      "JS template literal",
    );
    check_rejected(
      SupportLang::Python,
      &format!("DISPATCH = {{\n  'a': lambda x: x + 1,\n  # {pad}\n}}\n"),
      "Python lambda",
    );
    check_rejected(
      SupportLang::Python,
      &format!("MSGS = [\n{pad}f'hello {{user}}',\n]\n"),
      "Python f-string",
    );
    check_rejected(
      SupportLang::Go,
      &format!("var handlers = []func(){{\n  func() {{ work() }},\n  // {pad}\n}}\n"),
      "Go func literal",
    );
    check_rejected(
      SupportLang::Java,
      &format!("Runnable r = new Runnable() {{\n  // {pad}\n  public void run() {{}}\n}};\n"),
      "Java anonymous class",
    );
    check_rejected(
      SupportLang::Java,
      &format!("Runnable[] r = new Runnable[] {{\n  // {pad}\n  () -> work()\n}};\n"),
      "Java lambda inside array",
    );
    check_rejected(
      SupportLang::Ruby,
      &format!("T = [\n{pad}\"val #{{call()}}\",\n]\n"),
      "Ruby string interpolation",
    );
    check_rejected(
      SupportLang::Swift,
      &format!("let t = [\n{pad}\"val \\(call())\",\n]\n"),
      "Swift string interpolation",
    );
    check_rejected(
      SupportLang::Elixir,
      &format!("t = [\n{pad}\"val #{{call()}}\",\n]\n"),
      "Elixir string interpolation",
    );
    check_rejected(
      SupportLang::Bash,
      &format!("TBL=(\n  $(compute)\n  # {pad}\n)\n"),
      "Bash command substitution",
    );
    check_rejected(
      SupportLang::Kotlin,
      &format!("val t = listOf(\n{pad}{{ doWork() }}\n)\n"),
      "Kotlin lambda inside listOf",
    );
    check_rejected(
      SupportLang::OCaml,
      &format!("let t = [\n  fun x -> x + 1;\n  (* {pad} *)\n]\n"),
      "OCaml anonymous function inside list",
    );
    check_rejected(
      SupportLang::Haskell,
      &format!("t = [\n  \\x -> x + 1,\n  {{- {pad} -}}\n]\n"),
      "Haskell lambda inside list",
    );
    check_rejected(
      SupportLang::Nix,
      &format!("t = [\n  (x: x + 1)\n  # {pad}\n];\n"),
      "Nix lambda inside list",
    );
    check_rejected(
      SupportLang::Hcl,
      &format!("locals {{\n  t = [\n{pad}\"${{var.x}}\"\n  ]\n}}\n"),
      "HCL template interpolation",
    );
  }

  #[test]
  fn deeply_nested_js_templates_and_csharp_verbatim_interpolated_strings_are_safe() {
    // 1. 44,000 nested `` `${ `` templates (~132 KiB >= DATA_TABLE_MIN_BYTES) must scan
    //    iteratively without overflowing the thread stack.
    let mut nested = String::with_capacity(140_000);
    nested.push_str("const x = ");
    for _ in 0..44_000 {
      nested.push_str("`${");
    }
    assert!(nested.len() >= crate::pipeline::MIN_LPT_BYTES as usize);
    assert!(
      static_data_table_included_ranges(SgLang::Builtin(SupportLang::JavaScript), &nested)
        .is_none(),
      "unclosed deeply nested JS template must return None without stack overflow"
    );

    // 2. C# `@$"..."` / `$@"..."` verbatim interpolated strings ending in a backslash fail
    //    safe to a full parse instead of inverting outer string parity.
    let pad = "0, 1, 2, 3, 4, 5, 6, 7,\n".repeat(6000);
    let cs_at_dollar = format!(
      "class C {{\n  string p = @$\"C:\\\";\n  static readonly int[] T = new int[] {{\n{pad}  }};\n  string s = \"ok\";\n}}\n"
    );
    assert!(
      static_data_table_included_ranges(SgLang::Builtin(SupportLang::CSharp), &cs_at_dollar)
        .is_none(),
      "C# `@$\"C:\\\"` must fail safe to full parse without outer string desync"
    );
    let cs_dollar_at = cs_at_dollar.replace("@$\"", "$@\"");
    assert!(
      static_data_table_included_ranges(SgLang::Builtin(SupportLang::CSharp), &cs_dollar_at)
        .is_none(),
      "C# `$@\"C:\\\"` must fail safe to full parse without outer string desync"
    );
  }
}
