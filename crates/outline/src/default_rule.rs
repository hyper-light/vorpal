//! Bundled outline extractor rules.
//!
//! Built-ins use the same YAML schema as user-provided `--outline-rules`
//! files. Keeping them data-driven preserves the same loading and execution path
//! for built-in and custom languages.

pub const DEFAULT_OUTLINE_RULES: &str = concat!(
  include_str!("default_rules/rust.yml"),
  "\n---\n",
  include_str!("default_rules/typescript.yml"),
  "\n---\n",
  include_str!("default_rules/javascript.yml"),
  "\n---\n",
  include_str!("default_rules/python.yml"),
  "\n---\n",
  include_str!("default_rules/go.yml"),
  "\n---\n",
  include_str!("default_rules/kotlin.yml"),
  "\n---\n",
  include_str!("default_rules/java.yml"),
  "\n---\n",
  include_str!("default_rules/swift.yml"),
  "\n---\n",
  include_str!("default_rules/csharp.yml"),
  "\n---\n",
  include_str!("default_rules/cpp.yml"),
  "\n---\n",
  include_str!("default_rules/c.yml"),
  "\n---\n",
  include_str!("default_rules/ruby.yml"),
  "\n---\n",
  include_str!("default_rules/php.yml"),
  "\n---\n",
  include_str!("default_rules/bash.yml"),
  "\n---\n",
  include_str!("default_rules/lua.yml"),
  "\n---\n",
  include_str!("default_rules/scala.yml"),
  "\n---\n",
  include_str!("default_rules/elixir.yml"),
  "\n---\n",
  include_str!("default_rules/haskell.yml"),
  "\n---\n",
  include_str!("default_rules/dart.yml"),
  "\n---\n",
  include_str!("default_rules/solidity.yml"),
  "\n---\n",
  include_str!("default_rules/hcl.yml"),
  "\n---\n",
  include_str!("default_rules/markdown.yml"),
  "\n---\n",
  include_str!("default_rules/nix.yml"),
  "\n---\n",
  include_str!("default_rules/json.yml"),
  "\n---\n",
  include_str!("default_rules/toml.yml"),
  "\n---\n",
  include_str!("default_rules/dockerfile.yml"),
  "\n---\n",
  include_str!("default_rules/make.yml"),
  "\n---\n",
  include_str!("default_rules/cmake.yml"),
  "\n---\n",
  include_str!("default_rules/ini.yml"),
  "\n---\n",
  include_str!("default_rules/xml.yml"),
  "\n---\n",
  include_str!("default_rules/proto.yml"),
  "\n---\n",
  include_str!("default_rules/graphql.yml"),
  "\n---\n",
  include_str!("default_rules/sql.yml"),
  "\n---\n",
  include_str!("default_rules/objectivec.yml"),
  "\n---\n",
  include_str!("default_rules/perl.yml"),
  "\n---\n",
  include_str!("default_rules/zig.yml"),
  "\n---\n",
  include_str!("default_rules/erlang.yml"),
  "\n---\n",
  include_str!("default_rules/ocaml.yml"),
  "\n---\n",
  include_str!("default_rules/r.yml"),
  "\n---\n",
  include_str!("default_rules/julia.yml"),
  "\n---\n",
  include_str!("default_rules/powershell.yml"),
  "\n---\n",
  include_str!("default_rules/yaml.yml"),
  "\n---\n",
  include_str!("default_rules/css.yml"),
  "\n---\n",
  include_str!("default_rules/html.yml"),
  "\n---\n",
  include_str!("default_rules/vue.yml"),
  "\n---\n",
  include_str!("default_rules/svelte.yml"),
  "\n---\n",
  include_str!("default_rules/astro.yml"),
  "\n---\n",
  include_str!("default_rules/jsdoc.yml"),
);

#[cfg(test)]
mod tests {
  use super::DEFAULT_OUTLINE_RULES;
  use crate::{
    combined_extractor::CombinedExtractors, extractor::parse_outline_rules, model::SymbolType,
  };
  use vorpal_core::tree_sitter::LanguageExt;
  use vorpal_language::SupportLang;

  fn rust_combined() -> CombinedExtractors<SupportLang> {
    let rules = parse_outline_rules::<SupportLang>(DEFAULT_OUTLINE_RULES)
      .expect("builtin outline rules should deserialize")
      .into_iter()
      .filter(|rule| rule.common().language == SupportLang::Rust)
      .collect::<Vec<_>>();
    CombinedExtractors::try_from(rules, &Default::default()).expect("rules should compile")
  }

  #[test]
  fn rust_builtin_rules_extract_file_outline() {
    let combined = rust_combined();
    let grep = SupportLang::Rust.grep(
      r#"
pub use crate::api::Parser;
use std::fmt;

pub struct Config {
  pub name: String,
  enabled: bool,
}

enum Mode {
  Fast,
  Slow,
  RuleConfig(#[from] RuleConfigError),
  Predicate(#[from] RuleSerializeError),
  Template(#[from] TemplateFixError),
  Complex {
    /// nth-child syntax
    position: NthChildSimple,
    /// select the nth node that matches the rule, like CSS's of syntax
    of_rule: Option<Box<SerializableRule>>,
    /// matches from the end instead like CSS's nth-last-child
    #[serde(default)]
    reverse: bool,
  },
}

impl Config {
  pub fn new(name: String) -> Self {
    Self { name, enabled: true }
  }

  fn enabled(&self) -> bool {
    self.enabled
  }
}

fn helper() {}

mod tests {
  fn nested_helper() {}

  #[test]
  fn parses_config() {}
}
"#,
    );

    let items = combined.extract(grep.root()).collect::<Vec<_>>();
    let names = items
      .iter()
      .map(|item| item.entry.name.as_ref())
      .collect::<Vec<_>>();

    assert_eq!(
      names,
      vec![
        "crate::api::Parser",
        "std::fmt",
        "Config",
        "Mode",
        "Config",
        "helper",
        "tests"
      ]
    );

    let config = items
      .iter()
      .find(|item| item.entry.name == "Config" && item.entry.symbol_type == SymbolType::Struct)
      .expect("Config struct should be extracted");
    let fields = config
      .members
      .iter()
      .map(|member| (member.entry.name.as_ref(), member.is_public))
      .collect::<Vec<_>>();
    assert_eq!(fields, vec![("name", true), ("enabled", false)]);

    let mode = items
      .iter()
      .find(|item| item.entry.name == "Mode")
      .expect("Mode enum should be extracted");
    let variants = mode
      .members
      .iter()
      .map(|member| (member.entry.name.as_ref(), member.entry.signature.as_ref()))
      .collect::<Vec<_>>();
    assert_eq!(
      variants,
      vec![
        ("Fast", "Fast"),
        ("Slow", "Slow"),
        ("RuleConfig", "RuleConfig"),
        ("Predicate", "Predicate"),
        ("Template", "Template"),
        ("Complex", "Complex")
      ]
    );

    let implementation = items
      .iter()
      .find(|item| item.entry.name == "Config" && item.entry.symbol_type == SymbolType::Object)
      .expect("Config impl should be extracted");
    let methods = implementation
      .members
      .iter()
      .map(|member| (member.entry.name.as_ref(), member.is_public))
      .collect::<Vec<_>>();
    assert_eq!(methods, vec![("new", true), ("enabled", false)]);

    let tests = items
      .iter()
      .find(|item| item.entry.name == "tests")
      .expect("inline test module should be extracted");
    let members = tests
      .members
      .iter()
      .map(|member| (member.entry.symbol_type, member.entry.name.as_ref()))
      .collect::<Vec<_>>();
    assert_eq!(
      members,
      vec![
        (SymbolType::Function, "nested_helper"),
        (SymbolType::Function, "parses_config")
      ]
    );
  }

  #[test]
  fn rust_builtin_rules_scope_inline_modules_and_impls() {
    let combined = rust_combined();
    let grep = SupportLang::Rust.grep(
      r#"
mod tests {
  pub fn public_case() {}
  fn helper() -> bool { false }
  struct Fixture {}
  enum Mode { A }
}

trait Service {}

impl Service for Config {
  fn run(&self) {}
}

impl<T> Box<T> {
  pub fn value(&self) -> &T { todo!() }
}

impl Rewrite<String> {
  pub fn parse<L: Language>(&self, lang: &L) -> Result<Rewrite<MetaVariable>, TransformError> {
    todo!()
  }
}
"#,
    );

    let items = combined.extract(grep.root()).collect::<Vec<_>>();
    let names = items
      .iter()
      .map(|item| item.entry.name.as_ref())
      .collect::<Vec<_>>();

    // Impl names are the plain type identifier — generics/lifetimes live in the signature only.
    assert_eq!(names, vec!["tests", "Service", "Config", "Box", "Rewrite"]);

    let tests = items
      .iter()
      .find(|item| item.entry.name == "tests")
      .expect("inline test module should be extracted");
    let module_members = tests
      .members
      .iter()
      .map(|member| (member.entry.symbol_type, member.entry.name.as_ref()))
      .collect::<Vec<_>>();
    assert_eq!(
      module_members,
      vec![
        (SymbolType::Function, "public_case"),
        (SymbolType::Function, "helper"),
        (SymbolType::Struct, "Fixture"),
        (SymbolType::Enum, "Mode")
      ]
    );

    let trait_impl = items
      .iter()
      .find(|item| item.entry.signature == "impl Service for Config")
      .expect("trait impl should be extracted");
    let trait_impl_methods = trait_impl
      .members
      .iter()
      .map(|member| member.entry.name.as_ref())
      .collect::<Vec<_>>();
    assert_eq!(trait_impl_methods, vec!["run"]);

    let generic_impl = items
      .iter()
      .find(|item| item.entry.signature == "impl<T> Box<T>")
      .expect("generic impl should be extracted");
    assert_eq!(
      generic_impl.entry.name, "Box",
      "name strips generics; the signature keeps them"
    );
    let generic_impl_methods = generic_impl
      .members
      .iter()
      .map(|member| member.entry.name.as_ref())
      .collect::<Vec<_>>();
    assert_eq!(generic_impl_methods, vec!["value"]);

    let rewrite_impl = items
      .iter()
      .find(|item| item.entry.signature == "impl Rewrite<String>")
      .expect("impl with type arguments should be extracted");
    let rewrite_methods = rewrite_impl
      .members
      .iter()
      .map(|member| {
        (
          member.entry.name.as_ref(),
          member.entry.signature.as_ref(),
          member.is_public,
        )
      })
      .collect::<Vec<_>>();
    assert_eq!(
      rewrite_methods,
      vec![(
        "parse",
        "pub fn parse<L: Language>(&self, lang: &L) -> Result<Rewrite<MetaVariable>, TransformError>",
        true
      )]
    );
  }

  #[test]
  fn rust_builtin_rules_extract_tokio_declaration_shapes() {
    let combined = rust_combined();
    let grep = SupportLang::Rust.grep(
      r#"
pub(super) struct Cell<T: Future, S> {
  pub(super) header: Header,
  core: Core<T, S>,
}

pub(crate) struct Launch(Vec<Arc<Worker>>);

struct Local<T>(T);

pub(super) enum Scheduler<T> {
  CurrentThread(T),
  MultiThread,
}

enum Stage<T: Future> {
  Running(T),
  Finished,
}

pub fn spawn<F>(&self, future: F) -> JoinHandle<F::Output>
where
  F: Future + Send + 'static,
  F::Output: Send + 'static,
{
  todo!()
}

pub(crate) fn block_in_place<F, R>(f: F) -> R
where
  F: FnOnce() -> R,
{
  f()
}

fn with_current<R>(f: impl FnOnce(Option<&Context>) -> R) -> R {
  f(None)
}

impl<T: Future> CoreStage<T> {
  pub(super) fn with_mut<R>(&self, f: impl FnOnce(*mut Stage<T>) -> R) -> R {
    todo!()
  }

  fn with_core<F, R>(&self, f: F) -> R
  where
    F: FnOnce(&mut Core) -> R,
  {
    todo!()
  }
}
"#,
    );

    let items = combined.extract(grep.root()).collect::<Vec<_>>();
    let item_shapes = items
      .iter()
      .map(|item| {
        (
          item.entry.symbol_type,
          item.entry.name.as_ref(),
          item.is_exported,
        )
      })
      .collect::<Vec<_>>();

    assert_eq!(
      item_shapes,
      vec![
        (SymbolType::Struct, "Cell", true),
        (SymbolType::Struct, "Launch", true),
        (SymbolType::Struct, "Local", false),
        (SymbolType::Enum, "Scheduler", true),
        (SymbolType::Enum, "Stage", false),
        (SymbolType::Function, "spawn", true),
        (SymbolType::Function, "block_in_place", true),
        (SymbolType::Function, "with_current", false),
        (SymbolType::Object, "CoreStage", false),
      ]
    );

    let scheduler = items
      .iter()
      .find(|item| item.entry.name == "Scheduler")
      .expect("restricted visibility generic enum should be extracted");
    let variants = scheduler
      .members
      .iter()
      .map(|member| member.entry.name.as_ref())
      .collect::<Vec<_>>();
    assert_eq!(variants, vec!["CurrentThread", "MultiThread"]);

    let implementation = items
      .iter()
      .find(|item| item.entry.name == "CoreStage")
      .expect("generic impl should be extracted");
    let methods = implementation
      .members
      .iter()
      .map(|member| {
        (
          member.entry.name.as_ref(),
          member.entry.signature.as_ref(),
          member.is_public,
        )
      })
      .collect::<Vec<_>>();
    assert_eq!(
      methods,
      vec![
        (
          "with_mut",
          "pub(super) fn with_mut<R>(&self, f: impl FnOnce(*mut Stage<T>) -> R) -> R",
          true
        ),
        (
          "with_core",
          "fn with_core<F, R>(&self, f: F) -> R where F: FnOnce(&mut Core) -> R,",
          false
        ),
      ]
    );
  }

  #[test]
  fn rust_builtin_rules_extract_async_functions_and_methods() {
    let combined = rust_combined();
    let grep = SupportLang::Rust.grep(
      r#"
pub async fn exported_async() -> usize { 1 }

async fn private_async<T: Send>(input: T)
where
  T: Clone,
{
  todo!()
}

mod api {
  pub async fn nested_async() {}
  async fn hidden_async() {}
}

struct Client;

impl Client {
  pub async fn connect<T>(&self, item: T) -> Result<(), ()>
  where
    T: Send,
  {
    Ok(())
  }

  async fn close(&self) {}
}

trait Service {
  async fn poll(&self);
  async fn defaulted<T>(&self) -> usize
  where
    T: Send,
  {
    1
  }
}
"#,
    );

    let items = combined.extract(grep.root()).collect::<Vec<_>>();
    let item_shapes = items
      .iter()
      .map(|item| {
        (
          item.entry.symbol_type,
          item.entry.name.as_ref(),
          item.entry.signature.as_ref(),
          item.is_exported,
        )
      })
      .collect::<Vec<_>>();

    assert_eq!(
      item_shapes,
      vec![
        (
          SymbolType::Function,
          "exported_async",
          "pub async fn exported_async() -> usize",
          true
        ),
        (
          SymbolType::Function,
          "private_async",
          "async fn private_async<T: Send>(input: T) where T: Clone,",
          false
        ),
        (SymbolType::Module, "api", "mod api", false),
        (SymbolType::Struct, "Client", "struct Client", false),
        (SymbolType::Object, "Client", "impl Client", false),
        (SymbolType::Interface, "Service", "trait Service", false),
      ]
    );

    let api = items
      .iter()
      .find(|item| item.entry.name == "api")
      .expect("module should be extracted");
    let module_functions = api
      .members
      .iter()
      .map(|member| {
        (
          member.entry.symbol_type,
          member.entry.name.as_ref(),
          member.entry.signature.as_ref(),
          member.is_public,
        )
      })
      .collect::<Vec<_>>();
    assert_eq!(
      module_functions,
      vec![
        (
          SymbolType::Function,
          "nested_async",
          "pub async fn nested_async()",
          true
        ),
        (
          SymbolType::Function,
          "hidden_async",
          "async fn hidden_async()",
          false
        ),
      ]
    );

    let implementation = items
      .iter()
      .find(|item| item.entry.signature == "impl Client")
      .expect("impl should be extracted");
    let impl_methods = implementation
      .members
      .iter()
      .map(|member| {
        (
          member.entry.name.as_ref(),
          member.entry.signature.as_ref(),
          member.is_public,
        )
      })
      .collect::<Vec<_>>();
    assert_eq!(
      impl_methods,
      vec![
        (
          "connect",
          "pub async fn connect<T>(&self, item: T) -> Result<(), ()> where T: Send,",
          true
        ),
        ("close", "async fn close(&self)", false),
      ]
    );

    let service = items
      .iter()
      .find(|item| item.entry.name == "Service")
      .expect("trait should be extracted");
    let trait_methods = service
      .members
      .iter()
      .map(|member| {
        (
          member.entry.name.as_ref(),
          member.entry.signature.as_ref(),
          member.is_public,
        )
      })
      .collect::<Vec<_>>();
    assert_eq!(
      trait_methods,
      vec![
        ("poll", "async fn poll(&self)", true),
        ("defaulted", "async fn defaulted<T>(&self) -> usize where T: Send,", true),
      ]
    );
  }

  fn combined_for(lang: SupportLang) -> CombinedExtractors<SupportLang> {
    let rules = parse_outline_rules::<SupportLang>(DEFAULT_OUTLINE_RULES)
      .expect("builtin outline rules should deserialize")
      .into_iter()
      .filter(|rule| rule.common().language == lang)
      .collect::<Vec<_>>();
    CombinedExtractors::try_from(rules, &Default::default()).expect("rules should compile")
  }

  #[test]
  fn ruby_transparent_modules_extract_nested_classes_modules_singletons_and_constants() {
    let combined = combined_for(SupportLang::Ruby);

    // Repro 1: class inside module retains all members (constant, singleton method, instance method).
    let repro1 = SupportLang::Ruby.grep(
      r#"
module ActiveSupport
  class MessageEncryptor < Codec
    CONST = 1
    def self.key_len
      32
    end
    def encrypt_and_sign(value)
      value
    end
  end
end
"#,
    );
    let items1 = combined.extract(repro1.root()).collect::<Vec<_>>();
    let shapes1 = items1
      .iter()
      .map(|i| (i.entry.symbol_type, i.entry.name.as_ref()))
      .collect::<Vec<_>>();
    assert_eq!(
      shapes1,
      vec![
        (SymbolType::Module, "ActiveSupport"),
        (SymbolType::Class, "MessageEncryptor"),
      ]
    );
    let encryptor = items1
      .iter()
      .find(|i| i.entry.name == "MessageEncryptor")
      .expect("MessageEncryptor class should be extracted");
    let encryptor_members = encryptor
      .members
      .iter()
      .map(|m| (m.entry.symbol_type, m.entry.name.as_ref()))
      .collect::<Vec<_>>();
    assert_eq!(
      encryptor_members,
      vec![
        (SymbolType::Constant, "CONST"),
        (SymbolType::Method, "key_len"),
        (SymbolType::Method, "encrypt_and_sign"),
      ]
    );

    // Repro 2: nested modules, module constants, module `def self.*`, and methods in nested modules.
    let repro2 = SupportLang::Ruby.grep(
      r#"
module ActionController
  module RequestForgeryProtection
    CONST = 2
    def self.setup
      LOCAL_INSIDE_SINGLETON = 99
    end
    module ClassMethods
      def protect_from_forgery
        LOCAL_INSIDE_METHOD = 88
      end
    end
    def verify_same_origin_request
      true
    end
  end
end
"#,
    );
    let items2 = combined.extract(repro2.root()).collect::<Vec<_>>();
    let shapes2 = items2
      .iter()
      .map(|i| (i.entry.symbol_type, i.entry.name.as_ref()))
      .collect::<Vec<_>>();
    assert_eq!(
      shapes2,
      vec![
        (SymbolType::Module, "ActionController"),
        (SymbolType::Module, "RequestForgeryProtection"),
        (SymbolType::Constant, "CONST"),
        (SymbolType::Function, "setup"),
        (SymbolType::Module, "ClassMethods"),
        (SymbolType::Function, "protect_from_forgery"),
        (SymbolType::Function, "verify_same_origin_request"),
      ]
    );

    // `class << self` (`singleton_class`): inside both a class in a module AND directly in a module.
    let singleton_cls = SupportLang::Ruby.grep(
      r#"
module M
  class C
    class << self
      def foo
        1
      end
    end
  end
  class << self
    def bar
      2
    end
  end
end
"#,
    );
    let items3 = combined.extract(singleton_cls.root()).collect::<Vec<_>>();
    let shapes3 = items3
      .iter()
      .map(|i| {
        let mems = i
          .members
          .iter()
          .map(|m| (m.entry.symbol_type, m.entry.name.as_ref()))
          .collect::<Vec<_>>();
        (i.entry.symbol_type, i.entry.name.as_ref(), mems)
      })
      .collect::<Vec<_>>();
    assert_eq!(
      shapes3,
      vec![
        (SymbolType::Module, "M", vec![]),
        (SymbolType::Class, "C", vec![(SymbolType::Method, "foo")]),
        (SymbolType::Function, "bar", vec![]),
      ]
    );

    // Idiomatic Ruby `class -> module` and `class -> class` namespaces must keep extracting nested
    // methods (`collect_scoped_members` descends rather than `skip_subtree()`-ing inner bodies).
    let nested_in_class = SupportLang::Ruby.grep(
      r#"
module ActionDispatch
  class Cookies
    module ChainedCookieJars
      def permanent
        1
      end
    end
    class CookieJar
      def fetch
        2
      end
    end
    def call
      3
    end
  end
end
"#,
    );
    let items4 = combined.extract(nested_in_class.root()).collect::<Vec<_>>();
    let shapes4 = items4
      .iter()
      .map(|i| {
        let mems = i
          .members
          .iter()
          .map(|m| (m.entry.symbol_type, m.entry.name.as_ref()))
          .collect::<Vec<_>>();
        (i.entry.symbol_type, i.entry.name.as_ref(), mems)
      })
      .collect::<Vec<_>>();
    assert_eq!(
      shapes4,
      vec![
        (SymbolType::Module, "ActionDispatch", vec![]),
        (
          SymbolType::Class,
          "Cookies",
          vec![
            (SymbolType::Method, "permanent"),
            (SymbolType::Method, "fetch"),
            (SymbolType::Method, "call"),
          ],
        ),
      ]
    );
  }

  #[test]
  fn transparent_containers_expose_body_items_across_languages() {
    // Julia `module`
    let jl = combined_for(SupportLang::Julia);
    let jl_grep = SupportLang::Julia.grep(
      r#"
module MyMod
  struct Point
    x::Int
  end
  function f(x)
    x
  end
  const K = 1
end
"#,
    );
    let jl_items = jl
      .extract(jl_grep.root())
      .map(|i| (i.entry.symbol_type, i.entry.name.to_string()))
      .collect::<Vec<_>>();
    assert_eq!(
      jl_items,
      vec![
        (SymbolType::Module, "MyMod".to_string()),
        (SymbolType::Struct, "Point".to_string()),
        (SymbolType::Function, "f".to_string()),
        (SymbolType::Constant, "K".to_string()),
      ]
    );

    // OCaml `module` and `module type`
    let ml = combined_for(SupportLang::OCaml);
    let ml_grep = SupportLang::OCaml.grep(
      r#"
module M = struct
  let f x = x
  type t = A | B
end
module type S = sig
  type u
end
"#,
    );
    let ml_items = ml
      .extract(ml_grep.root())
      .map(|i| (i.entry.symbol_type, i.entry.name.to_string()))
      .collect::<Vec<_>>();
    assert_eq!(
      ml_items,
      vec![
        (SymbolType::Module, "M".to_string()),
        (SymbolType::Function, "f".to_string()),
        (SymbolType::Enum, "t".to_string()),
        (SymbolType::Interface, "S".to_string()),
        (SymbolType::Class, "u".to_string()),
      ]
    );

    // TypeScript & TSX `export declare module "..."` and namespaces (zero duplicate Module items)
    for lang in [SupportLang::TypeScript, SupportLang::Tsx] {
      let ts = combined_for(lang);
      let ts_grep = lang.grep(
        r#"
export declare module "my-mod" {
  export function foo(): void;
  export interface Bar { x: number; }
}
declare module "plain-mod" {
  export function baz(): void;
}
export namespace Outer {
  namespace Inner {
    export function insideInner(): void {}
  }
  export function insideOuter(): void {}
}
declare namespace AmbientNs {
  export function ambFn(): void;
}
export declare namespace ExportAmbientNs {
  export function expAmbFn(): void;
}
"#,
      );
      let ts_items = ts
        .extract(ts_grep.root())
        .map(|i| (i.entry.symbol_type, i.entry.name.to_string(), i.is_exported))
        .collect::<Vec<_>>();
      assert_eq!(
        ts_items,
        vec![
          (SymbolType::Module, "my-mod".to_string(), true),
          (SymbolType::Function, "foo".to_string(), true),
          (SymbolType::Interface, "Bar".to_string(), true),
          (SymbolType::Module, "plain-mod".to_string(), true),
          (SymbolType::Function, "baz".to_string(), true),
          (SymbolType::Module, "Outer".to_string(), true),
          (SymbolType::Module, "Inner".to_string(), false),
          (SymbolType::Function, "insideInner".to_string(), true),
          (SymbolType::Function, "insideOuter".to_string(), true),
          (SymbolType::Module, "AmbientNs".to_string(), true),
          (SymbolType::Function, "ambFn".to_string(), true),
          (SymbolType::Module, "ExportAmbientNs".to_string(), true),
          (SymbolType::Function, "expAmbFn".to_string(), true),
        ],
        "failed for {lang:?}"
      );
    }

    // Elixir `defprotocol` and `defimpl`
    let ex = combined_for(SupportLang::Elixir);
    let ex_grep = SupportLang::Elixir.grep(
      r#"
defprotocol Printable do
  def format(data)
end
defimpl Printable, for: Integer do
  def format(data), do: data
end
"#,
    );
    let ex_items = ex
      .extract(ex_grep.root())
      .map(|i| (i.entry.symbol_type, i.entry.name.to_string()))
      .collect::<Vec<_>>();
    assert_eq!(
      ex_items,
      vec![
        (SymbolType::Interface, "Printable".to_string()),
        (SymbolType::Function, "format".to_string()),
        (SymbolType::Class, "Printable".to_string()),
        (SymbolType::Function, "format".to_string()),
      ]
    );

    // Perl block `package Foo { sub bar {} }` (nested in tree-sitter-perl AST) + flat `package`
    let pl = combined_for(SupportLang::Perl);
    let pl_grep = SupportLang::Perl.grep(
      r#"
package BlockPkg {
  sub inside_block { 1 }
}
package FlatPkg;
sub after_flat { 2 }
"#,
    );
    let pl_items = pl
      .extract(pl_grep.root())
      .map(|i| (i.entry.symbol_type, i.entry.name.to_string()))
      .collect::<Vec<_>>();
    assert_eq!(
      pl_items,
      vec![
        (SymbolType::Module, "BlockPkg".to_string()),
        (SymbolType::Function, "inside_block".to_string()),
        (SymbolType::Module, "FlatPkg".to_string()),
        (SymbolType::Function, "after_flat".to_string()),
      ]
    );

    // C# file-scoped namespace (sibling in tree-sitter-c-sharp AST; already extracts body types)
    let cs = combined_for(SupportLang::CSharp);
    let cs_grep = SupportLang::CSharp.grep(
      r#"
namespace Foo.Bar;
public class C { public void M() {} }
"#,
    );
    let cs_items = cs
      .extract(cs_grep.root())
      .map(|i| (i.entry.symbol_type, i.entry.name.to_string()))
      .collect::<Vec<_>>();
    assert_eq!(
      cs_items,
      vec![
        (SymbolType::Module, "Foo.Bar".to_string()),
        (SymbolType::Class, "C".to_string()),
      ]
    );
  }
}
