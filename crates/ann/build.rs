use std::path::PathBuf;

fn main() {
  println!("cargo:rustc-check-cfg=cfg(vorpal_has_sme2)");
  println!("cargo:rerun-if-changed=build.rs");
  println!("cargo:rerun-if-changed=src/encoder/sme2_kernels.c");

  let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
  let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
  if arch != "aarch64" || os != "macos" {
    return;
  }

  // Compile SME2 SMOPA kernels ONLY when the host C compiler accepts
  // `-march=armv8.6-a+sme+sme2` (never `-march=armv9-a`, which emits non-streaming
  // SVE instructions that trap with SIGILL on Apple Silicon) AND clang's compiler-rt
  // runtime archive providing `__arm_tpidr2_save`/`__arm_tpidr2_restore` is present
  // (rustc links with `-nodefaultlibs`, omitting `libclang_rt.osx.a` by default).
  let mut build = cc::Build::new();
  build
    .file("src/encoder/sme2_kernels.c")
    .opt_level(3)
    .flag("-march=armv8.6-a+sme+sme2")
    .flag("-ffp-contract=off")
    .flag("-mmacosx-version-min=11.0")
    .warnings(false);

  let Some(rt_dir) = clang_darwin_rt_dir(&build) else {
    return;
  };

  if build.try_compile("vorpal_sme2").is_ok() {
    println!("cargo:rustc-link-search=native={}", rt_dir.display());
    println!("cargo:rustc-link-lib=static=clang_rt.osx");
    println!("cargo:rustc-cfg=vorpal_has_sme2");
  }
}

fn clang_darwin_rt_dir(build: &cc::Build) -> Option<PathBuf> {
  let compiler = build.try_get_compiler().ok()?;
  let out = compiler
    .to_command()
    .arg("-print-resource-dir")
    .output()
    .ok()?;
  if !out.status.success() {
    return None;
  }
  let dir = PathBuf::from(String::from_utf8(out.stdout).ok()?.trim())
    .join("lib")
    .join("darwin");
  dir.join("libclang_rt.osx.a").is_file().then_some(dir)
}
