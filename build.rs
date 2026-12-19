// SPDX-License-Identifier: Apache-2.0
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Variant {
    suffix: &'static str,
    defines: &'static [&'static str],
}

const VARIANTS: &[Variant] = &[
    Variant { suffix: "amd",       defines: &["-DPROFILE_AMD=1", "-DUSE_SUBGROUP=1"] },
    Variant { suffix: "nvidia",    defines: &["-DPROFILE_NVIDIA=1", "-DUSE_SUBGROUP=1"] },
    Variant { suffix: "universal", defines: &["-DPROFILE_UNIVERSAL=1"] },
];

const SHADERS: &[(&str, &str)] = &[
    ("stage1_spd_pyramid",    "shaders/stage1_spd_pyramid.comp"),
    ("stage2_flow_refine",    "shaders/stage2_flow_refine.comp"),
    ("stage3_synth_easu_osd", "shaders/stage3_synth_easu_osd.comp"),
];

fn detect_compiler() -> (&'static str, bool) {
    if Command::new("glslangValidator").arg("--version").output().is_ok() {
        ("glslangValidator", true)
    } else if Command::new("glslc").arg("--version").output().is_ok() {
        ("glslc", false)
    } else {
        panic!("Neither `glslangValidator` nor `glslc` found in PATH.");
    }
}

fn compile_shader(compiler: &str, is_glslang: bool, src: &Path, out: &Path, defines: &[&str]) {
    let mut cmd = Command::new(compiler);
    if is_glslang {
        cmd.args(["-V", "--target-env", "vulkan1.3", "-Ishaders"]);
    } else {
        cmd.args(["--target-env=vulkan1.3", "-Ishaders", "-O"]);
    }
    for d in defines {
        cmd.arg(d);
    }
    cmd.arg("-o").arg(out).arg(src);

    let output = cmd.output().expect("Failed to spawn GLSL compiler");
    if !output.status.success() {
        panic!(
            "Shader compilation failed for {} -> {}\nSTDOUT:\n{}\nSTDERR:\n{}",
            src.display(),
            out.display(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let (compiler, is_glslang) = detect_compiler();
    for (name, rel_path) in SHADERS {
        let src = Path::new(rel_path);
        for var in VARIANTS {
            let out_file = out_dir.join(format!("{}_{}.spv", name, var.suffix));
            compile_shader(compiler, is_glslang, src, &out_file, var.defines);
        }
    }
}
