fn cedryu_read_shader<P: AsRef<std::path::Path>>(p: P) -> std::io::Result<String> {
    let path = p.as_ref();
    if path.exists() {
        return std::fs::read_to_string(path);
    }
    let root = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".into()))
        .join("../../shaders");
    if let Some(fname) = path.file_name() {
        for sub in ["lite", "common", "deep", ""] {
            let cand = if sub.is_empty() { root.join(fname) } else { root.join(sub).join(fname) };
            if cand.exists() {
                return std::fs::read_to_string(cand);
            }
        }
    }
    std::fs::read_to_string(path)
}

// SPDX-License-Identifier: Apache-2.0
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Variant {
    suffix: &'static str,
    defines: &'static [&'static str],
    run_spirv_opt: bool,
}

const VARIANTS: &[Variant] = &[
    Variant {
        suffix: "amd_w32",
        defines: &["-DPROFILE_AMD=1", "-DUSE_SUBGROUP=1", "-DUSE_SHUFFLE=1", "-DUSE_QUAD=1"],
        run_spirv_opt: false,
    },
    Variant {
        suffix: "amd_w64",
        defines: &["-DPROFILE_AMD=1", "-DAMD_WAVE64=1", "-DUSE_SUBGROUP=1", "-DUSE_SHUFFLE=1"],
        run_spirv_opt: false,
    },
    Variant {
        suffix: "nvidia",
        defines: &["-DPROFILE_NVIDIA=1", "-DUSE_SUBGROUP=1", "-DUSE_SHUFFLE=1"],
        run_spirv_opt: true,
    },
    Variant {
        suffix: "intel",
        defines: &["-DPROFILE_INTEL=1", "-DUSE_SUBGROUP=1"],
        run_spirv_opt: false,
    },
    Variant {
        suffix: "universal_sg",
        defines: &["-DPROFILE_UNIVERSAL=1", "-DUSE_SUBGROUP=1"],
        run_spirv_opt: false,
    },
    Variant {
        suffix: "universal",
        defines: &["-DPROFILE_UNIVERSAL=1"],
        run_spirv_opt: false,
    },
];

const SHADERS: &[(&str, &str)] = &[
    ("stage1_spd_pyramid",    "../../shaders/lite/stage1_spd_pyramid.comp"),
    ("stage2_flow_refine",    "../../shaders/lite/stage2_flow_refine.comp"),
    ("stage3_synth_easu_osd", "../../shaders/lite/stage3_synth_easu_osd.comp"),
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

fn has_spirv_opt() -> bool {
    Command::new("spirv-opt")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn compile_shader(
    compiler: &str,
    is_glslang: bool,
    use_spirv_opt: bool,
    src: &Path,
    out: &Path,
    defines: &[&str],
) {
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

    if is_glslang && use_spirv_opt {
        let opt_out = Command::new("spirv-opt")
            .args(["-O", "--target-env=vulkan1.3"])
            .arg(out)
            .arg("-o")
            .arg(out)
            .output()
            .expect("Failed to spawn spirv-opt");
        if !opt_out.status.success() {
            panic!(
                "spirv-opt failed for {}\nSTDERR:\n{}",
                out.display(),
                String::from_utf8_lossy(&opt_out.stderr)
            );
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=../../shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let (compiler, is_glslang) = detect_compiler();
    let use_spirv_opt = has_spirv_opt();
    for (name, rel_path) in SHADERS {
        let src = Path::new(rel_path);
        for var in VARIANTS {
            let out_file = out_dir.join(format!("{}_{}.spv", name, var.suffix));
            compile_shader(
                compiler,
                is_glslang,
                use_spirv_opt && var.run_spirv_opt,
                src,
                &out_file,
                var.defines,
            );
        }
    }
    for (name, rel_path) in [
        ("stage2b_splat", "../../shaders/lite/stage2b_splat.comp"),
        ("stage2c_midflow", "../../shaders/lite/stage2c_midflow.comp"),
    ] {
        let out_file = out_dir.join(format!("{}.spv", name));
        compile_shader(compiler, is_glslang, false, Path::new(rel_path), &out_file, &[]);
    }
}
