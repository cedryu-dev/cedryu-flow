// SPDX-License-Identifier: Apache-2.0
mod config;
mod process_guard;
mod server;
mod ui_http;

use cedryu_layer::NESTED_WAYLAND_SOCKET_NAME;
use cedryu_ipc::{runtime_socket_path, runtime_telemetry_path};
use std::path::PathBuf;

fn print_help() {
    println!(
        "cedryud v{}\n\
\
\
Usage: cedryud [OPTIONS]\n\
\
Options:\n\
  --ui            Serve desktop control panel on 127.0.0.1 (token-protected)\n\
  --open          Open panel URL in browser/app window (implies --ui)\n\
  --app           Prefer Chromium/Chrome --app window when opening\n\
  --port PORT     Bind local HTTP UI to a specific localhost port (default: 0)\n\
  --ui-dir PATH   Override static UI directory (ui/ + locales/)\n\
  -h, --help      Show this help message",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let mut serve_ui = false;
    let mut open_ui = false;
    let mut app_mode = false;
    let mut port: u16 = 0;
    let mut ui_dir: Option<PathBuf> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--ui" => serve_ui = true,
            "--open" => {
                serve_ui = true;
                open_ui = true;
            }
            "--app" => {
                serve_ui = true;
                open_ui = true;
                app_mode = true;
            }
            "--port" => {
                let val = args.next().unwrap_or_else(|| "0".to_string());
                port = val.parse::<u16>().unwrap_or(0);
            }
            "--ui-dir" => {
                ui_dir = args.next().map(PathBuf::from);
            }
            "-h" | "--help" => {
                print_help();
                return;
            }
            other => {
                eprintln!("[cedryud] Unknown option: {other}");
                std::process::exit(1);
            }
        }
    }

    let state = server::default_state();
    let locale_str = match state.lock() {
        Ok(g) => {
            g.publish_idle_locale_if_stale();
            g.config.resolved_locale().as_bcp47_str()
        }
        Err(_) => "en",
    };

    let uds_listener = match server::bind_daemon_socket() {
        Ok(l) => Some(l),
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && serve_ui => {
            eprintln!("[cedryud] {e} (continuing in standalone UI mode)");
            None
        }
        Err(e) => {
            eprintln!("[cedryud] Failed to bind socket: {e}");
            std::process::exit(1);
        }
    };

    println!(
        "[cedryud v{}] Ready | Wayland: {} | Locale: {} | SHM: {} | Sock: {}",
        env!("CARGO_PKG_VERSION"),
        NESTED_WAYLAND_SOCKET_NAME,
        locale_str,
        runtime_telemetry_path().display(),
        runtime_socket_path().display(),
    );

    if serve_ui {
        if let Some(listener) = uds_listener {
            let st_cl = std::sync::Arc::clone(&state);
            std::thread::spawn(move || server::serve_uds(listener, st_cl));
        }
        let Some(root) = ui_http::resolve_ui_root(ui_dir.as_deref()) else {
            eprintln!("[cedryud] Could not locate Cedryu UI assets (ui/index.html + locales/).");
            std::process::exit(1);
        };
        let http_listener = match ui_http::bind_ui_http(port) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[cedryud] Failed to bind localhost UI HTTP port: {e}");
                std::process::exit(1);
            }
        };
        let addr = http_listener.local_addr().expect("local_addr");
        let token = ui_http::generate_token();
        let url = format!("http://127.0.0.1:{}/?token={token}", addr.port());
        println!("[cedryud] Control Panel: {url} (assets: {})", root.display());
        if open_ui {
            ui_http::open_browser(&url, app_mode);
        }
        ui_http::serve_ui_http(http_listener, root, token, state);
    } else if let Some(listener) = uds_listener {
        server::serve_uds(listener, state);
    }
}
