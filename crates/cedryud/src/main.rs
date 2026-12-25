// SPDX-License-Identifier: Apache-2.0
use cedryu_ipc::{
    locale::AppLocale, runtime_socket_path, runtime_telemetry_path, SharedTelemetryBuffer,
    TelemetrySnapshot,
};
use cedryu_layer::NESTED_WAYLAND_SOCKET_NAME;

fn main() {
    let locale = AppLocale::detect_adaptive("auto", None);
    let telemetry = SharedTelemetryBuffer::new();

    let snap = TelemetrySnapshot {
        locale_bcp47: locale.as_bcp47_bytes(),
        ..TelemetrySnapshot::default()
    };
    telemetry.publish(&snap);

    println!(
        "[cedryud v{}] Cedryu Flow Daemon Ready | Wayland: {} | Locale: {} | SHM: {} | Sock: {}",
        env!("CARGO_PKG_VERSION"),
        NESTED_WAYLAND_SOCKET_NAME,
        locale.as_bcp47_str(),
        runtime_telemetry_path().display(),
        runtime_socket_path().display(),
    );
}
