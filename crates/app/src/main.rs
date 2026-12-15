//! Live face detection demo: pick a camera, see boxes, confidence and head pose.
//!
//! The same code runs as a native window and, compiled to WebAssembly, in the
//! browser. Detection is pure CPU work on the gray frame; the GPU only draws.

mod app;
mod camera;
mod clock;
mod overlay;

/// Title of the native window.
#[cfg(not(target_arch = "wasm32"))]
const TITLE: &str = "Face Cascade";

/// Starts the native window.
#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    env_logger::init();

    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_inner_size([1100.0, 720.0]),
        ..Default::default()
    };

    eframe::run_native(
        TITLE,
        options,
        Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
    )
}

/// Starts the app on the page's canvas.
#[cfg(target_arch = "wasm32")]
fn main() {
    use eframe::wasm_bindgen::JsCast as _;

    eframe::WebLogger::init(log::LevelFilter::Info).ok();

    wasm_bindgen_futures::spawn_local(async {
        let canvas = web_sys::window()
            .and_then(|window| window.document())
            .and_then(|document| document.get_element_by_id("app"))
            .and_then(|element| element.dyn_into::<web_sys::HtmlCanvasElement>().ok())
            .expect("index.html has a canvas with id `app`");
        let started = eframe::WebRunner::new()
            .start(
                canvas,
                eframe::WebOptions::default(),
                Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
            )
            .await;

        if let Err(error) = started {
            log::error!("failed to start: {error:?}");
        }
    });
}
