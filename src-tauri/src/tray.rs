//! System tray icon and clean quit handoff.
//!
//! Closing the main window only hides it. The tray menu restores the window
//! and owns the real Quit action. Quit asks the webview to flush pending chat
//! saves first, then exits through the normal `RunEvent::Exit` cleanup. If the
//! webview does not answer, a short fallback timer exits anyway.

use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use serde::Serialize;
use tauri::{
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    AppHandle, Emitter, Manager, Runtime,
};

const TRAY_ID: &str = "mikrotitan-tray";
const MENU_SHOW: &str = "tray-show";
const MENU_HIDE: &str = "tray-hide";
const MENU_QUIT: &str = "tray-quit";
const QUIT_FALLBACK: Duration = Duration::from_secs(3);
static QUIT_REQUESTED: AtomicBool = AtomicBool::new(false);

/// Event sent from the tray Quit item to the webview before final exit.
pub const QUIT_REQUESTED_EVENT: &str = "app://quit-requested";

#[derive(Clone, Serialize)]
struct QuitRequested {
    source: &'static str,
}

/// Creates the tray icon during app setup. Failure is returned so a broken
/// build cannot start with close-to-tray enabled but no tray icon to restore.
pub fn setup(app: &mut tauri::App) -> tauri::Result<()> {
    let show = MenuItem::with_id(app, MENU_SHOW, "Show MikroTitan", true, None::<&str>)?;
    let hide = MenuItem::with_id(app, MENU_HIDE, "Hide MikroTitan", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, MENU_QUIT, "Quit MikroTitan", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show, &hide, &quit])?;

    let mut builder = TrayIconBuilder::with_id(TRAY_ID)
        .menu(&menu)
        .show_menu_on_left_click(false)
        .tooltip("MikroTitan")
        .on_menu_event(|app, event| match event.id.as_ref() {
            MENU_SHOW => show_main_window(app),
            MENU_HIDE => hide_main_window(app),
            MENU_QUIT => request_quit(app),
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                show_main_window(tray.app_handle());
            }
        });
    if let Some(icon) = app.default_window_icon().cloned() {
        builder = builder.icon(icon);
    }
    builder.build(app)?;
    Ok(())
}

pub fn show_main_window<R: Runtime>(app: &AppHandle<R>) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

pub fn hide_main_window<R: Runtime>(app: &AppHandle<R>) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.hide();
    }
}

/// Ask the webview to flush dirty chat sessions, then exit. A 3 second fallback
/// covers a missing or wedged webview. `RunEvent::Exit` stops every child.
pub fn request_quit<R: Runtime>(app: &AppHandle<R>) {
    if QUIT_REQUESTED.swap(true, Ordering::SeqCst) {
        return;
    }
    if app
        .emit(QUIT_REQUESTED_EVENT, QuitRequested { source: "tray" })
        .is_err()
    {
        app.exit(0);
        return;
    }
    let handle = app.clone();
    std::thread::spawn(move || {
        std::thread::sleep(QUIT_FALLBACK);
        handle.exit(0);
    });
}

/// Final step of the tray Quit handshake, called after the webview flushed.
#[tauri::command]
pub fn quit_app(app: AppHandle) {
    QUIT_REQUESTED.store(true, Ordering::SeqCst);
    app.exit(0);
}
