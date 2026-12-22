use std::sync::{Arc, Mutex};

use async_trait::async_trait;

use crate::settings::ComputerUseConfig;

use super::cache::{SnapshotCache, SnapshotKey};
use super::harness::{BatchInput, BatchStep, ComputerHarness, HarnessRequestContext};
use super::types::{AppInfo, AppSnapshot, AxWalkLimits, IndexedElement, PointTarget};

/// Deterministic harness for Linux CI and unit tests.
pub struct MockHarness {
    config: ComputerUseConfig,
    /// The digits batches pressed, shown once there are any.
    display: Arc<Mutex<String>>,
    /// Whether the scripted Mac is locked.
    pub(super) locked: Arc<std::sync::atomic::AtomicBool>,
    /// The files opened, each with the app it was opened in.
    pub(super) opened: Arc<Mutex<Vec<(String, std::path::PathBuf)>>>,
    /// The web page the window shows.
    pub(super) page: Arc<Mutex<Option<String>>>,
    /// Whether the "+" button is one that confirms.
    pub(super) confirms: Arc<std::sync::atomic::AtomicBool>,
}

impl MockHarness {
    pub fn new(config: ComputerUseConfig) -> Self {
        Self {
            config,
            display: Arc::default(),
            locked: Arc::default(),
            opened: Arc::default(),
            page: Arc::default(),
            confirms: Arc::default(),
        }
    }

    fn calculator_snapshot(&self, generation: u64, image: bool) -> AppSnapshot {
        let mut snapshot = AppSnapshot {
            generation,
            bundle_id: "com.apple.calculator".to_string(),
            app_name: "Calculator".to_string(),
            pid: 4242,
            window_id: 99,
            window_title: "Calculator".to_string(),
            document: None,
            page: self.page.lock().unwrap().clone(),
            elements: vec![
                IndexedElement {
                    index: 1,
                    role: "AXButton".to_string(),
                    title: "7".to_string(),
                    enabled: true,
                    bounds: Some(super::types::ElementBounds {
                        x: 10.0,
                        y: 20.0,
                        width: 40.0,
                        height: 40.0,
                    }),
                    subrole: None,
                    interactive: true,
                    ..Default::default()
                },
                IndexedElement {
                    index: 2,
                    role: "AXButton".to_string(),
                    title: "+".to_string(),
                    default_button: self.confirms.load(std::sync::atomic::Ordering::SeqCst),
                    enabled: true,
                    bounds: None,
                    subrole: None,
                    interactive: true,
                    ..Default::default()
                },
            ],
            truncated: false,
            png: if image {
                vec![0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0]
            } else {
                Vec::new()
            },
        };
        let display = self.display.lock().unwrap().clone();
        if !display.is_empty() {
            snapshot.elements.push(IndexedElement {
                role: "AXStaticText".to_string(),
                title: display,
                ..Default::default()
            });
        }
        snapshot
    }
}

#[derive(Default)]
struct ScriptedInput {
    searching: bool,
    display: Arc<Mutex<String>>,
}

impl BatchInput for ScriptedInput {
    fn bind_open(&mut self, _: &IndexedElement) -> Result<(), String> {
        Ok(())
    }
    fn perform(&mut self, step: &BatchStep) -> Result<bool, String> {
        match step {
            BatchStep::Find => self.searching = true,
            BatchStep::WaitSearch | BatchStep::TypeSearch(_) => return Ok(self.searching),
            BatchStep::Key(key) if key.chars().all(|c| c.is_ascii_digit()) => {
                self.display.lock().unwrap().push_str(key)
            }
            // Any button clears the display.
            BatchStep::Open(_) => self.display.lock().unwrap().clear(),
            BatchStep::Key(_) | BatchStep::Enter => (),
            _ => return Err("Scripted Calculator has no editable field or scroll pane".into()),
        }
        Ok(true)
    }
}

#[async_trait]
impl ComputerHarness for MockHarness {
    fn screen_is_locked(&self) -> bool {
        self.locked.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn check_permissions(&self) -> Result<(), String> {
        Ok(())
    }

    fn begin_batch(
        &self,
        _: &AppInfo,
        _: &AppSnapshot,
        _: bool,
    ) -> Result<Box<dyn BatchInput>, String> {
        Ok(Box::new(ScriptedInput {
            display: self.display.clone(),
            ..Default::default()
        }))
    }

    async fn list_apps(&self) -> Result<Vec<AppInfo>, String> {
        Ok(vec![AppInfo {
            name: "Calculator".to_string(),
            bundle_id: "com.apple.calculator".to_string(),
            pid: 4242,
        }])
    }

    async fn open_file(&self, app: &AppInfo, file: &std::path::Path) -> Result<(), String> {
        self.opened
            .lock()
            .unwrap()
            .push((app.bundle_id.clone(), file.to_path_buf()));
        Ok(())
    }

    async fn launch_app(&self, app: &str) -> Result<AppInfo, String> {
        if app.eq_ignore_ascii_case("calculator")
            || app.eq_ignore_ascii_case("com.apple.calculator")
        {
            return Ok(AppInfo {
                name: "Calculator".to_string(),
                bundle_id: "com.apple.calculator".to_string(),
                pid: 4242,
            });
        }
        Err(format!(
            "Mock harness can only launch Calculator, not '{app}'"
        ))
    }

    async fn get_app_state(
        &self,
        app: &str,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<AppSnapshot, String> {
        let _limits = AxWalkLimits::from_config(&self.config);
        if !app.eq_ignore_ascii_case("calculator")
            && !app.eq_ignore_ascii_case("com.apple.calculator")
        {
            return Err(format!(
                "Mock harness only supports Calculator, not '{app}'"
            ));
        }
        let key = SnapshotKey {
            task_id: ctx.task_id.clone(),
            session_id: ctx.session_id.clone(),
            bundle_id: "com.apple.calculator".to_string(),
        };
        let snap = self.calculator_snapshot(0, ctx.capture_image);
        Ok(cache.store(key, snap))
    }

    async fn capture_screenshot(&self, app: &AppInfo) -> Result<AppSnapshot, String> {
        let app = &app.bundle_id;
        if !app.eq_ignore_ascii_case("calculator")
            && !app.eq_ignore_ascii_case("com.apple.calculator")
        {
            return Err(format!(
                "Mock harness only supports Calculator, not '{app}'"
            ));
        }
        // Image only: no cache.store, so the element generation is not advanced.
        let mut snap = self.calculator_snapshot(0, true);
        snap.elements.clear();
        Ok(snap)
    }

    async fn activate_app(
        &self,
        app: &str,
        generation: Option<u64>,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<AppSnapshot, String> {
        let key = snapshot_key(app, ctx)?;
        if let Some(generation) = generation {
            cache.validate_generation(&key, generation)?;
        }
        let mut snap = self.calculator_snapshot(generation.unwrap_or(0), ctx.capture_image);
        snap.window_title = "Calculator (active)".to_string();
        Ok(cache.store(key, snap))
    }

    /// The scripted Calculator window: a floating panel of another app
    /// covers its top-left corner (x and y under 100), a sheet's default
    /// button sits along its bottom (y from 900), and everything else is an
    /// unnamed group inside the window.
    async fn point_target(&self, app: &str, x: f64, y: f64) -> PointTarget {
        let calculator = app.eq_ignore_ascii_case("calculator")
            || app.eq_ignore_ascii_case("com.apple.calculator");
        if !calculator || (x < 100.0 && y < 100.0) {
            return PointTarget::Unidentified;
        }
        if y >= 900.0 {
            return PointTarget::InApp(IndexedElement {
                role: "AXButton".to_string(),
                enabled: true,
                interactive: true,
                default_button: true,
                in_dialog: true,
                ..Default::default()
            });
        }
        PointTarget::InApp(IndexedElement {
            role: "AXGroup".to_string(),
            enabled: true,
            ..Default::default()
        })
    }

    async fn click(
        &self,
        app: &str,
        generation: u64,
        element_index: Option<u32>,
        _x: Option<f64>,
        _y: Option<f64>,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<(AppSnapshot, Option<u32>, &'static str), String> {
        let key = snapshot_key(app, ctx)?;
        if let Some(index) = element_index {
            let _el = cache.element_by_index(&key, generation, index)?;
        }
        let mut snap = self.calculator_snapshot(generation, ctx.capture_image);
        snap.window_title = "Calculator (clicked)".to_string();
        // Mirror the real harness's method tag so tests exercise the
        // coordinate-vs-element distinction (unverified-click gating).
        let method = if element_index.is_none() && _x.is_some() && _y.is_some() {
            "coordinate"
        } else {
            "mock"
        };
        Ok((cache.store(key, snap), element_index, method))
    }

    async fn type_text(
        &self,
        app: &str,
        generation: u64,
        element_index: Option<u32>,
        _text: &str,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<AppSnapshot, String> {
        let key = snapshot_key(app, ctx)?;
        cache.validate_generation(&key, generation)?;
        if let Some(index) = element_index {
            // Validate the targeted element exists, mirroring the macOS focus step.
            let _ = cache.element_by_index(&key, generation, index)?;
        }
        Ok(cache.store(key, self.calculator_snapshot(generation, ctx.capture_image)))
    }

    async fn press_key(
        &self,
        app: &str,
        generation: u64,
        _key: &str,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<AppSnapshot, String> {
        let key = snapshot_key(app, ctx)?;
        cache.validate_generation(&key, generation)?;
        Ok(cache.store(key, self.calculator_snapshot(generation, ctx.capture_image)))
    }

    async fn scroll(
        &self,
        app: &str,
        generation: u64,
        element_index: Option<u32>,
        _direction: &str,
        _pages: f64,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<(AppSnapshot, Option<u32>), String> {
        let key = snapshot_key(app, ctx)?;
        match element_index {
            Some(index) => {
                let _el = cache.element_by_index(&key, generation, index)?;
            }
            None => {
                cache.validate_generation(&key, generation)?;
            }
        }
        Ok((
            cache.store(key, self.calculator_snapshot(generation, ctx.capture_image)),
            element_index,
        ))
    }

    async fn set_value(
        &self,
        app: &str,
        generation: u64,
        element_index: u32,
        _value: &str,
        ctx: &HarnessRequestContext,
        cache: &mut SnapshotCache,
    ) -> Result<(AppSnapshot, u32), String> {
        let key = snapshot_key(app, ctx)?;
        let _el = cache.element_by_index(&key, generation, element_index)?;
        Ok((
            cache.store(key, self.calculator_snapshot(generation, ctx.capture_image)),
            element_index,
        ))
    }
}

fn snapshot_key(app: &str, ctx: &HarnessRequestContext) -> Result<SnapshotKey, String> {
    if !app.eq_ignore_ascii_case("calculator") && !app.eq_ignore_ascii_case("com.apple.calculator")
    {
        return Err(format!(
            "Mock harness only supports Calculator, not '{app}'"
        ));
    }
    Ok(SnapshotKey {
        task_id: ctx.task_id.clone(),
        session_id: ctx.session_id.clone(),
        bundle_id: "com.apple.calculator".to_string(),
    })
}
