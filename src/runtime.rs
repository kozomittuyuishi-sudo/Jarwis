use crate::config::RuntimeConfig;
use crate::logging;
use crate::RuntimeError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModuleId {
    Configuration,
    Diagnostics,
}

impl ModuleId {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Configuration => "configuration",
            Self::Diagnostics => "diagnostics",
        }
    }
}

#[derive(Debug, Default)]
pub struct ModuleRegistry {
    modules: Vec<ModuleId>,
}

impl ModuleRegistry {
    pub fn register(&mut self, module: ModuleId) -> Result<(), RuntimeError> {
        if self.modules.contains(&module) {
            return Err(RuntimeError::DuplicateModule(module.as_str()));
        }
        self.modules.push(module);
        Ok(())
    }

    pub fn modules(&self) -> &[ModuleId] {
        &self.modules
    }
}

#[derive(Debug)]
pub struct Runtime {
    config: RuntimeConfig,
    modules: ModuleRegistry,
    stopped: bool,
}

impl Runtime {
    pub fn initialize(config_dir: impl AsRef<std::path::Path>) -> Result<Self, RuntimeError> {
        let config = RuntimeConfig::load(config_dir)?;
        let mut modules = ModuleRegistry::default();
        modules.register(ModuleId::Configuration)?;
        modules.register(ModuleId::Diagnostics)?;

        logging::event(
            "INFO",
            "runtime_initialized",
            &format!(
                "configuration loaded from {}; {} foundation modules registered",
                config.config_dir.display(),
                modules.modules().len()
            ),
        );

        Ok(Self {
            config,
            modules,
            stopped: false,
        })
    }

    pub fn config(&self) -> &RuntimeConfig {
        &self.config
    }

    pub fn modules(&self) -> &[ModuleId] {
        self.modules.modules()
    }

    pub fn shutdown(&mut self) {
        if !self.stopped {
            self.stopped = true;
            logging::event("INFO", "runtime_stopped", "runtime shut down cleanly");
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_config_dir() -> PathBuf {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "jarwis-runtime-lifecycle-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create test config directory");
        fs::write(path.join("brain_config.json"), r#"{"brain_mode":"local"}"#)
            .expect("write settings");
        fs::write(path.join("brain_registry.json"), r#"{"brains":[]}"#).expect("write registry");
        path
    }

    #[test]
    fn registers_foundation_modules_and_shuts_down_idempotently() {
        let dir = temp_config_dir();
        let mut runtime = Runtime::initialize(&dir).expect("initialize runtime");
        assert_eq!(
            runtime.modules(),
            &[ModuleId::Configuration, ModuleId::Diagnostics]
        );

        runtime.shutdown();
        runtime.shutdown();
        drop(runtime);
        fs::remove_dir_all(dir).expect("remove test config directory");
    }

    #[test]
    fn registry_rejects_duplicate_modules() {
        let mut registry = ModuleRegistry::default();
        registry
            .register(ModuleId::Configuration)
            .expect("register module");
        assert!(matches!(
            registry.register(ModuleId::Configuration),
            Err(RuntimeError::DuplicateModule("configuration"))
        ));
    }
}
