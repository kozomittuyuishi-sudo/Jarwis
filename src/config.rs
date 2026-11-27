use crate::RuntimeError;
use serde_json::Value;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    pub config_dir: PathBuf,
    pub brain_settings: Value,
    pub brain_registry: Value,
}

impl RuntimeConfig {
    pub fn load(config_dir: impl AsRef<Path>) -> Result<Self, RuntimeError> {
        let config_dir = config_dir.as_ref().to_path_buf();
        let settings_path = config_dir.join("brain_config.json");
        let registry_path = config_dir.join("brain_registry.json");

        let brain_settings = read_json_object(&settings_path)?;
        let brain_registry = read_json_object(&registry_path)?;

        Ok(Self {
            config_dir,
            brain_settings,
            brain_registry,
        })
    }

    pub fn brain_mode(&self) -> Option<&str> {
        self.brain_settings
            .get("brain_mode")
            .and_then(Value::as_str)
    }
}

pub fn discover_config_dir() -> Result<PathBuf, RuntimeError> {
    if let Some(path) = env::var_os("JARWIS_CONFIG_DIR") {
        return Ok(PathBuf::from(path));
    }

    if let Some(path) = env::var_os("JARWIS_HOME") {
        return Ok(PathBuf::from(path).join("configuration"));
    }

    let mut roots = Vec::new();
    if let Ok(current_dir) = env::current_dir() {
        roots.extend(current_dir.ancestors().map(Path::to_path_buf));
    }
    if let Ok(executable) = env::current_exe() {
        if let Some(parent) = executable.parent() {
            roots.extend(parent.ancestors().map(Path::to_path_buf));
        }
    }

    roots
        .into_iter()
        .map(|root| root.join("configuration"))
        .find(|config_dir| config_dir.join("brain_config.json").is_file())
        .ok_or(RuntimeError::ConfigDirectoryNotFound)
}

fn read_json_object(path: &Path) -> Result<Value, RuntimeError> {
    let contents = fs::read_to_string(path).map_err(|source| RuntimeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let value: Value =
        serde_json::from_str(&contents).map_err(|source| RuntimeError::InvalidJson {
            path: path.to_path_buf(),
            source,
        })?;

    if !value.is_object() {
        return Err(RuntimeError::InvalidConfig {
            path: path.to_path_buf(),
            reason: "expected a JSON object".to_owned(),
        });
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_config_dir() -> PathBuf {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            env::temp_dir().join(format!("jarwis-runtime-config-{}-{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create test config directory");
        path
    }

    #[test]
    fn loads_existing_settings_without_dropping_unknown_fields() {
        let dir = temp_config_dir();
        fs::write(
            dir.join("brain_config.json"),
            r#"{"brain_mode":"cloud","custom_setting":{"enabled":true}}"#,
        )
        .expect("write settings");
        fs::write(
            dir.join("brain_registry.json"),
            r#"{"brains":[{"id":"local"}],"custom_registry_field":7}"#,
        )
        .expect("write registry");

        let config = RuntimeConfig::load(&dir).expect("load config");
        assert_eq!(config.brain_mode(), Some("cloud"));
        assert_eq!(
            config.brain_settings["custom_setting"]["enabled"],
            Value::Bool(true)
        );
        assert_eq!(config.brain_registry["custom_registry_field"], 7);

        fs::remove_dir_all(dir).expect("remove test config directory");
    }

    #[test]
    fn rejects_non_object_configuration() {
        let dir = temp_config_dir();
        fs::write(dir.join("brain_config.json"), "[]").expect("write settings");

        let error = RuntimeConfig::load(&dir).expect_err("array config must fail");
        assert!(matches!(error, RuntimeError::InvalidConfig { .. }));

        fs::remove_dir_all(dir).expect("remove test config directory");
    }
}
