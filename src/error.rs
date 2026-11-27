use std::error::Error;
use std::fmt;
use std::path::PathBuf;

#[derive(Debug)]
pub enum RuntimeError {
    ConfigDirectoryNotFound,
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    InvalidJson {
        path: PathBuf,
        source: serde_json::Error,
    },
    InvalidConfig {
        path: PathBuf,
        reason: String,
    },
    InvalidArgument(String),
    DuplicateModule(&'static str),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConfigDirectoryNotFound => write!(
                formatter,
                "could not find configuration\\brain_config.json; set JARWIS_CONFIG_DIR or JARWIS_HOME"
            ),
            Self::Io { path, source } => {
                write!(formatter, "could not read {}: {source}", path.display())
            }
            Self::InvalidJson { path, source } => {
                write!(formatter, "invalid JSON in {}: {source}", path.display())
            }
            Self::InvalidConfig { path, reason } => {
                write!(formatter, "invalid configuration {}: {reason}", path.display())
            }
            Self::InvalidArgument(reason) => write!(formatter, "invalid command line: {reason}"),
            Self::DuplicateModule(name) => {
                write!(formatter, "runtime module registered more than once: {name}")
            }
        }
    }
}

impl Error for RuntimeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::InvalidJson { source, .. } => Some(source),
            _ => None,
        }
    }
}
