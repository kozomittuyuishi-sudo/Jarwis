use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

macro_rules! string_enum {
    ($name:ident, $default:ident, {$($variant:ident => $value:literal),+ $(,)?}) => {
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub enum $name {
            $($variant,)+
            Other(String),
        }

        impl Default for $name {
            fn default() -> Self {
                Self::$default
            }
        }

        impl $name {
            pub fn as_str(&self) -> &str {
                match self {
                    $(Self::$variant => $value,)+
                    Self::Other(value) => value,
                }
            }
        }

        impl Serialize for $name {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: Serializer,
            {
                serializer.serialize_str(self.as_str())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: Deserializer<'de>,
            {
                let value = String::deserialize(deserializer)?;
                Ok(match value.as_str() {
                    $($value => Self::$variant,)+
                    _ => Self::Other(value),
                })
            }
        }
    };
}

#[derive(Debug, Clone, Default, PartialEq)]
pub enum TargetType {
    File,
    Directory,
    #[default]
    Unknown,
    Other(String),
    OtherValue(Value),
}

impl TargetType {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::File => Some("FILE"),
            Self::Directory => Some("DIRECTORY"),
            Self::Unknown => Some("UNKNOWN"),
            Self::Other(value) => Some(value),
            Self::OtherValue(_) => None,
        }
    }
}

impl Serialize for TargetType {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            Self::File => serializer.serialize_str("FILE"),
            Self::Directory => serializer.serialize_str("DIRECTORY"),
            Self::Unknown => serializer.serialize_str("UNKNOWN"),
            Self::Other(value) => serializer.serialize_str(value),
            Self::OtherValue(value) => value.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for TargetType {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        Ok(match value {
            Value::String(value) => match value.as_str() {
                "FILE" => Self::File,
                "DIRECTORY" => Self::Directory,
                "UNKNOWN" => Self::Unknown,
                _ => Self::Other(value),
            },
            value => Self::OtherValue(value),
        })
    }
}

string_enum!(ResolutionMode, Unspecified, {
    AbsolutePath => "ABSOLUTE_PATH",
    RelativePath => "RELATIVE_PATH",
    WorkspaceRelative => "WORKSPACE_RELATIVE",
    NamedScope => "NAMED_SCOPE",
    SmartSearch => "SMART_SEARCH",
    ContextReference => "CONTEXT_REFERENCE",
    Unspecified => "UNSPECIFIED",
});

string_enum!(ResolutionMethod, NoResolution, {
    AbsolutePath => "ABSOLUTE_PATH",
    RelativePath => "RELATIVE_PATH",
    WorkspaceRelative => "WORKSPACE_RELATIVE",
    NamedScope => "NAMED_SCOPE",
    SmartSearch => "SMART_SEARCH",
    ContextReference => "CONTEXT_REFERENCE",
    NoResolution => "NONE",
});

string_enum!(ResolutionStatus, Resolved, {
    Resolved => "RESOLVED",
    NotFound => "NOT_FOUND",
    Ambiguous => "AMBIGUOUS",
    InvalidTarget => "INVALID_TARGET",
    InvalidScope => "INVALID_SCOPE",
    ScopeNotFound => "SCOPE_NOT_FOUND",
    OutsideScope => "OUTSIDE_SCOPE",
    MissingContext => "MISSING_CONTEXT",
    UnsupportedReference => "UNSUPPORTED_REFERENCE",
});

string_enum!(ExistenceState, Unknown, {
    ExistsFile => "EXISTS_FILE",
    ExistsDirectory => "EXISTS_DIRECTORY",
    NotExists => "NOT_EXISTS",
    Unknown => "UNKNOWN",
});

string_enum!(ActionHint, Unspecified, {
    Access => "ACCESS",
    Read => "READ",
    List => "LIST",
    Create => "CREATE",
    Write => "WRITE",
    Append => "APPEND",
    Delete => "DELETE",
    MoveSource => "MOVE_SOURCE",
    MoveDestination => "MOVE_DESTINATION",
    CopySource => "COPY_SOURCE",
    CopyDestination => "COPY_DESTINATION",
    RenameSource => "RENAME_SOURCE",
    RenameDestination => "RENAME_DESTINATION",
    Unspecified => "UNSPECIFIED",
});

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetReference {
    pub original_target: String,
    #[serde(default)]
    pub target_type: TargetType,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub resolution_mode: ResolutionMode,
    #[serde(default)]
    pub action: ActionHint,
    #[serde(default)]
    pub context: Map<String, Value>,
    #[serde(default)]
    pub raw_text: Option<String>,
}

impl TargetReference {
    pub fn new(original_target: impl Into<String>) -> Self {
        Self {
            original_target: original_target.into(),
            target_type: TargetType::default(),
            scope: None,
            resolution_mode: ResolutionMode::default(),
            action: ActionHint::default(),
            context: Map::new(),
            raw_text: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedTarget {
    pub original_target: String,
    pub resolved_path: Option<String>,
    pub target_type: TargetType,
    pub status: ResolutionStatus,
    pub method: ResolutionMethod,
    #[serde(default)]
    pub existence_state: ExistenceState,
    #[serde(default)]
    pub candidates: Vec<String>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub metadata: Map<String, Value>,
}

impl ResolvedTarget {
    pub fn is_resolved(&self) -> bool {
        self.status == ResolutionStatus::Resolved
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn target_reference_matches_python_wire_shape_and_defaults() {
        let reference = TargetReference::new(r"D:\Jarwis\test.txt");
        assert_eq!(
            serde_json::to_value(&reference).expect("serialize reference"),
            json!({
                "original_target": r"D:\Jarwis\test.txt",
                "target_type": "UNKNOWN",
                "scope": null,
                "resolution_mode": "UNSPECIFIED",
                "action": "UNSPECIFIED",
                "context": {},
                "raw_text": null
            })
        );

        let decoded: TargetReference =
            serde_json::from_value(json!({"original_target": "test.txt"}))
                .expect("deserialize reference with defaults");
        assert_eq!(decoded, TargetReference::new("test.txt"));
    }

    #[test]
    fn resolved_target_matches_python_wire_shape_and_resolution_property() {
        let mut metadata = Map::new();
        metadata.insert("source".to_owned(), json!("workspace"));
        let resolved = ResolvedTarget {
            original_target: "test.txt".to_owned(),
            resolved_path: Some(r"C:\Jarwis\test.txt".to_owned()),
            target_type: TargetType::File,
            status: ResolutionStatus::Resolved,
            method: ResolutionMethod::WorkspaceRelative,
            existence_state: ExistenceState::ExistsFile,
            candidates: Vec::new(),
            error: None,
            metadata,
        };

        assert!(resolved.is_resolved());
        assert_eq!(
            serde_json::to_value(&resolved).expect("serialize result"),
            json!({
                "original_target": "test.txt",
                "resolved_path": r"C:\Jarwis\test.txt",
                "target_type": "FILE",
                "status": "RESOLVED",
                "method": "WORKSPACE_RELATIVE",
                "existence_state": "EXISTS_FILE",
                "candidates": [],
                "error": null,
                "metadata": {"source": "workspace"}
            })
        );
    }

    #[test]
    fn unknown_enum_strings_round_trip_for_forward_compatibility() {
        let unknown: TargetType =
            serde_json::from_value(json!("FUTURE_TARGET_KIND")).expect("deserialize enum");
        assert_eq!(unknown, TargetType::Other("FUTURE_TARGET_KIND".to_owned()));
        assert_eq!(
            serde_json::to_value(unknown).expect("serialize enum"),
            json!("FUTURE_TARGET_KIND")
        );
    }

    #[test]
    fn preserves_python_accepted_target_type_json_values() {
        let values = [
            json!(7),
            json!(-3),
            json!(7.25),
            json!("7"),
            json!(null),
            json!(true),
            json!({"future": "type"}),
            json!(["FILE"]),
            json!(9223372036854775808123456789_i128),
        ];

        for value in values {
            let reference: TargetReference = serde_json::from_value(json!({
                "original_target": "example.txt",
                "target_type": value,
            }))
            .expect("deserialize Python-accepted value");
            let output = serde_json::to_value(reference).expect("serialize reference");
            assert_eq!(output["target_type"], value);
        }
    }

    #[test]
    fn missing_target_type_uses_python_default() {
        let reference: TargetReference =
            serde_json::from_value(json!({"original_target": "example.txt"}))
                .expect("deserialize reference");
        assert_eq!(reference.target_type, TargetType::Unknown);
    }
}
