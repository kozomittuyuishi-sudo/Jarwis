//! Typed PPB/QUIPS wire contracts. This module contains data models only.

use crate::directory_control_contract::{
    DirectoryExecutionError, DirectoryExecutionOutcome, DirectoryExecutionRequest,
};
use crate::target_resolution::{ResolvedTarget, TargetReference};
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use std::fmt;

macro_rules! open_string_enum {
    ($name:ident { $($variant:ident => $wire:literal),+ $(,)? }) => {
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub enum $name {
            $($variant,)+
            Other(String),
        }

        impl $name {
            pub fn as_str(&self) -> &str {
                match self {
                    $(Self::$variant => $wire,)+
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
                    $($wire => Self::$variant,)+
                    _ => Self::Other(value),
                })
            }
        }
    };
}

/// A JSON field that preserves absent versus explicit null versus a value.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum FieldValue<T> {
    #[default]
    Missing,
    Null,
    Value(T),
}

impl<T> FieldValue<T> {
    pub fn is_missing(&self) -> bool {
        matches!(self, Self::Missing)
    }
}

impl<T> Serialize for FieldValue<T>
where
    T: Serialize,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            Self::Missing | Self::Null => serializer.serialize_none(),
            Self::Value(value) => value.serialize(serializer),
        }
    }
}

impl<'de, T> Deserialize<'de> for FieldValue<T>
where
    T: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct FieldVisitor<T>(std::marker::PhantomData<T>);

        impl<'de, T> Visitor<'de> for FieldVisitor<T>
        where
            T: Deserialize<'de>,
        {
            type Value = FieldValue<T>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("null or a value")
            }

            fn visit_none<E>(self) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(FieldValue::Null)
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(FieldValue::Null)
            }

            fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
            where
                D: Deserializer<'de>,
            {
                T::deserialize(deserializer).map(FieldValue::Value)
            }
        }

        deserializer.deserialize_option(FieldVisitor(std::marker::PhantomData))
    }
}

open_string_enum!(RequestCategory {
    SelfInfo => "SELF_INFO",
    Conversation => "CONVERSATION",
    FileOperation => "FILE_OPERATION",
    Memory => "MEMORY",
    Task => "TASK",
    Project => "PROJECT",
    WorkspaceQuery => "WORKSPACE_QUERY",
    Explanation => "EXPLANATION",
    General => "GENERAL",
    Unknown => "UNKNOWN",
});

open_string_enum!(RoutingDecision {
    DeterministicSelfInfo => "DETERMINISTIC_SELF_INFO",
    LegacyIntentRouter => "LEGACY_INTENT_ROUTER",
    LlmFallback => "LLM_FALLBACK",
});

open_string_enum!(PpbDomain {
    SelfInfo => "SELF_INFO",
    Directory => "DIRECTORY",
    Device => "DEVICE",
    GeneralLlm => "GENERAL_LLM",
    Unknown => "UNKNOWN",
});

open_string_enum!(PpbIntent {
    GetIdentity => "GET_IDENTITY",
    GetCapabilities => "GET_CAPABILITIES",
    GetLimitations => "GET_LIMITATIONS",
    GetArchitecture => "GET_ARCHITECTURE",
    GetBrainInfo => "GET_BRAIN_INFO",
    CurrentDirectory => "CURRENT_DIRECTORY",
    ListDirectory => "LIST_DIRECTORY",
    ReadFile => "READ_FILE",
    CreateFile => "CREATE_FILE",
    CreateFolder => "CREATE_FOLDER",
    WriteFile => "WRITE_FILE",
    AppendFile => "APPEND_FILE",
    SwitchDirectory => "SWITCH_DIRECTORY",
    Navigate => "NAVIGATE",
    Inspect => "INSPECT",
    Rename => "RENAME",
    Copy => "COPY",
    Move => "MOVE",
    Delete => "DELETE",
    Search => "SEARCH",
    Unknown => "UNKNOWN",
});

open_string_enum!(DesiredOutcome {
    OpenTarget => "OPEN_TARGET",
    OpenDirectory => "OPEN_DIRECTORY",
    NavigateDirectory => "NAVIGATE_DIRECTORY",
    DirectoryContents => "DIRECTORY_CONTENTS",
    FileContent => "FILE_CONTENT",
    ExplainTarget => "EXPLAIN_TARGET",
    ExplainFile => "EXPLAIN_FILE",
    ExplainResult => "EXPLAIN_RESULT",
    CreateFile => "CREATE_FILE",
    CreateDirectory => "CREATE_DIRECTORY",
    WriteFile => "WRITE_FILE",
    AppendFile => "APPEND_FILE",
    SearchFiles => "SEARCH_FILES",
    DeleteTarget => "DELETE_TARGET",
    RenameTarget => "RENAME_TARGET",
    MoveTarget => "MOVE_TARGET",
    CopyTarget => "COPY_TARGET",
    GeneralResponse => "GENERAL_RESPONSE",
    SelfInformation => "SELF_INFORMATION",
    ConversationContext => "CONVERSATION_CONTEXT",
    WorkspaceInformation => "WORKSPACE_INFORMATION",
    MemoryOperation => "MEMORY_OPERATION",
});

open_string_enum!(JarwisMode {
    Default => "DEFAULT",
    Conversation => "CONVERSATION",
    Action => "ACTION",
    Query => "QUERY",
});

open_string_enum!(ClassificationStatus {
    Classified => "CLASSIFIED",
    Uncertain => "UNCERTAIN",
    Unresolved => "UNRESOLVED",
});

open_string_enum!(IntentStatus {
    Pending => "PENDING",
    Ready => "READY",
    Running => "RUNNING",
    Success => "SUCCESS",
    Failed => "FAILED",
    Partial => "PARTIAL",
    Completed => "COMPLETED",
});

open_string_enum!(ArgumentKind {
    Text => "TEXT",
    Path => "PATH",
    Filename => "FILENAME",
    DirectoryName => "DIRECTORY_NAME",
    ProjectReference => "PROJECT_REFERENCE",
    OperationTarget => "OPERATION_TARGET",
    Quantity => "QUANTITY",
    Entity => "ENTITY",
    Unknown => "UNKNOWN",
});

open_string_enum!(CommandValidationState {
    Unvalidated => "UNVALIDATED",
    Valid => "VALID",
    Invalid => "INVALID",
});

open_string_enum!(ArgumentResolutionState {
    Unresolved => "UNRESOLVED",
    Resolved => "RESOLVED",
});

open_string_enum!(CapabilityState {
    Supported => "SUPPORTED",
    Unsupported => "UNSUPPORTED",
    Partial => "PARTIAL",
    Unavailable => "UNAVAILABLE",
});

open_string_enum!(Subsystem {
    Ppb => "PPB",
    Quips => "QUIPS",
    DirectoryControl => "DIRECTORY_CONTROL",
    TargetResolver => "TARGET_RESOLVER",
    Anvil => "ANVIL",
    CognitiveEngine => "COGNITIVE_ENGINE",
    WorkingMemory => "WORKING_MEMORY",
});

open_string_enum!(CoordinationStatus {
    Pending => "PENDING",
    Accepted => "ACCEPTED",
    Rejected => "REJECTED",
    Completed => "COMPLETED",
    Failed => "FAILED",
    Partial => "PARTIAL",
});

open_string_enum!(ErrorPhase {
    Parsing => "PARSING",
    Validation => "VALIDATION",
    Execution => "EXECUTION",
    Serialization => "SERIALIZATION",
    Contract => "CONTRACT",
});

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversationReference {
    pub id: String,
    #[serde(default, skip_serializing_if = "FieldValue::is_missing")]
    pub kind: FieldValue<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextReference {
    pub reference: String,
    #[serde(default)]
    pub source: FieldValue<String>,
    #[serde(default)]
    pub metadata: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IncomingRequest {
    pub original_input: String,
    #[serde(default, skip_serializing_if = "FieldValue::is_missing")]
    pub normalized_input: FieldValue<String>,
    #[serde(default, skip_serializing_if = "FieldValue::is_missing")]
    pub request_id: FieldValue<String>,
    #[serde(default, skip_serializing_if = "FieldValue::is_missing")]
    pub conversation: FieldValue<ConversationReference>,
    #[serde(default, skip_serializing_if = "FieldValue::is_missing")]
    pub current_mode: FieldValue<JarwisMode>,
    #[serde(default)]
    pub context_references: Vec<ContextReference>,
    #[serde(default)]
    pub metadata: Map<String, Value>,
    #[serde(default, flatten)]
    pub additional_fields: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContractDiagnostic {
    pub phase: ErrorPhase,
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub details: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestClassification {
    pub category: RequestCategory,
    pub status: ClassificationStatus,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub supporting_indicators: Vec<String>,
    #[serde(default)]
    pub unresolved: bool,
    #[serde(default)]
    pub diagnostics: Vec<ContractDiagnostic>,
    #[serde(default)]
    pub metadata: Map<String, Value>,
    #[serde(default, flatten)]
    pub additional_fields: Map<String, Value>,
}

/// QUIPS RequestUnderstanding wire representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestUnderstanding {
    pub action: String,
    pub target: Option<String>,
    pub target_type: String,
    pub domain: String,
    pub desired_outcome: String,
    #[serde(default)]
    pub destination: Option<String>,
    #[serde(default)]
    pub references: Vec<String>,
    #[serde(default)]
    pub context_requirements: Vec<String>,
    #[serde(default)]
    pub missing_information: Vec<String>,
    #[serde(default = "default_true")]
    pub is_complete: bool,
    #[serde(default)]
    pub semantic_reasoning_required: bool,
    #[serde(default)]
    pub content: Option<String>,
}

fn default_true() -> bool {
    true
}

/// QUIPS RequestUnit wire representation; field names match Python `to_dict()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestUnit {
    pub original_text: String,
    pub text: String,
    pub index: usize,
    pub is_compound: bool,
    pub category: RequestCategory,
    pub intent: String,
    pub confidence: String,
    #[serde(default)]
    pub legacy_intent: Option<String>,
    #[serde(default = "default_routing")]
    pub routing_decision: RoutingDecision,
    #[serde(default)]
    pub context_references: Vec<String>,
    #[serde(default)]
    pub depends_on: Vec<usize>,
    #[serde(default = "default_pending")]
    pub processing_status: IntentStatus,
    #[serde(default)]
    pub result_state: Option<String>,
    #[serde(default)]
    pub target_reference: Option<TargetReference>,
    #[serde(default)]
    pub destination_reference: Option<TargetReference>,
    #[serde(default)]
    pub understanding: Option<RequestUnderstanding>,
    #[serde(default)]
    pub original_segment: Option<String>,
    #[serde(default)]
    pub connectors: Vec<String>,
    #[serde(default, flatten)]
    pub additional_fields: Map<String, Value>,
}

fn default_routing() -> RoutingDecision {
    RoutingDecision::LegacyIntentRouter
}

fn default_pending() -> IntentStatus {
    IntentStatus::Pending
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct QuipsResult {
    pub original_text: String,
    pub is_compound: bool,
    pub request_count: usize,
    pub requests: Vec<RequestUnit>,
}

impl<'de> Deserialize<'de> for QuipsResult {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct QuipsResultInput {
            original_text: String,
            is_compound: bool,
            #[serde(default)]
            request_count: Option<usize>,
            requests: Vec<RequestUnit>,
        }

        let input = QuipsResultInput::deserialize(deserializer)?;
        let request_count = input.requests.len();
        if input
            .request_count
            .is_some_and(|provided| provided != request_count)
        {
            return Err(de::Error::custom(
                "request_count must equal the number of requests",
            ));
        }
        Ok(Self {
            original_text: input.original_text,
            is_compound: input.is_compound,
            request_count,
            requests: input.requests,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PpbResult {
    pub success: bool,
    pub domain: PpbDomain,
    pub intent: String,
    #[serde(default)]
    pub operation: Option<String>,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub result: Option<Value>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub error_domain: Option<String>,
    pub confidence: f64,
    pub requires_llm: bool,
    #[serde(default)]
    pub metadata: Map<String, Value>,
    pub timestamp: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassificationResult {
    pub domain: String,
    pub confidence: f64,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntentResult {
    pub intent: String,
    pub confidence: f64,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PathValue {
    /// Extracted text only; this is not a resolved or executable path.
    pub raw_value: String,
    #[serde(default)]
    pub source_reference: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedEntity {
    pub kind: ArgumentKind,
    pub value: Value,
    #[serde(default)]
    pub source_reference: Option<String>,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub metadata: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommandArgument {
    pub name: String,
    pub kind: ArgumentKind,
    /// Parsed input is retained separately from ANVIL-validated arguments.
    pub parsed_value: Value,
    #[serde(default = "default_unresolved")]
    pub resolution: ArgumentResolutionState,
    #[serde(default, skip_serializing_if = "FieldValue::is_missing")]
    pub resolved_value: FieldValue<Value>,
    #[serde(default)]
    pub source_reference: Option<String>,
}

fn default_unresolved() -> ArgumentResolutionState {
    ArgumentResolutionState::Unresolved
}

/// PPB ParsedCommand fields plus optional, explicitly separate validation data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedCommand {
    pub domain: String,
    pub intent: String,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub destination: Option<String>,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub args: Map<String, Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arguments: Vec<CommandArgument>,
    #[serde(default, skip_serializing_if = "is_map_empty")]
    pub named_parameters: Map<String, Value>,
    #[serde(default = "default_true")]
    pub complete: bool,
    #[serde(default)]
    pub missing_fields: Vec<String>,
    #[serde(default, skip_serializing_if = "FieldValue::is_missing")]
    pub validation_state: FieldValue<CommandValidationState>,
    #[serde(default, skip_serializing_if = "FieldValue::is_missing")]
    pub validated_arguments: FieldValue<Map<String, Value>>,
    #[serde(default, flatten)]
    pub additional_fields: Map<String, Value>,
}

fn is_map_empty(map: &Map<String, Value>) -> bool {
    map.is_empty()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntentConstraint {
    pub name: String,
    pub value: Value,
    #[serde(default)]
    pub source_reference: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntentContract {
    pub primary_intent: PpbIntent,
    #[serde(default)]
    pub secondary_intents: Vec<PpbIntent>,
    #[serde(default)]
    pub parameters: Map<String, Value>,
    #[serde(default)]
    pub constraints: Vec<IntentConstraint>,
    #[serde(default)]
    pub target_references: Vec<TargetReference>,
    #[serde(default)]
    pub required_capabilities: Vec<String>,
    #[serde(default)]
    pub dependencies: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompoundSubRequest {
    pub request_id: String,
    pub order: usize,
    pub request: RequestUnit,
    #[serde(default)]
    pub dependencies: Vec<String>,
    #[serde(default)]
    pub shared_context_references: Vec<ContextReference>,
    pub status: IntentStatus,
    #[serde(default)]
    pub unresolved_dependencies: Vec<String>,
    #[serde(default)]
    pub actual_result: Option<Value>,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompoundRequest {
    pub request_id: String,
    pub sub_requests: Vec<CompoundSubRequest>,
    pub partial_completion: bool,
    #[serde(default)]
    pub unresolved_dependencies: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapabilityRequest {
    #[serde(default)]
    pub subsystem: Option<Subsystem>,
    #[serde(default)]
    pub query: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapabilityDescription {
    pub name: String,
    pub state: CapabilityState,
    pub description: String,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub metadata: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapabilityResponse {
    pub capabilities: Vec<CapabilityDescription>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetResolutionContractRequest {
    pub reference: TargetReference,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetResolutionContractResponse {
    pub target: ResolvedTarget,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectoryControlContractRequest {
    /// Execution request contracts contain already-resolved paths only.
    pub request: DirectoryExecutionRequest,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectoryControlContractResponse {
    pub outcome: Result<DirectoryExecutionOutcome, DirectoryExecutionError>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnvilValidationRequest {
    pub request: IncomingRequest,
    #[serde(default)]
    pub classification: Option<RequestClassification>,
    #[serde(default)]
    pub intents: Vec<IntentContract>,
    #[serde(default)]
    pub commands: Vec<ParsedCommand>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnvilValidationResponse {
    pub accepted: bool,
    pub status: CoordinationStatus,
    #[serde(default)]
    pub diagnostics: Vec<ContractDiagnostic>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CognitiveContextHandoff {
    pub request: IncomingRequest,
    #[serde(default)]
    pub context_references: Vec<ContextReference>,
    #[serde(default)]
    pub evaluation_context: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkingMemoryContextReference {
    pub reference: String,
    #[serde(default, skip_serializing_if = "FieldValue::is_missing")]
    pub kind: FieldValue<String>,
    #[serde(default)]
    pub metadata: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum PreprocessorContractError {
    ParseFailure { code: String, detail: String },
    ValidationFailure { code: String, detail: String },
    ExecutionFailure { code: String, detail: String },
    InvalidRequestStructure { detail: String },
    UnsupportedRequestCategory { category: String },
    MissingRequiredArgument { name: String },
    InvalidArgumentType { name: String, expected: String },
    UnresolvedTarget { target: String, status: String },
    InvalidSubsystemRequest { subsystem: String, detail: String },
    SerializationFailure { detail: String },
    DeserializationFailure { detail: String },
    UnsupportedCapability { capability: String },
    InternalContractViolation { detail: String },
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_request_unit() -> RequestUnit {
        RequestUnit {
            original_text: "read report.txt".to_owned(),
            text: "read report.txt".to_owned(),
            index: 0,
            is_compound: false,
            category: RequestCategory::FileOperation,
            intent: "READ_FILE".to_owned(),
            confidence: "high".to_owned(),
            legacy_intent: Some("dc_read_file".to_owned()),
            routing_decision: RoutingDecision::LegacyIntentRouter,
            context_references: Vec::new(),
            depends_on: Vec::new(),
            processing_status: IntentStatus::Pending,
            result_state: None,
            target_reference: Some(TargetReference::new("report.txt")),
            destination_reference: None,
            understanding: Some(RequestUnderstanding {
                action: "READ".to_owned(),
                target: Some("report.txt".to_owned()),
                target_type: "FILE".to_owned(),
                domain: "FILESYSTEM".to_owned(),
                desired_outcome: "FILE_CONTENT".to_owned(),
                destination: None,
                references: vec![],
                context_requirements: vec![],
                missing_information: vec![],
                is_complete: true,
                semantic_reasoning_required: false,
                content: None,
            }),
            original_segment: Some("read report.txt".to_owned()),
            connectors: Vec::new(),
            additional_fields: Map::new(),
        }
    }

    #[test]
    fn quips_request_unit_round_trips_with_python_field_names() {
        let unit = sample_request_unit();
        let value = serde_json::to_value(&unit).unwrap();
        assert_eq!(value["category"], "FILE_OPERATION");
        assert_eq!(value["target_reference"]["original_target"], "report.txt");
        assert!(value["understanding"]["destination"].is_null());
        let decoded: RequestUnit = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(decoded, unit);
    }

    #[test]
    fn incoming_request_preserves_missing_null_and_present() {
        let missing: IncomingRequest = serde_json::from_value(json!({
            "original_input": "hello"
        }))
        .unwrap();
        assert_eq!(missing.request_id, FieldValue::Missing);
        assert!(!serde_json::to_value(&missing)
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("request_id"));

        let explicit_null: IncomingRequest = serde_json::from_value(json!({
            "original_input": "hello",
            "request_id": null
        }))
        .unwrap();
        assert_eq!(explicit_null.request_id, FieldValue::Null);
        assert!(serde_json::to_value(explicit_null).unwrap()["request_id"].is_null());

        let present: IncomingRequest = serde_json::from_value(json!({
            "original_input": "hello",
            "request_id": "req-1"
        }))
        .unwrap();
        assert_eq!(present.request_id, FieldValue::Value("req-1".to_owned()));

        let extensible: IncomingRequest = serde_json::from_value(json!({
            "original_input": "hello",
            "future_extension": {"enabled": true}
        }))
        .unwrap();
        assert_eq!(
            extensible.additional_fields["future_extension"]["enabled"],
            true
        );
        assert_eq!(
            serde_json::to_value(extensible).unwrap()["future_extension"]["enabled"],
            true
        );
    }

    #[test]
    fn unknown_classification_and_intent_strings_are_preserved() {
        let classification: RequestClassification = serde_json::from_value(json!({
            "category": "FUTURE_CATEGORY",
            "status": "UNRESOLVED",
            "unresolved": true
        }))
        .unwrap();
        assert_eq!(
            classification.category,
            RequestCategory::Other("FUTURE_CATEGORY".to_owned())
        );
        assert_eq!(
            serde_json::to_value(classification).unwrap()["category"],
            "FUTURE_CATEGORY"
        );

        let intent: IntentContract = serde_json::from_value(json!({
            "primary_intent": "FUTURE_INTENT"
        }))
        .unwrap();
        assert_eq!(
            intent.primary_intent,
            PpbIntent::Other("FUTURE_INTENT".to_owned())
        );
    }

    #[test]
    fn parsed_command_keeps_untrusted_paths_unresolved_and_arguments_unvalidated() {
        let command: ParsedCommand = serde_json::from_value(json!({
            "domain": "DIRECTORY",
            "intent": "READ_FILE",
            "target": "..\\outside.txt",
            "args": {"encoding": "utf-8"},
            "named_parameters": {"format": "plain"},
            "arguments": [{
                "name": "target",
                "kind": "PATH",
                "parsed_value": "..\\outside.txt",
                "source_reference": "user_input"
            }]
        }))
        .unwrap();
        assert_eq!(command.target.as_deref(), Some("..\\outside.txt"));
        assert_eq!(command.validation_state, FieldValue::Missing);
        assert_eq!(command.validated_arguments, FieldValue::Missing);
        assert_eq!(
            command.arguments[0].resolution,
            ArgumentResolutionState::Unresolved
        );
        assert_eq!(command.arguments[0].resolved_value, FieldValue::Missing);
        assert_eq!(command.named_parameters["format"], "plain");
        let output = serde_json::to_value(command).unwrap();
        assert_eq!(output["target"], "..\\outside.txt");
        assert!(!output
            .as_object()
            .unwrap()
            .contains_key("validated_arguments"));
    }

    #[test]
    fn compound_order_and_dependencies_round_trip() {
        let compound = CompoundRequest {
            request_id: "req-1".to_owned(),
            sub_requests: vec![
                CompoundSubRequest {
                    request_id: "req-1-0".to_owned(),
                    order: 0,
                    request: sample_request_unit(),
                    dependencies: Vec::new(),
                    shared_context_references: Vec::new(),
                    status: IntentStatus::Completed,
                    unresolved_dependencies: Vec::new(),
                    actual_result: None,
                    error: None,
                },
                CompoundSubRequest {
                    request_id: "req-1-1".to_owned(),
                    order: 1,
                    request: sample_request_unit(),
                    dependencies: vec!["req-1-0".to_owned()],
                    shared_context_references: Vec::new(),
                    status: IntentStatus::Pending,
                    unresolved_dependencies: vec![],
                    actual_result: None,
                    error: None,
                },
            ],
            partial_completion: false,
            unresolved_dependencies: Vec::new(),
        };
        let serialized = serde_json::to_value(&compound).unwrap();
        let decoded: CompoundRequest = serde_json::from_value(serialized).unwrap();
        assert_eq!(decoded.sub_requests[0].order, 0);
        assert_eq!(decoded.sub_requests[1].dependencies, ["req-1-0"]);
    }

    #[test]
    fn quips_result_computes_python_request_count_and_rejects_mismatch() {
        let value = json!({
            "original_text": "one and two",
            "is_compound": true,
            "requests": [
                serde_json::to_value(sample_request_unit()).unwrap(),
                serde_json::to_value(sample_request_unit()).unwrap()
            ]
        });
        let decoded: QuipsResult = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(decoded.request_count, 2);
        assert_eq!(serde_json::to_value(decoded).unwrap()["request_count"], 2);

        let mut inconsistent = value;
        inconsistent["request_count"] = json!(1);
        assert!(serde_json::from_value::<QuipsResult>(inconsistent).is_err());
    }

    #[test]
    fn subsystem_contracts_and_capability_queries_serialize() {
        let capability = CapabilityRequest {
            subsystem: Some(Subsystem::DirectoryControl),
            query: Some("read files".to_owned()),
        };
        let value = serde_json::to_value(capability).unwrap();
        assert_eq!(value["subsystem"], "DIRECTORY_CONTROL");

        let resolver = TargetResolutionContractRequest {
            reference: TargetReference::new("report.txt"),
        };
        assert_eq!(
            serde_json::to_value(resolver).unwrap()["reference"]["original_target"],
            "report.txt"
        );

        let anvil = AnvilValidationRequest {
            request: IncomingRequest {
                original_input: "read report.txt".to_owned(),
                normalized_input: FieldValue::Missing,
                request_id: FieldValue::Value("req-1".to_owned()),
                conversation: FieldValue::Missing,
                current_mode: FieldValue::Missing,
                context_references: Vec::new(),
                metadata: Map::new(),
                additional_fields: Map::new(),
            },
            classification: None,
            intents: Vec::new(),
            commands: Vec::new(),
        };
        assert_eq!(
            serde_json::to_value(anvil).unwrap()["request"]["request_id"],
            "req-1"
        );

        let directory = DirectoryControlContractRequest {
            request: DirectoryExecutionRequest::ReadFile {
                target: "resolved/report.txt".to_owned(),
            },
        };
        assert_eq!(
            serde_json::to_value(directory).unwrap()["request"]["target"],
            "resolved/report.txt"
        );

        let cognitive = CognitiveContextHandoff {
            request: IncomingRequest {
                original_input: "explain this".to_owned(),
                normalized_input: FieldValue::Missing,
                request_id: FieldValue::Missing,
                conversation: FieldValue::Missing,
                current_mode: FieldValue::Value(JarwisMode::Query),
                context_references: Vec::new(),
                metadata: Map::new(),
                additional_fields: Map::new(),
            },
            context_references: Vec::new(),
            evaluation_context: Map::new(),
        };
        assert_eq!(
            serde_json::to_value(cognitive).unwrap()["request"]["current_mode"],
            "QUERY"
        );

        let memory_reference = WorkingMemoryContextReference {
            reference: "active_project".to_owned(),
            kind: FieldValue::Null,
            metadata: Map::new(),
        };
        let memory_value = serde_json::to_value(memory_reference).unwrap();
        assert!(memory_value["kind"].is_null());

        let error = PreprocessorContractError::MissingRequiredArgument {
            name: "target".to_owned(),
        };
        assert_eq!(
            serde_json::to_value(error).unwrap()["kind"],
            "MISSING_REQUIRED_ARGUMENT"
        );
    }

    #[test]
    fn malformed_contract_values_fail_deserialization_without_coercion() {
        assert!(serde_json::from_value::<RequestUnit>(json!({
            "original_text": "bad",
            "text": "bad",
            "index": "zero",
            "is_compound": false,
            "category": "FILE_OPERATION",
            "intent": "READ_FILE",
            "confidence": "high"
        }))
        .is_err());
        assert!(serde_json::from_value::<RequestClassification>(json!({
            "category": 42,
            "status": "CLASSIFIED"
        }))
        .is_err());

        let parse = PreprocessorContractError::ParseFailure {
            code: "MALFORMED".to_owned(),
            detail: "invalid input shape".to_owned(),
        };
        let validation = PreprocessorContractError::ValidationFailure {
            code: "MISSING_TARGET".to_owned(),
            detail: "target is required".to_owned(),
        };
        let execution = PreprocessorContractError::ExecutionFailure {
            code: "DIRECTORY_CONTROL_FAILED".to_owned(),
            detail: "subsystem returned failure".to_owned(),
        };
        let parse_kind = serde_json::to_value(parse).unwrap()["kind"].clone();
        let validation_kind = serde_json::to_value(validation).unwrap()["kind"].clone();
        let execution_kind = serde_json::to_value(execution).unwrap()["kind"].clone();
        assert_ne!(parse_kind, validation_kind);
        assert_ne!(validation_kind, execution_kind);
    }
}
