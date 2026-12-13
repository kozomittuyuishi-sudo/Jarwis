use jarwis_runtime::{
    execute_copy, execute_create, execute_delete, execute_move, execute_read_only, execute_rename,
    execute_write_update, DirectoryExecutionRequest,
};
use jarwis_runtime::{ResolvedTarget, TargetReference, TargetResolver, WorkspaceProvider};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{self, BufRead};

fn error_result(category: &str, error_type: &str, message: impl Into<String>) -> Value {
    json!({
        "outcome": "error",
        "error": {
            "category": category,
            "type": error_type,
            "message": message.into()
        }
    })
}

fn serialize_model<T>(input: Value) -> Value
where
    T: DeserializeOwned + Serialize,
{
    match serde_json::from_value::<T>(input) {
        Ok(model) => match serde_json::to_value(model) {
            Ok(value) => json!({"outcome": "ok", "value": value}),
            Err(error) => error_result("adapter_error", "serde_json::Error", error.to_string()),
        },
        Err(error) => error_result("invalid_input", "serde_json::Error", error.to_string()),
    }
}

fn process(request: Value) -> Value {
    let component = request.get("component").and_then(Value::as_str);
    let kind = request.get("kind").and_then(Value::as_str);
    let Some(input) = request.get("input").cloned() else {
        return error_result("invalid_fixture", "MissingInput", "request has no input");
    };

    match (component, kind) {
        (Some("target_resolution_models"), Some("target_reference")) => {
            serialize_model::<TargetReference>(input)
        }
        (Some("target_resolution_models"), Some("resolved_target")) => {
            serialize_model::<ResolvedTarget>(input)
        }
        (Some("target_resolver"), Some("path_helpers")) => process_path_helpers(input),
        (Some("target_resolver"), Some("resolve")) => process_resolver(&request, input),
        (Some("directory_control_read_only"), Some(kind)) => {
            process_read_only(&request, input, kind)
        }
        (Some("directory_control_create"), Some(kind)) => process_create(&request, input, kind),
        (Some("directory_control_write_update"), Some(kind)) => {
            process_write_update(&request, input, kind)
        }
        (Some("directory_control_move_mutations"), Some(kind)) => {
            process_move_mutations(&request, input, kind)
        }
        (Some("directory_control_delete"), Some(kind)) => process_delete(&request, input, kind),
        (Some("ppb_quips_contracts"), Some("request_unit")) => {
            serialize_model::<jarwis_runtime::preprocessor::RequestUnit>(input)
        }
        (Some("ppb_quips_contracts"), Some("quips_result")) => {
            serialize_model::<jarwis_runtime::preprocessor::QuipsResult>(input)
        }
        (Some("ppb_quips_contracts"), Some("parsed_command")) => {
            serialize_model::<jarwis_runtime::preprocessor::ParsedCommand>(input)
        }
        (Some("ppb_quips_contracts"), Some("ppb_result")) => {
            serialize_model::<jarwis_runtime::preprocessor::PpbResult>(input)
        }
        (Some("ppb_quips_contracts"), Some("classification_result")) => {
            serialize_model::<jarwis_runtime::preprocessor::ClassificationResult>(input)
        }
        (Some("ppb_quips_contracts"), Some("intent_result")) => {
            serialize_model::<jarwis_runtime::preprocessor::IntentResult>(input)
        }
        (component, _)
            if component != Some("target_resolution_models")
                && component != Some("target_resolver")
                && component != Some("directory_control_read_only")
                && component != Some("directory_control_create")
                && component != Some("directory_control_write_update")
                && component != Some("directory_control_move_mutations")
                && component != Some("directory_control_delete")
                && component != Some("ppb_quips_contracts") =>
        {
            error_result(
                "adapter_error",
                "UnsupportedComponent",
                format!(
                    "unsupported component: {}",
                    component.unwrap_or("<missing>")
                ),
            )
        }
        (_, kind) => error_result(
            "adapter_error",
            "UnsupportedCase",
            format!("unsupported case: {}", kind.unwrap_or("<missing>")),
        ),
    }
}

fn process_path_helpers(input: Value) -> Value {
    let Some(path) = input.get("path").and_then(Value::as_str) else {
        return error_result(
            "invalid_input",
            "PathValue",
            "path_helpers input requires a string path",
        );
    };
    json!({
        "outcome": "ok",
        "value": {
            "looks_absolute": jarwis_runtime::looks_absolute(path),
            "normalized": jarwis_runtime::normalize_target_string(path)
        }
    })
}

#[derive(Deserialize)]
struct Scope {
    name: String,
    path: String,
}

fn process_resolver(request: &Value, input: Value) -> Value {
    let reference = match serde_json::from_value::<TargetReference>(input) {
        Ok(reference) => reference,
        Err(error) => return error_result("invalid_input", "serde_json::Error", error.to_string()),
    };
    let workspace_source = match request
        .get("workspace_source")
        .and_then(Value::as_str)
        .unwrap_or("static")
    {
        "none" => WorkspaceProvider::none(),
        "static" => match request.get("workspace").and_then(Value::as_str) {
            Some(path) => WorkspaceProvider::from_path(path.to_owned()),
            None => {
                return error_result(
                    "invalid_fixture",
                    "MissingWorkspace",
                    "static workspace source requires a path",
                )
            }
        },
        "callable" => match request.get("workspace").and_then(Value::as_str) {
            Some(path) => {
                let path = path.to_owned();
                WorkspaceProvider::from_fn(move || Some(path.clone()))
            }
            None => {
                return error_result(
                    "invalid_fixture",
                    "MissingWorkspace",
                    "callable workspace source requires a path",
                )
            }
        },
        source => {
            return error_result(
                "invalid_fixture",
                "WorkspaceSource",
                format!("unknown workspace source: {source}"),
            )
        }
    };
    let scopes = match request.get("scopes") {
        Some(value) => match serde_json::from_value::<Vec<Scope>>(value.clone()) {
            Ok(scopes) => scopes
                .into_iter()
                .map(|scope| (scope.name, scope.path))
                .collect(),
            Err(error) => {
                return error_result("invalid_fixture", "serde_json::Error", error.to_string())
            }
        },
        None => Vec::new(),
    };
    let max_depth = request
        .get("max_search_depth")
        .and_then(Value::as_i64)
        .unwrap_or(3) as isize;
    let resolver = TargetResolver::new(workspace_source, scopes, max_depth);
    match serde_json::to_value(resolver.resolve(&reference)) {
        Ok(value) => json!({"outcome": "ok", "value": value}),
        Err(error) => error_result("adapter_error", "serde_json::Error", error.to_string()),
    }
}

fn python_path(path: &std::path::Path) -> String {
    let rendered = path.to_string_lossy();
    let rendered = rendered.strip_prefix("\\\\?\\").unwrap_or(&rendered);
    if let Some(unc) = rendered.strip_prefix("UNC\\") {
        format!("\\\\{unc}")
    } else {
        rendered.to_owned()
    }
}

fn read_only_error_category(category: &str) -> String {
    match category {
        "NO_WORKSPACE" => "noworkspace",
        "WORKSPACE_NOT_FOUND" => "missingtarget",
        "OUTSIDE_WORKSPACE" => "outsideworkspace",
        "MISSING_TARGET" => "missingtarget",
        "INVALID_TARGET" => "invalidtarget",
        "TYPE_MISMATCH" => "typemismatch",
        "PERMISSION_DENIED" => "permissiondenied",
        "DESTINATION_COLLISION" => "destinationcollision",
        "UNSUPPORTED_OPERATION" => "unsupportedoperation",
        "PARTIAL_FAILURE" => "partialfailure",
        "EXECUTION_FAILURE" => "executionfailure",
        "VERIFICATION_FAILURE" => "verificationfailure",
        "CONFIRMATION_REQUIRED" => "confirmationrequired",
        _ => "executionfailure",
    }
    .to_owned()
}

fn process_read_only(request: &Value, input: Value, _kind: &str) -> Value {
    let operation_request = match serde_json::from_value::<DirectoryExecutionRequest>(input) {
        Ok(request) => request,
        Err(error) => return error_result("invalid_input", "serde_json::Error", error.to_string()),
    };
    let workspace = request.get("workspace").and_then(Value::as_str);
    match execute_read_only(&operation_request, workspace) {
        Ok(outcome) => {
            let value = read_only_observable(outcome);
            json!({"outcome": "ok", "value": value})
        }
        Err(error) => match serde_json::to_value(error) {
            Ok(value) => {
                let category = value
                    .get("category")
                    .and_then(Value::as_str)
                    .map(read_only_error_category)
                    .unwrap_or_else(|| "executionfailure".to_owned());
                json!({
                    "outcome": "error",
                    "error": {
                        "category": category,
                        "detail": value
                    }
                })
            }
            Err(error) => error_result("adapter_error", "serde_json::Error", error.to_string()),
        },
    }
}

fn process_delete(request: &Value, input: Value, _kind: &str) -> Value {
    let operation_request = match serde_json::from_value::<DirectoryExecutionRequest>(input) {
        Ok(request) => request,
        Err(error) => return error_result("invalid_input", "serde_json::Error", error.to_string()),
    };
    let workspace = request.get("workspace").and_then(Value::as_str);
    match execute_delete(&operation_request, workspace) {
        Ok(outcome) => match outcome {
            jarwis_runtime::DirectoryExecutionOutcome::Success {
                actual_path,
                message,
            } => json!({
                "outcome": "ok",
                "value": {
                    "actual_path": actual_path.map(|path| python_path(&path)),
                    "message": message
                }
            }),
            other => json!({
                "outcome": "adapter_error",
                "error": format!("unexpected delete outcome: {other:?}")
            }),
        },
        Err(error) => {
            let value = serde_json::to_value(error).unwrap_or_else(|_| json!({}));
            let category = value
                .get("category")
                .and_then(Value::as_str)
                .map(read_only_error_category)
                .unwrap_or_else(|| "executionfailure".to_owned());
            json!({
                "outcome": "error",
                "error": {
                    "category": category,
                    "detail": value
                }
            })
        }
    }
}

fn process_move_mutations(request: &Value, input: Value, _kind: &str) -> Value {
    let operation_request = match serde_json::from_value::<DirectoryExecutionRequest>(input) {
        Ok(request) => request,
        Err(error) => return error_result("invalid_input", "serde_json::Error", error.to_string()),
    };
    let workspace = request.get("workspace").and_then(Value::as_str);
    let result = match operation_request {
        DirectoryExecutionRequest::Rename { .. } => execute_rename(&operation_request, workspace),
        DirectoryExecutionRequest::Move { .. } => execute_move(&operation_request, workspace),
        DirectoryExecutionRequest::Copy { .. } => execute_copy(&operation_request, workspace),
        _ => Err(
            jarwis_runtime::DirectoryExecutionError::UnsupportedOperation {
                operation: "MOVE_MUTATIONS_ONLY".to_owned(),
            },
        ),
    };
    match result {
        Ok(outcome) => match outcome {
            jarwis_runtime::DirectoryExecutionOutcome::Success {
                actual_path,
                message,
            } => json!({
                "outcome": "ok",
                "value": {
                    "actual_path": actual_path.map(|path| python_path(&path)),
                    "message": message
                }
            }),
            other => json!({
                "outcome": "adapter_error",
                "error": format!("unexpected move mutation outcome: {other:?}")
            }),
        },
        Err(error) => {
            let value = serde_json::to_value(error).unwrap_or_else(|_| json!({}));
            let category = value
                .get("category")
                .and_then(Value::as_str)
                .map(read_only_error_category)
                .unwrap_or_else(|| "executionfailure".to_owned());
            json!({
                "outcome": "error",
                "error": {
                    "category": category,
                    "detail": value
                }
            })
        }
    }
}

fn process_write_update(request: &Value, input: Value, _kind: &str) -> Value {
    let operation_request = match serde_json::from_value::<DirectoryExecutionRequest>(input) {
        Ok(request) => request,
        Err(error) => return error_result("invalid_input", "serde_json::Error", error.to_string()),
    };
    let workspace = request.get("workspace").and_then(Value::as_str);
    match execute_write_update(&operation_request, workspace) {
        Ok(outcome) => match outcome {
            jarwis_runtime::DirectoryExecutionOutcome::Success {
                actual_path,
                message,
            } => {
                let content = actual_path
                    .as_ref()
                    .and_then(|path| std::fs::read(path).ok())
                    .map(|bytes| {
                        String::from_utf8_lossy(&bytes)
                            .replace("\r\n", "\n")
                            .replace('\r', "\n")
                    });
                json!({
                    "outcome": "ok",
                    "value": {
                        "actual_path": actual_path.map(|path| python_path(&path)),
                        "message": message,
                        "content": content
                    }
                })
            }
            other => json!({
                "outcome": "adapter_error",
                "error": format!("unexpected write/update outcome: {other:?}")
            }),
        },
        Err(error) => {
            let value = serde_json::to_value(error).unwrap_or_else(|_| json!({}));
            let category = value
                .get("category")
                .and_then(Value::as_str)
                .map(read_only_error_category)
                .unwrap_or_else(|| "executionfailure".to_owned());
            json!({
                "outcome": "error",
                "error": {
                    "category": category,
                    "detail": value
                }
            })
        }
    }
}

fn process_create(request: &Value, input: Value, _kind: &str) -> Value {
    let operation_request = match serde_json::from_value::<DirectoryExecutionRequest>(input) {
        Ok(request) => request,
        Err(error) => return error_result("invalid_input", "serde_json::Error", error.to_string()),
    };
    let workspace = request.get("workspace").and_then(Value::as_str);
    match execute_create(&operation_request, workspace) {
        Ok(outcome) => match outcome {
            jarwis_runtime::DirectoryExecutionOutcome::Success {
                actual_path,
                message,
            } => json!({
                "outcome": "ok",
                "value": {
                    "actual_path": actual_path.map(|path| python_path(&path)),
                    "message": message
                }
            }),
            other => json!({
                "outcome": "adapter_error",
                "error": format!("unexpected create outcome: {other:?}")
            }),
        },
        Err(error) => {
            let value = serde_json::to_value(error).unwrap_or_else(|_| json!({}));
            let category = value
                .get("category")
                .and_then(Value::as_str)
                .map(read_only_error_category)
                .unwrap_or_else(|| "executionfailure".to_owned());
            json!({
                "outcome": "error",
                "error": {
                    "category": category,
                    "detail": value
                }
            })
        }
    }
}

fn read_only_observable(outcome: jarwis_runtime::DirectoryExecutionOutcome) -> Value {
    use jarwis_runtime::{DirectoryExecutionOutcome, TargetMetadata};
    match outcome {
        DirectoryExecutionOutcome::Listed { entries } => json!({
            "entries": entries
        }),
        DirectoryExecutionOutcome::Inspected { metadata } => match metadata {
            TargetMetadata::File {
                name,
                path,
                extension,
                size,
                modified_utc,
                readable,
                writable,
            } => json!({
                "operation": "INSPECT",
                "target_type": "file",
                "name": name,
                "path": python_path(&path),
                "extension": if extension.is_empty() { String::new() } else { format!(".{extension}") },
                "size": size,
                "modified": modified_utc.replace('Z', "+00:00"),
                "readable": readable,
                "writable": writable
            }),
            TargetMetadata::Directory {
                name,
                path,
                file_count,
                directory_count,
                modified_utc,
            } => json!({
                "operation": "INSPECT",
                "target_type": "directory",
                "name": name,
                "path": python_path(&path),
                "file_count": file_count,
                "directory_count": directory_count,
                "modified": modified_utc.replace('Z', "+00:00")
            }),
        },
        DirectoryExecutionOutcome::Read {
            path,
            content,
            truncated,
        } => json!({
            "path": python_path(&path),
            "content": content,
            "truncated": truncated
        }),
        DirectoryExecutionOutcome::Success {
            actual_path,
            message,
        } => json!({
            "actual_path": actual_path.map(|path| python_path(&path)),
            "message": message
        }),
    }
}

fn main() {
    for line in io::stdin().lock().lines() {
        let output = match line {
            Ok(line) => match serde_json::from_str::<Value>(&line) {
                Ok(request) => process(request),
                Err(error) => {
                    error_result("invalid_fixture", "serde_json::Error", error.to_string())
                }
            },
            Err(error) => error_result("adapter_error", "IoError", error.to_string()),
        };
        println!("{output}");
    }
}
