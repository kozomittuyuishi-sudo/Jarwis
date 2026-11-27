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
        (component, _)
            if component != Some("target_resolution_models")
                && component != Some("target_resolver") =>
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
