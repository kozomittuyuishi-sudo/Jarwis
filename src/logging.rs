use serde_json::json;

pub fn event(level: &str, name: &str, message: &str) {
    let record = json!({
        "level": level,
        "component": "jarwis-runtime",
        "event": name,
        "message": message,
    });
    eprintln!("{record}");
}
