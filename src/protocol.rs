//! Splash compatibility on top of Seppia's tokenizer and protocol codecs.
use axum::body::Bytes;
use serde_json::{Value, json};
use std::{collections::VecDeque, sync::Mutex};
use uuid::Uuid;
pub fn failure(code: u16, msg: &str, anthropic: bool) -> Value {
    let kind = match code {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        429 => "rate_limit_error",
        503 => "overloaded_error",
        500.. => "api_error",
        _ => "invalid_request_error",
    };
    if anthropic {
        json!({"type":"error","error":{"type":kind,"message":msg}})
    } else {
        json!({"error":{"message":msg,"type":kind,"code":if msg=="model_not_found"{msg}else{kind}}})
    }
}
pub fn normalize(mode: &str, body: &mut Value) -> Result<(), &'static str> {
    let obj = body
        .as_object_mut()
        .ok_or("The request body must be a JSON object")?;
    obj.retain(|_, v| !v.is_null());
    if obj.get("n").is_some_and(|x| x != 1) {
        return Err("Only n=1 is supported");
    }
    if obj.get("stream").is_some_and(|x| !x.is_boolean()) {
        return Err("stream must be a boolean");
    }
    if obj.get("model").is_some_and(|x| !x.is_string()) {
        return Err("model must be a string");
    }
    if mode == "messages"
        && obj
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .is_empty()
    {
        return Err("The Messages endpoint requires a model");
    }
    if mode == "text" && !obj.get("prompt").is_some_and(Value::is_string) {
        return Err("Completions require a single string prompt");
    }
    let prefix = match mode {
        "responses" => "resp_",
        "messages" => "msg_",
        "text" => "cmpl-",
        _ => "chatcmpl-",
    };
    obj.insert(
        "_splash_id".into(),
        json!(format!("{prefix}{}", Uuid::new_v4().simple())),
    );
    if obj.get("reasoning_effort").is_some_and(|v| v == "none") {
        obj.insert("enable_thinking".into(), json!(false));
    }
    if mode == "text"
        && !obj.contains_key("max_tokens")
        && !obj.contains_key("max_completion_tokens")
    {
        obj.insert("max_tokens".into(), json!(64));
    }
    Ok(())
}
pub fn text_frame(frame: Bytes, stream: bool) -> Bytes {
    let slice = if stream {
        let Some(s) = frame.strip_prefix(b"data: ") else {
            return frame;
        };
        s
    } else {
        &frame
    };
    let Ok(mut v) = serde_json::from_slice::<Value>(slice) else {
        return frame;
    };
    if let Some(items) = v["choices"].as_array_mut() {
        for c in items {
            let Some(entry) = c.as_object_mut() else {
                continue;
            };
            let content = entry
                .remove(if stream { "delta" } else { "message" })
                .unwrap_or_default();
            let text = [&content["reasoning_content"], &content["content"]]
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<String>();
            entry.insert("text".to_string(), json!(text));
        }
        v["object"] = json!("text_completion");
    }
    if stream {
        Bytes::from(format!("data: {v}\n\n"))
    } else {
        Bytes::from(v.to_string())
    }
}

#[derive(Default)]
pub struct Responses(Mutex<VecDeque<Stored>>);
struct Stored {
    id: String,
    model: String,
    result: Value,
    history: Vec<Value>,
    size: usize,
}
impl Responses {
    pub fn previous(&self, body: &mut Value, model: &str) -> Result<Vec<Value>, &'static str> {
        let mut history = Vec::new();
        if let Some(id) = body.as_object_mut().unwrap().remove("previous_response_id") {
            let guard = self.0.lock().unwrap();
            let prev = guard
                .iter()
                .find(|r| id == r.id && model == r.model)
                .ok_or("The previous_response_id is unknown or the model has changed")?;
            history = prev.history.clone();
        }
        match &body["input"] {
            Value::String(s) => history.push(json!({"role":"user","content":s})),
            Value::Array(items) => history.extend_from_slice(items),
            _ => return Err("input must be a string or an array"),
        }
        body["input"] = Value::Array(history.clone());
        Ok(history)
    }
    pub fn save(&self, model: String, mut history: Vec<Value>, result: Value) {
        let Some(id) = result["id"].as_str().map(str::to_owned) else {
            return;
        };
        if let Some(items) = result["output"].as_array() {
            for item in items {
                if item["type"] == "message" || item["type"] == "function_call" {
                    history.push(item.clone());
                }
            }
        }
        let size = result.to_string().len()
            + serde_json::to_vec(&history)
                .map(|x| x.len())
                .unwrap_or(usize::MAX / 2);
        const CAP: usize = 64 << 20;
        if size > CAP {
            return;
        }
        let mut guard = self.0.lock().unwrap();
        while guard.len() >= 32 || guard.iter().map(|r| r.size).sum::<usize>() + size > CAP {
            guard.pop_front();
        }
        guard.push_back(Stored {
            id,
            model,
            result,
            history,
            size,
        });
    }
    pub fn lookup(&self, id: &str, delete: bool) -> Option<Value> {
        let mut store = self.0.lock().unwrap();
        let i = store.iter().position(|r| r.id == id)?;
        if !delete {
            return Some(store[i].result.clone());
        }
        store.remove(i);
        Some(json!({"id":id,"object":"response.deleted","deleted":true}))
    }
    pub fn from_event(b: &[u8]) -> Option<Value> {
        let s = std::str::from_utf8(b).ok()?;
        if !s.contains("response.completed") && !s.contains("response.incomplete") {
            return None;
        }
        let data = s.lines().find_map(|l| l.strip_prefix("data:"))?;
        let event: Value = serde_json::from_str(data).ok()?;
        Some(event.get("response")?.clone())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn history() {
        let a = Responses::default();
        let mut q = json!({"input":"hello"});
        let h = a.previous(&mut q, "m").unwrap();
        a.save(
            "m".into(),
            h,
            json!({"id":"resp_7","output":[{"type":"message","role":"assistant","content":"OK"}]}),
        );
        let mut n = json!({"input":"next","previous_response_id":"resp_7"});
        assert_eq!(a.previous(&mut n, "m").unwrap().len(), 3);
        assert!(a.lookup("resp_7", true).is_some());
        assert!(a.lookup("resp_7", false).is_none());
    }
    #[test]
    fn normalize_fields() {
        let mut q = json!({"messages":[],"model":null,"reasoning_effort":"none"});
        normalize("chat", &mut q).unwrap();
        assert_eq!(q["enable_thinking"], false);
        assert!(q.get("model").is_none());
        assert!(normalize("text", &mut q).is_err());
    }
    #[test]
    fn text_adapter() {
        let b = Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n");
        let x = text_frame(b, true);
        assert!(std::str::from_utf8(&x).unwrap().contains("\"text\":\"ok\""));
    }
}
