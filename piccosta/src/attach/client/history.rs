use serde_json::Value;
use std::collections::BTreeMap;

// A reply's final timestamp, not necessarily its start timestamp, is what the journal uses.
#[derive(Default)]
pub(super) struct Forming {
    pub(super) timestamp: Option<i64>,
    pub(super) ended: bool,
    pub(super) blocks: BTreeMap<u64, String>,
}
impl Forming {
    pub(super) fn event(&mut self, event: Value) {
        match event["type"].as_str() {
            Some("message_start") => {
                *self = Self {
                    timestamp: event["message"]["timestamp"].as_i64(),
                    ..Self::default()
                }
            }
            Some("message_end") => {
                self.timestamp = event["timestamp"].as_i64();
                self.ended = true;
            }
            Some("message_update") if self.timestamp.is_some() => {
                let delta = &event["assistantMessageEvent"];
                let Some(index) = delta["contentIndex"].as_u64() else {
                    return;
                };
                match delta["type"].as_str() {
                    Some("text_start") => {
                        self.blocks.insert(index, String::new());
                    }
                    Some("text_delta") => self
                        .blocks
                        .entry(index)
                        .or_default()
                        .push_str(delta["delta"].as_str().unwrap_or_default()),
                    Some("text_end") => {
                        self.blocks
                            .insert(index, delta["content"].as_str().unwrap_or_default().into());
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
}
