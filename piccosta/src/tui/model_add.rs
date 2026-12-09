// A few ordinary pickers and text inputs; the secret lives here, never in a session or draft. The
// models are added on the focused pane's host: it probes the endpoint and writes its models.json, and
// a key typed here goes to it with the addition (its own credential store keeps it).
use super::{App, Picker};
use crate::model_add::{Addition, Probe, APIS};
use serde_json::{Value, json};

impl App {
    fn model_input(&mut self, title: &'static str, initial: String, masked: bool, apply: fn(&mut App, String)) {
        self.picker = Some(Picker { title: title.to_string(), answer: None, cancel: None, question: None, items: Vec::new(), filter: initial, selected: 0, apply, delete: None, confirming: false, free: None, text: true, masked });
    }

    pub(super) fn add_model(&mut self) {
        self.model_flow += 1;
        self.model_add = None;
        self.model_host = self.pane_place().0.map(str::to_string);
        self.model_input("add models · base URL", String::new(), false, |app, base| {
            match Addition::new(&base) {
                Ok(addition) => { app.model_add = Some(addition); app.probe_model(); }
                Err(error) => app.notice = Some(error),
            }
        });
    }

    fn probe_model(&mut self) {
        let Some(addition) = self.model_add.take() else { return };
        let flow = self.model_flow;
        self.model_input("Probing endpoint…", String::new(), false, |_, _| {});
        self.model_probe = true;
        self.host_ask(self.model_host.clone(), json!({"do": "host", "what": "models-probe", "addition": addition}), crate::attach::client::SHORT_REPLY, move |answer| super::remote::Reply::ModelProbe(flow, answer));
    }

    // The host's probe: the addition as it found it (its API, name and models), and whether the
    // endpoint wants a key. One for an add since cancelled or started over is dropped.
    pub(super) fn probed_model(&mut self, flow: u64, answer: Result<Value, String>) {
        if flow != self.model_flow { return; }
        self.model_probe = false;
        self.picker = None;
        let result = answer.and_then(|answer| {
            let addition: Addition = serde_json::from_value(answer["addition"].clone()).map_err(|error| format!("the host answered something else: {error}"))?;
            Ok((addition, if answer["keyNeeded"] == true { Probe::KeyNeeded } else { Probe::Ready }))
        });
        match result {
            Err(error) => self.notice = Some(error),
            Ok((addition, probe)) => {
                // A refused key says why, in the server's words, before the key is asked for again.
                if matches!(probe, Probe::KeyNeeded) && !addition.key.is_empty() && !addition.refusal.is_empty() {
                    self.notice = Some(format!("the server refused the key: {}", addition.refusal));
                }
                self.model_add = Some(addition);
                match probe {
                    Probe::KeyNeeded => self.pick("server needs a key · choose its source", vec!["paste key (hidden)".into(), "environment variable".into(), "command".into()], "", |app, source| {
                        let literal = source.starts_with("paste");
                        let prefix = if literal { "" } else if source == "environment variable" { "$" } else { "!" };
                        if let Some(addition) = &mut app.model_add { addition.literal = literal; addition.key = prefix.into(); }
                        app.model_input(if literal { "paste key · hidden" } else if prefix == "$" { "environment variable name" } else { "command whose output is the key" }, String::new(), true, |app, key| {
                            if let Some(addition) = &mut app.model_add { addition.key.push_str(&key); }
                            app.probe_model();
                        });
                    }),
                    Probe::Ready => {
                        let api = self.model_add.as_ref().map(|addition| addition.api.clone()).unwrap_or_default();
                        self.pick("API format · detected format selected", APIS.iter().map(|api| api.to_string()).collect(), "", |app, api| {
                            let Some(addition) = &mut app.model_add else { return };
                            addition.api = api;
                            let name = addition.name.clone();
                            app.model_input("provider name · keep or edit", name, false, |app, name| {
                                let Some(addition) = &mut app.model_add else { return };
                                addition.name = name;
                                if addition.manual {
                                    app.model_input("no model list · enter a model id", String::new(), false, |app, id| {
                                        if let Some(addition) = &mut app.model_add { addition.models = vec![id]; }
                                        app.save_model();
                                    });
                                } else {
                                    let models = addition.models.clone();
                                    app.pick("models found · confirm to add provider", models, "", |app, _| app.save_model());
                                }
                            });
                        });
                        self.select(&api);
                    }
                }
            }
        }
    }

    fn save_model(&mut self) {
        let Some(addition) = self.model_add.take() else { return };
        self.host_ask(self.model_host.clone(), json!({"do": "host", "what": "models-save", "addition": addition}), crate::attach::client::SHORT_REPLY, super::remote::Reply::Said);
    }
}
