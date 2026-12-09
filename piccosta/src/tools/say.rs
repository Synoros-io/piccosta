use super::{Tool, ToolContext, ToolFuture, ToolOutput};
use crate::message::{Content, ToolDefinition};
use serde_json::{Map, Value, json};

pub const NAME: &str = "say";
pub struct SayTool;

impl Tool for SayTool {
    fn name(&self) -> &str { NAME }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: NAME.into(),
            description: "Speak aloud on a voice call. Keep your FIRST `say` to one short plain sentence (<= 15 words) so speech starts immediately, then call `say` again if you need 1-2 more sentences; it can run alongside other tools. Pronounce math/symbols in English words (never raw LaTeX or markdown)—put formulas, code, and symbol tables in normal assistant text (rendered with TeX in the TUI) or the session scratchpad.".into(),
            parameters: json!({"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}),
            constrained_sampling: None,
        }
    }

    fn read_only(&self) -> bool { true }

    fn execute<'a>(&'a self, mut arguments: Map<String, Value>, context: &'a ToolContext) -> ToolFuture<'a> {
        Box::pin(async move {
            if context.cancel.is_cancelled() { return Err("Operation aborted".into()); }
            let Some(Value::String(text)) = arguments.remove("text") else { return Err("say requires text".into()) };
            if text.trim().is_empty() { return Err("say requires non-blank text".into()); }
            let answer = crate::voice::say(context, text).await?;
            Ok(ToolOutput { content: vec![Content::text(answer)], details: None, is_error: false })
        })
    }
}
