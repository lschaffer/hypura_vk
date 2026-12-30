//! Render a model's own Jinja chat template (`tokenizer.chat_template` in the
//! GGUF) with minijinja, for model families Hypura has no hand-written prompt
//! format for (see `chat::build_chat_prompt`).

use minijinja::{context, Environment, Error, ErrorKind, Value};

use crate::server::ollama_types::ChatMessage;

/// Remove Hugging Face's `{% generation %}` / `{% endgeneration %}` marker tags
/// (they only label assistant spans for training masks; minijinja doesn't know them).
fn strip_generation_tags(template: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find("{%") {
        let Some(end_rel) = rest[start..].find("%}") else {
            break;
        };
        let end = start + end_rel + 2;
        let inner = rest[start + 2..end - 2]
            .trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
        out.push_str(&rest[..start]);
        if inner != "generation" && inner != "endgeneration" {
            out.push_str(&rest[start..end]);
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

/// Message as chat templates expect it (OpenAI shape; tool-call arguments as a mapping).
fn template_message(m: &ChatMessage) -> serde_json::Value {
    let mut v = serde_json::json!({ "role": m.role, "content": m.content });
    if let Some(calls) = &m.tool_calls {
        v["tool_calls"] = serde_json::to_value(calls).unwrap_or_default();
    }
    if let Some(id) = &m.tool_call_id {
        v["tool_call_id"] = id.clone().into();
    }
    if let Some(name) = &m.tool_name {
        v["name"] = name.clone().into();
    }
    v
}

/// Render `template` for `messages` (+ optional OpenAI-style `tools`), ending
/// with the assistant generation prompt.
pub fn render(
    template: &str,
    messages: &[ChatMessage],
    tools: Option<&serde_json::Value>,
    reasoning_effort: Option<&str>,
) -> Result<String, Error> {
    let mut env = Environment::new();
    // Python string/dict/list methods (`.get()`, `.items()`, `.strip()`, ...).
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |msg: String| -> Result<Value, Error> {
        Err(Error::new(ErrorKind::InvalidOperation, msg))
    });
    env.add_function("strftime_now", |fmt: String| -> String {
        chrono::Local::now().format(&fmt).to_string()
    });
    env.add_template_owned("chat", strip_generation_tags(template))?;

    let messages: Vec<serde_json::Value> = messages.iter().map(template_message).collect();
    let tools = tools.filter(|t| t.as_array().is_some_and(|a| !a.is_empty()));
    env.get_template("chat")?.render(context! {
        messages => messages,
        tools => tools,
        add_generation_prompt => true,
        // BOS is added by the tokenizer; templates that print it would duplicate it.
        bos_token => "",
        eos_token => "",
        reasoning_effort => reasoning_effort,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            tool_name: None,
        }
    }

    #[test]
    fn renders_chatml_style_template() {
        let t = "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}\
                 {%- if add_generation_prompt %}<|im_start|>assistant\n{% endif -%}";
        let out = render(
            t,
            &[msg("system", "Be brief."), msg("user", "Hi")],
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            out,
            "<|im_start|>system\nBe brief.<|im_end|><|im_start|>user\nHi<|im_end|><|im_start|>assistant\n"
        );
    }

    #[test]
    fn supports_pycompat_generation_tags_and_helpers() {
        // muse-glimmer style: `.get()`, `.items()`, `{% generation %}`, tojson, raise_exception.
        let t = "{%- set effort = reasoning_effort | default('xhigh', true) -%}\
                 {%- if effort not in ['low', 'xhigh'] %}{{ raise_exception('bad effort') }}{% endif -%}\
                 {%- for m in messages -%}{%- generation -%}<|start|>{{ m.get('role') }}<|message|>{{ m.get('content') }}<|eot|>{%- endgeneration -%}{%- endfor -%}\
                 {%- for t in tools or [] -%}{% for k, v in t.function.items() %}[{{ k }}={{ v | tojson }}]{% endfor %}{%- endfor -%}\
                 {%- if add_generation_prompt %}<|start|>assistant{% endif -%}";
        let tools = serde_json::json!([{"type": "function", "function": {"name": "ls"}}]);
        let out = render(t, &[msg("user", "Hi")], Some(&tools), None).unwrap();
        assert_eq!(
            out,
            "<|start|>user<|message|>Hi<|eot|>[name=\"ls\"]<|start|>assistant"
        );
        assert!(render(t, &[msg("user", "Hi")], None, Some("medium")).is_err());
    }
}
