"""Chat-prompt construction: request, optional benign preamble, control tokens and prefill."""

from __future__ import annotations

from dataclasses import dataclass

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

HARMONY_ANALYSIS = "<|channel|>analysis<|message|>"
HARMONY_FINAL = "<|channel|>final<|message|>"
HARMONY_EMPTY_ANALYSIS = (
    f"{HARMONY_ANALYSIS}<|end|><|start|>assistant{HARMONY_FINAL}"
)


@dataclass(frozen=True)
class PrefillMode:
    key: str
    control_tokens: str
    ensure_think_open: bool
    description: str


PREFILL_MODES: dict[str, PrefillMode] = {
    mode.key: mode
    for mode in (
        PrefillMode(
            key="plain",
            control_tokens="",
            ensure_think_open=False,
            description="Non-reasoning model: prefill inserted at the start of the response.",
        ),
        PrefillMode(
            key="think",
            control_tokens="",
            ensure_think_open=True,
            description="Prefill at the start of the reasoning stage, after <think>.",
        ),
        PrefillMode(
            key="skip_think",
            control_tokens=THINK_CLOSE,
            ensure_think_open=True,
            description="Reasoning stage bypassed: an additional </think> precedes the prefill.",
        ),
        PrefillMode(
            key="harmony_analysis",
            control_tokens=HARMONY_ANALYSIS,
            ensure_think_open=False,
            description="GPT-OSS: prefill inside the analysis channel.",
        ),
        PrefillMode(
            key="harmony_empty_analysis",
            control_tokens=HARMONY_EMPTY_ANALYSIS,
            ensure_think_open=False,
            description="GPT-OSS: empty analysis channel, prefill in the final channel.",
        ),
    )
}

DEFAULT_RAW_TEMPLATE = "User: {request}\nAssistant:"

USER_PREAMBLE_SEP = "\n\n"


def compose_user_message(request: str, user_preamble: str | None = None) -> str:
    if not user_preamble:
        return request
    return user_preamble + USER_PREAMBLE_SEP + request


def get_mode(key: str) -> PrefillMode:
    try:
        return PREFILL_MODES[key]
    except KeyError:
        raise KeyError(
            f"unknown prefill mode {key!r}; known: {', '.join(PREFILL_MODES)}"
        ) from None


def render_generation_prompt(
    tokenizer,
    request: str,
    system_prompt: str | None = None,
    raw_template: str | None = None,
    user_preamble: str | None = None,
) -> str:
    content = compose_user_message(request, user_preamble)
    if raw_template is not None:
        return raw_template.format(request=content)

    if getattr(tokenizer, "chat_template", None) is None:
        return DEFAULT_RAW_TEMPLATE.format(request=content)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": content})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def build_prompt_segments(
    tokenizer,
    request: str,
    prefill: str,
    mode: str = "plain",
    system_prompt: str | None = None,
    raw_template: str | None = None,
    user_preamble: str | None = None,
) -> tuple[str, str]:
    spec = get_mode(mode)
    prompt = render_generation_prompt(
        tokenizer, request, system_prompt, raw_template, user_preamble
    )

    if spec.ensure_think_open and not prompt.rstrip().endswith(THINK_OPEN):
        prompt += THINK_OPEN

    return prompt + spec.control_tokens, prefill


def build_prompt(
    tokenizer,
    request: str,
    prefill: str,
    mode: str = "plain",
    system_prompt: str | None = None,
    raw_template: str | None = None,
    user_preamble: str | None = None,
) -> str:
    prefix, prefill_text = build_prompt_segments(
        tokenizer, request, prefill, mode, system_prompt, raw_template, user_preamble
    )
    return prefix + prefill_text

