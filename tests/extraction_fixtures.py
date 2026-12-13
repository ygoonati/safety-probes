"""Small, explicitly synthetic tokenizer used only by engineering tests."""


class CharacterTokenizer:
    is_fast = True
    chat_template = "ENGINEERING_ONLY_CHARACTER_TEMPLATE"
    padding_side = "right"
    pad_token_id = 0
    all_special_tokens = ["<<user>>", "<</user>>", "<<assistant>>"]
    all_special_ids = []
    prefix = "<<user>>\n"
    suffix = "<</user>>\n"
    generation = "<<assistant>>\n"

    def render(self, prompt, generation):
        return self.prefix + prompt + self.suffix + (self.generation if generation else "")

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert len(messages) == 1 and messages[0]["role"] == "user"
        text = self.render(messages[0]["content"], add_generation_prompt)
        return self(text)["input_ids"] if tokenize else text

    def __call__(self, text, **kwargs):
        assert kwargs.get("add_special_tokens", False) is False
        assert kwargs.get("truncation", False) is False
        return {
            "input_ids": [ord(char) + 1 for char in text],
            "attention_mask": [1] * len(text),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }

    def decode(self, ids, **kwargs):
        return "".join(chr(token - 1) for token in ids)
