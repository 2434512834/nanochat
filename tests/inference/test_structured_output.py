import unittest

from chat.structured_output import (
    InvalidStructuredCompletion, prepare_response_format, validate_structured_completion,
)


class StructuredOutputTests(unittest.TestCase):
    def test_schema_fields_enums_types_and_nested_arrays(self):
        schema = {
            "type": "object", "required": ["scores"], "additionalProperties": False,
            "properties": {"scores": {"type": "array", "items": {"type": "integer", "enum": [1, 2]}}},
        }
        _, accepts = prepare_response_format({
            "type": "json_schema", "json_schema": {"name": "result", "strict": True, "schema": schema},
        })
        validate_structured_completion('{"scores":[1,2.0]}', accepts)
        for text in ('{"scores":[true]}', '{"scores":[3]}', '{}', '{"scores":[],"extra":1}'):
            with self.subTest(text=text), self.assertRaises(InvalidStructuredCompletion):
                validate_structured_completion(text, accepts)

    def test_json_object_rejects_ambiguous_or_incomplete_output(self):
        _, accepts = prepare_response_format({"type": "json_object"})
        for text in ('[]', '{"value":', '{"a":1,"a":2}', '{"a":1e400}', '```json\n{}\n```'):
            with self.subTest(text=text), self.assertRaises(InvalidStructuredCompletion):
                validate_structured_completion(text, accepts)

    def test_rejects_unsupported_keywords_and_response_types(self):
        with self.assertRaisesRegex(ValueError, "unsupported keywords"):
            prepare_response_format({
                "type": "json_schema",
                "json_schema": {"name": "result", "schema": {"type": "object", "$ref": "#/bad"}},
            })
        with self.assertRaisesRegex(ValueError, "unsupported response_format"):
            prepare_response_format(None)
        self.assertIsNone(prepare_response_format({"type": "text"}))
