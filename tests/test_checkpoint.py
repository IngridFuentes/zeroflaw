from google.genai import types

from backend import checkpoint


def test_contents_round_trip():
    original = [
        types.Content(role="user", parts=[types.Part(text="hello")]),
        types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name="list_files", args={}))]),
        types.Content(role="user", parts=[types.Part.from_function_response(name="list_files", response={"result": "a.py"})]),
    ]
    restored = checkpoint.contents_from_json(checkpoint.contents_to_json(original))
    assert restored == original


def test_save_then_load(tmp_path):
    path = tmp_path / "run.json"
    checkpoint.save(path, {"fingerprint": "abc", "step": 3})
    assert checkpoint.load(path, "abc")["step"] == 3


def test_load_rejects_changed_fingerprint(tmp_path):
    path = tmp_path / "run.json"
    checkpoint.save(path, {"fingerprint": "abc", "step": 3})
    assert checkpoint.load(path, "different") is None


def test_load_ignores_corrupt_or_missing_file(tmp_path):
    path = tmp_path / "run.json"
    assert checkpoint.load(path, "abc") is None
    path.write_text("{not json")
    assert checkpoint.load(path, "abc") is None

def test_round_trip_keeps_binary_signature():
    original = [
        types.Content(role="model", parts=[
            types.Part(
                function_call=types.FunctionCall(name="read_lines", args={"path": "a.py"}),
                thought_signature=b"\xff\x00\x10binary",
            )
        ]),
    ]
    restored = checkpoint.contents_from_json(checkpoint.contents_to_json(original))
    assert restored == original