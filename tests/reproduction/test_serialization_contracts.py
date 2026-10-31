import hashlib

import pytest

from oos_detect.reproduce import data, state


@pytest.fixture(params=["empty", "unicode-nested"])
def serialization_contract(request):
    if request.param == "empty":
        return (
            {},
            b"{}\n",
            "ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356",
            b"{}",
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        )
    return (
        {"z": {"β": 2, "α": 1},
         "a": [{"text": 'café 東京 😀\n"', "target": None, "is_ood": False}]},
        (
            '{\n'
            '  "a": [\n'
            '    {\n'
            '      "is_ood": false,\n'
            '      "target": null,\n'
            '      "text": "café 東京 😀\\n\\\""\n'
            '    }\n'
            '  ],\n'
            '  "z": {\n'
            '    "α": 1,\n'
            '    "β": 2\n'
            '  }\n'
            '}\n'
        ).encode("utf-8"),
        "809a634ae4d2d88e8d93caabbe6a157b2fa9b05ead57a50a4ef5e8954ea16a9d",
        (
            '{"a":[{"is_ood":false,"target":null,"text":"café 東京 😀\\n\\\""}],'
            '"z":{"α":1,"β":2}}'
        ).encode("utf-8"),
        "3709d4b79e40d1562f65fb4f73f9d6b5ee14ca812955c3d189d2ce719d6d4339",
    )


def test_prepared_json_bytes_contract_and_legacy_alias(serialization_contract):
    value, prepared, prepared_sha256, compact, compact_sha256 = serialization_contract
    actual = data.prepared_json_bytes(value)
    assert isinstance(actual, bytes)
    assert actual == prepared
    assert data.canonical_json(value) == prepared
    assert data.canonical_json is data.prepared_json_bytes
    assert hashlib.sha256(actual).hexdigest() == prepared_sha256
    assert data.content_hash(value) == prepared_sha256
    assert actual != compact
    assert prepared_sha256 != compact_sha256


def test_state_compact_json_and_fingerprint_contract(serialization_contract):
    value, prepared, prepared_sha256, compact, compact_sha256 = serialization_contract
    actual = state.canonical_json(value)
    assert state.canonical_json is state.compact_json_text
    assert isinstance(actual, str)
    assert actual.encode("utf-8") == compact
    assert not actual.endswith("\n")
    assert hashlib.sha256(actual.encode("utf-8")).hexdigest() == compact_sha256
    assert state.fingerprint(value) == compact_sha256
    assert actual.encode("utf-8") != prepared
    assert compact_sha256 != prepared_sha256


def test_state_json_files_and_log_add_one_newline(tmp_path, serialization_contract):
    value, _, _, compact, _ = serialization_contract
    path = tmp_path / "manifest.json"
    state.write_json(path, value)
    assert path.read_bytes() == compact + b"\n"
    state.log_phase(tmp_path, value)
    state.log_phase(tmp_path, value)
    assert (tmp_path / "phases.jsonl").read_bytes() == (compact + b"\n") * 2


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("serialize", [data.prepared_json_bytes, data.canonical_json,
                                     state.canonical_json, data.content_hash,
                                     state.fingerprint])
def test_json_contracts_reject_nonfinite_numbers(serialize, value):
    with pytest.raises(ValueError):
        serialize({"records": [{"value": value}]})


@pytest.mark.parametrize("payload", [b"", b"abc", b"\x00\xff\r\n" * 300000])
def test_exact_file_hash_helpers_share_the_binary_contract(tmp_path, payload):
    from oos_detect.reproduce import backup, checkpoint_policy
    from oos_detect.reproduce.integrity import file_sha256

    path = tmp_path / "binary-artifact"
    path.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    for digest in (file_sha256, data.file_hash, state.file_hash,
                   backup._hash, checkpoint_policy._digest):
        assert digest(path) == expected
        assert digest(str(path)) == expected
    assert path.read_bytes() == payload
