from eval.cache import VLMCache


def test_cache_round_trip(tmp_path):
    c = VLMCache(tmp_path)
    frames = [{"frame_seq": 0, "frame_offset_ms": 0, "frame_bytes": b"abc"}]
    key = c.key(model="m", system_prompt="sp", frames=frames, additional_kwargs={"t": 0})
    assert c.get(key) is None
    payload = [{"frame_seq": 0, "description": "x"}]
    c.put(key, payload)
    assert c.get(key) == payload


def test_cache_key_changes_with_prompt(tmp_path):
    c = VLMCache(tmp_path)
    frames = [{"frame_seq": 0, "frame_offset_ms": 0, "frame_bytes": b"abc"}]
    k1 = c.key(model="m", system_prompt="A", frames=frames, additional_kwargs={})
    k2 = c.key(model="m", system_prompt="B", frames=frames, additional_kwargs={})
    assert k1 != k2


def test_cache_key_invariant_to_frame_bytes_identity(tmp_path):
    c = VLMCache(tmp_path)
    same = b"hello world"
    f1 = [{"frame_seq": 0, "frame_offset_ms": 0, "frame_bytes": same}]
    f2 = [{"frame_seq": 0, "frame_offset_ms": 0, "frame_bytes": bytes(same)}]
    assert c.key(model="m", system_prompt="A", frames=f1, additional_kwargs={}) == \
           c.key(model="m", system_prompt="A", frames=f2, additional_kwargs={})


def test_cache_atomic_write_no_partial_on_error(tmp_path, monkeypatch):
    import os
    c = VLMCache(tmp_path)
    frames = [{"frame_seq": 0, "frame_offset_ms": 0, "frame_bytes": b"abc"}]
    key = c.key(model="m", system_prompt="sp", frames=frames, additional_kwargs={})
    original_replace = os.replace

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    try:
        c.put(key, [{"x": 1}])
    except OSError:
        pass
    monkeypatch.setattr(os, "replace", original_replace)
    assert c.get(key) is None
