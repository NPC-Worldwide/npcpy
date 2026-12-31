from pathlib import Path

import pytest
import requests

from npcpy.gen.video_gen import generate_video_loopling
from npcpy.llm_funcs import gen_video

URL = "https://loopling.ai/v1/video/generations"
CLIP = "https://media.example/clip.mp4?sig=abc"
RUNNING = {
    "id": "vgen_1",
    "object": "video.generation",
    "status": "running",
    "created_at": "2026-12-04T08:00:00.000Z",
    "deadline_at": "2026-12-04T08:30:00.000Z",
    "estimated_seconds": 140,
}
QUEUED = {**RUNNING, "status": "queued"}
DONE = {"id": "vgen_1", "status": "succeeded", "video": {"url": CLIP, "content_type": "video/mp4"}}
FAILED = {"id": "vgen_1", "status": "failed", "error": {"code": "content_rejected", "message": "The prompt was rejected."}}


def refusal(code, message):
    return code, {"error": {"type": "some_error", "code": "some_code", "message": message}}


class Api:
    """Answers POST and GET from two lists; an exception in a list is raised."""

    def __init__(self, monkeypatch, posts, gets):
        self.posts, self.gets, self.answers, self.now = [], [], {"post": posts, "get": gets}, 0.0
        monkeypatch.setenv("LOOPLING_API_KEY", "secret")
        monkeypatch.setattr("requests.post", lambda url, **kw: self.answer("post", self.posts, url, kw))
        monkeypatch.setattr("requests.get", lambda url, **kw: self.answer("get", self.gets, url, kw))
        monkeypatch.setattr("time.sleep", self.sleep)
        monkeypatch.setattr("time.monotonic", lambda: self.now)

    def sleep(self, seconds):
        self.now += seconds

    def answer(self, kind, calls, url, kwargs):
        calls.append((url, kwargs))
        answer = self.answers[kind].pop(0)
        if isinstance(answer, Exception):
            raise answer
        response = requests.Response()
        response.url, (response.status_code, body) = url, answer
        if isinstance(body, dict):
            response.json = lambda: body
        else:
            response._content = body
        return response

    def keys(self):
        return [kwargs["headers"]["Idempotency-Key"] for _, kwargs in self.posts]


LOST = requests.ConnectionError("connection reset")
GATEWAY_PAGE = (502, b"<html>Bad gateway</html>")


def test_gen_video_submits_polls_and_downloads(monkeypatch, tmp_path):
    api = Api(monkeypatch, [(202, QUEUED)], [(200, RUNNING), (200, DONE), (200, b"mp4")])
    monkeypatch.setattr("npcpy.npc_sysenv.get_videos_dir", lambda: str(tmp_path))

    result = gen_video("A paper boat", provider="loopling")

    path = result["output"].removeprefix("Video generated at ")
    assert Path(path).read_bytes() == b"mp4"
    url, request = api.posts[0]
    assert url == URL
    assert request["headers"]["Authorization"] == "Bearer secret"
    assert request["json"] == {
        "model": "seedance-2.6-flash",
        "prompt": "A paper boat",
        "resolution": "720p",
        "duration": 5,
        "aspect_ratio": "16:9",
        "metadata": {"client": "npcpy"},
    }
    assert [url for url, _ in api.gets] == [f"{URL}/vgen_1", f"{URL}/vgen_1", CLIP]
    assert "headers" not in api.gets[2][1]  # the key never goes to the storage host
    assert api.now == 28  # a tenth of estimated_seconds between polls


def test_explicit_key_wins_and_a_missing_one_sends_nothing(monkeypatch, tmp_path):
    api = Api(monkeypatch, [(202, DONE)], [(200, b"mp4")])
    gen_video("A boat", provider="loopling", api_key="mine", output_path=str(tmp_path / "a.mp4"))
    assert api.posts[0][1]["headers"]["Authorization"] == "Bearer mine"

    monkeypatch.setenv("LOOPLING_API_KEY", " ")
    with pytest.raises(ValueError, match="API key"):
        gen_video("A boat", provider="loopling")
    assert len(api.posts) == 1


@pytest.mark.parametrize("code", [400, 401, 402, 403, 422, 429, 502, 503])
def test_a_refusal_is_final(monkeypatch, code):
    api = Api(monkeypatch, [refusal(code, "Not enough balance.")], [])
    with pytest.raises(RuntimeError, match="Not enough balance") as error:
        generate_video_loopling("A boat")
    assert "idempotency_key" not in str(error.value)
    assert len(api.posts) == 1


@pytest.mark.parametrize("first", [LOST, GATEWAY_PAGE, refusal(500, "Failed."), refusal(409, "Try again.")])
def test_an_unclear_answer_is_asked_again_with_the_same_key(monkeypatch, tmp_path, first):
    api = Api(monkeypatch, [first, refusal(429, "Slow down."), (202, DONE)], [(200, b"mp4")])
    generate_video_loopling("A boat", output_path=str(tmp_path / "a.mp4"))
    assert len(set(api.keys())) == 1 and len(api.keys()) == 3
    assert api.posts[0][1]["json"] == api.posts[2][1]["json"]


def test_no_clear_answer_names_the_key(monkeypatch):
    api = Api(monkeypatch, [LOST] * 4, [])
    with pytest.raises(RuntimeError, match="clip may exist") as error:
        generate_video_loopling("A boat")
    assert api.keys()[0] in str(error.value)


def test_a_failed_poll_does_not_lose_the_clip(monkeypatch, tmp_path):
    polls = [LOST, GATEWAY_PAGE, refusal(429, "Slow down."), (200, DONE), (200, b"mp4")]
    Api(monkeypatch, [(202, QUEUED)], polls)
    path = generate_video_loopling("A boat", output_path=str(tmp_path / "a.mp4"))
    assert Path(path).read_bytes() == b"mp4"


def test_waits_until_the_deadline_the_api_gives(monkeypatch):
    moved = {**RUNNING, "deadline_at": "2026-12-04T10:00:00Z"}
    api = Api(monkeypatch, [(202, QUEUED)], [(200, RUNNING), (200, moved)] + [LOST] * 1000)
    with pytest.raises(TimeoutError, match="vgen_1") as error:
        generate_video_loopling("A boat")
    assert 7260 < api.now < 7260 + 15
    assert api.keys()[0] in str(error.value)


def test_a_failed_video_shows_the_reason(monkeypatch):
    Api(monkeypatch, [(202, QUEUED)], [(200, FAILED)])
    with pytest.raises(RuntimeError, match="failed: The prompt was rejected"):
        generate_video_loopling("A boat")


@pytest.mark.parametrize("gets", [[(200, DONE), (403, b"expired")], [(200, DONE), LOST], [refusal(401, "Key revoked.")]])
def test_a_clip_left_behind_is_collected_with_its_key(monkeypatch, tmp_path, gets):
    api = Api(monkeypatch, [(202, QUEUED), (202, DONE)], gets + [(200, b"mp4")])
    with pytest.raises(RuntimeError, match="vgen_1") as error:
        generate_video_loopling("A boat", output_path=str(tmp_path / "a.mp4"))
    key = api.keys()[0]
    assert key in str(error.value) and "sig=abc" not in str(error.value)

    path = generate_video_loopling("A boat", output_path=str(tmp_path / "b.mp4"), idempotency_key=key)
    assert Path(path).read_bytes() == b"mp4"
    assert api.keys() == [key, key] and api.posts[0][1]["json"] == api.posts[1][1]["json"]


def test_every_call_has_its_own_key(monkeypatch, tmp_path):
    api = Api(monkeypatch, [(202, DONE)] * 2, [(200, b"mp4")] * 2)
    for _ in range(2):
        generate_video_loopling("A boat", output_path=str(tmp_path / "a.mp4"))
    assert len(set(api.keys())) == 2
