import json
import pytest
from legamer.llm_client import OpenAICompatClient

class Response:
    def __init__(self, body): self.body = body
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self, limit=-1): return self.body

class Opener:
    def __init__(self, body): self.body = body; self.request = None
    def open(self, request, timeout):
        self.request = request
        return Response(self.body)

def test_request_supports_text_and_multimodal_and_bounded_usage():
    opener = Opener(json.dumps({"choices":[{"message":{"content":"ok","reasoning_content":"why"}}],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}).encode())
    client = OpenAICompatClient("http://127.0.0.1:9000/v1", "m", api_key="secret")
    client.opener = opener
    result = client.request([{"role":"user","content":[{"type":"text","text":"x"},{"type":"image_url","image_url":{"url":"data:image/png;base64,x"}}]}])
    assert result == {"content":"ok","reasoning_content":"why","usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}
    sent = json.loads(opener.request.data)
    assert sent["model"] == "m" and sent["messages"][0]["content"][1]["type"] == "image_url"

def test_endpoint_normalization_and_invalid_configuration():
    assert OpenAICompatClient("https://example.test/v1/chat/completions", "m").url.endswith("/v1/chat/completions")
    with pytest.raises(ValueError): OpenAICompatClient("http://example.test/v1", "m")
    with pytest.raises(ValueError): OpenAICompatClient("https://example.test/v1?key=secret", "m")
    with pytest.raises(ValueError): OpenAICompatClient("https://example.test/v1", "m").request([], max_tokens=0)
    from legamer.dataset.lumine2_distill import OpenAICompatTeacherClient
    assert OpenAICompatTeacherClient('http://192.168.0.2:9000','m').url=='http://192.168.0.2:9000/v1/chat/completions'

def test_bad_usage_and_oversized_response_rejected():
    client = OpenAICompatClient("http://localhost:9", "m")
    client.opener = Opener(json.dumps({"choices":[{"message":{"content":None}}],"usage":{"total_tokens":-1}}).encode())
    with pytest.raises(ValueError): client.request([{"role":"user","content":"x"}])

def test_error_chain_does_not_expose_private_transport_details():
    class Broken:
        def open(self,*a,**k):raise RuntimeError('private-key-or-prompt')
    client=OpenAICompatClient('http://localhost:9','m');client.opener=Broken()
    with pytest.raises(ValueError) as error:client.request([{'role':'user','content':'private transcript'}])
    assert error.value.__suppress_context__ and error.value.__cause__ is None
    assert 'private' not in str(error.value)
    client.opener = Opener(b"x" * (4*1024*1024+1))
    with pytest.raises(ValueError): client.request([{"role":"user","content":"x"}])
