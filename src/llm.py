"""Optional Ollama-backed local generation; never sends files to a hosted API."""
from __future__ import annotations
import json
from urllib.request import Request, urlopen
from urllib.error import URLError


def generate_local(prompt: str, model: str = 'llama3.2', endpoint: str = 'http://127.0.0.1:11434/api/generate') -> str:
    if not endpoint.startswith(('http://127.0.0.1:', 'http://localhost:')):
        raise ValueError('Only a localhost Ollama endpoint is permitted')
    body = json.dumps({'model': model, 'prompt': prompt, 'stream': False,
                       'options': {'temperature': 0}}).encode('utf-8')
    req = Request(endpoint, data=body, headers={'Content-Type': 'application/json'})
    try:
        with urlopen(req, timeout=120) as response:
            result = json.loads(response.read().decode('utf-8'))
    except URLError as exc:
        raise RuntimeError('Cannot connect to local Ollama. Start Ollama or use evidence-only mode.') from exc
    return result.get('response', '(No text returned by local model)')
