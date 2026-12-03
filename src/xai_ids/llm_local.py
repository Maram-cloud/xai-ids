"""Appel de Qwen en local via le serveur Ollama (http://localhost:11434)."""
import json
import urllib.request

MODELE = 'qwen2.5:3b'
HOTE = 'http://localhost:11434'


def ollama_ok(modele=MODELE):
    """True si le serveur Ollama repond et que le modele est installe."""
    try:
        with urllib.request.urlopen(HOTE + '/api/tags', timeout=3) as r:
            noms = [m['name'] for m in json.loads(r.read())['models']]
        return any(n.startswith(modele) for n in noms)
    except Exception:
        return False


def expliquer(prompt, max_new_tokens=260, modele=MODELE):
    """Meme role que expliquer() dans Colab : greedy (temperature 0), 260 tokens max."""
    corps = json.dumps({'model': modele, 'stream': False,
                        'messages': [{'role': 'user', 'content': prompt}],
                        'options': {'temperature': 0, 'num_predict': max_new_tokens}}).encode()
    req = urllib.request.Request(HOTE + '/api/chat', data=corps,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())['message']['content']