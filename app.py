
from flask import Flask, request, jsonify, Response, stream_with_context
from llama_cpp import Llama
import json
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "qwen2.5-0.5b.gguf"
)

print("Loading Qwen2.5 0.5B model...")

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=6,
    verbose=False
)

print("Model loaded successfully!")

INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Qwen2.5 0.5B - Local Chat</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Segoe UI", Roboto, Arial, sans-serif;
    background: #0f1115;
    color: #e6e6e6;
    display: flex;
    justify-content: center;
    padding: 32px 16px;
  }
  .wrap { width: 100%; max-width: 820px; }
  h1 { font-size: 20px; margin: 0 0 4px; font-weight: 600; }
  .sub { color: #8b93a1; font-size: 13px; margin-bottom: 20px; }
  .card {
    background: #171a21;
    border: 1px solid #262b36;
    border-radius: 12px;
    padding: 16px;
  }
  textarea {
    width: 100%;
    min-height: 90px;
    resize: vertical;
    background: #0f1115;
    color: #e6e6e6;
    border: 1px solid #2c3340;
    border-radius: 8px;
    padding: 12px;
    font-size: 15px;
    font-family: inherit;
    outline: none;
  }
  textarea:focus { border-color: #4f8cff; }
  .row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-top: 12px;
  }
  button {
    background: #4f8cff;
    color: #fff;
    border: 0;
    border-radius: 8px;
    padding: 10px 22px;
    font-size: 15px;
    font-weight: 600;
    cursor: pointer;
  }
  button:disabled { background: #39404d; cursor: not-allowed; }
  .hint { color: #8b93a1; font-size: 12px; }
  #output {
    margin-top: 20px;
    background: #12151b;
    border: 1px solid #262b36;
    border-radius: 12px;
    padding: 16px;
    min-height: 160px;
    font-size: 15px;
    line-height: 1.6;
    white-space: pre-wrap;
    word-wrap: break-word;
  }
  #output.empty::before {
    content: "Response will stream here token by token...";
    color: #5b6474;
  }
  .cursor {
    display: inline-block;
    width: 8px;
    height: 17px;
    background: #4f8cff;
    vertical-align: text-bottom;
    animation: blink 1s step-end infinite;
  }
  @keyframes blink { 50% { opacity: 0; } }
  .err { color: #ff6b6b; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Qwen2.5 0.5B</h1>
  <div class="sub">Local GGUF model - streaming token by token</div>

  <div class="card">
    <textarea id="prompt" placeholder="Type your prompt here... (Enter to send, Shift+Enter for new line)"></textarea>
    <div class="row">
      <button id="send">Send</button>
      <span class="hint" id="status">Ready</span>
    </div>
  </div>

  <div id="output" class="empty"></div>
</div>

<script>
  const promptEl = document.getElementById("prompt");
  const sendBtn = document.getElementById("send");
  const outputEl = document.getElementById("output");
  const statusEl = document.getElementById("status");
  const API_URL = "/generate_stream";

  let busy = false;
  let answer = "";

  function render(streaming) {
    outputEl.classList.remove("empty");
    outputEl.textContent = answer;
    if (streaming) {
      const caret = document.createElement("span");
      caret.className = "cursor";
      outputEl.appendChild(caret);
    }
    outputEl.scrollTop = outputEl.scrollHeight;
  }

  async function send() {
    const prompt = promptEl.value.trim();
    if (!prompt || busy) return;

    busy = true;
    answer = "";
    outputEl.classList.remove("err");
    outputEl.classList.add("empty");
    outputEl.textContent = "";
    sendBtn.disabled = true;
    statusEl.textContent = "Generating...";

    try {
      const res = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt })
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.message || err.error || "HTTP " + res.status);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });

        const parts = buffer.split("\\n\\n");
        buffer = parts.pop();

        for (const part of parts) {
          const line = part.trim();
          if (!line.startsWith("data:")) continue;

          const payload = JSON.parse(line.slice(5).trim());
          if (payload.error) throw new Error(payload.error);
          if (payload.done) continue;
          if (payload.token) {
            answer += payload.token;
            render(true);
          }
        }
      }

      render(false);
      statusEl.textContent = "Done";

    } catch (e) {
      outputEl.classList.add("err");
      outputEl.textContent = "Error: " + e.message;
      statusEl.textContent = "Error";
    } finally {
      busy = false;
      sendBtn.disabled = false;
    }
  }

  sendBtn.addEventListener("click", send);

  promptEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  });
</script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def home():
    return Response(INDEX_HTML, mimetype="text/html")


@app.route("/generate", methods=["POST"])
def generate():
    try:
        data = request.get_json(silent=True) or {}
        prompt = data.get("prompt", "").strip()

        if not prompt:
            return jsonify({
                "success": False,
                "message": "Prompt is required"
            }), 400

        result = llm.create_chat_completion(
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=256,
            temperature=0.7
        )

        answer = result["choices"][0]["message"]["content"]

        return jsonify({
            "success": True,
            "response": answer
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/generate_stream", methods=["POST"])
def generate_stream():
    data = request.get_json(silent=True) or {}
    prompt = data.get("prompt", "").strip()

    if not prompt:
        return jsonify({
            "success": False,
            "message": "Prompt is required"
        }), 400

    def event_stream():
        try:
            stream = llm.create_chat_completion(
                messages=[
                    {"role": "user", "content": prompt}
                ],
                max_tokens=256,
                temperature=0.7,
                stream=True
            )

            for chunk in stream:
                token = chunk["choices"][0]["delta"].get("content")
                if token:
                    yield "data: " + json.dumps({"token": token}) + "\n\n"

            yield "data: " + json.dumps({"done": True}) + "\n\n"

        except Exception as e:
            yield "data: " + json.dumps({"error": str(e)}) + "\n\n"

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=False
    )
