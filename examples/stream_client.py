"""Call /chat/stream on the running API and print the answer as it arrives."""

import json
import sys

import httpx

URL = "http://127.0.0.1:8000/chat/stream"


def main() -> None:
    message = " ".join(sys.argv[1:]) or "What is my most urgent ticket?"
    body = {"conversation_id": "stream-demo", "message": message}
    event = ""

    with httpx.stream(
        "POST", URL, json=body, headers={"X-User-Id": "T-01"}, timeout=60
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = json.loads(line.removeprefix("data: "))
                if event == "token":
                    print(data["text"], end="", flush=True)
                elif event == "pending":
                    print(f"\n[Waiting for approval: {data['actions']}]")
    print()


if __name__ == "__main__":
    main()
