import asyncio
import httpx
import json
import os

import pytest

API_URL = "http://localhost:8000"

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_HISTORY_INTEGRATION") != "1",
    reason="Live API history integration tests require RUN_HISTORY_INTEGRATION=1",
)


@pytest.mark.asyncio
async def test_query_with_history():
    query = "What did I just ask you?"
    history = [
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."}
    ]
    
    payload = {
        "query": query,
        "history": history,
        "k": 5
    }
    
    print(f"Testing /query with history: {query}")
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.post(f"{API_URL}/query", json=payload)
            if response.status_code == 200:
                print("Success!")
                print("Answer:", response.json().get("answer"))
            else:
                print(f"Error: {response.status_code}")
                print(response.text)
        except Exception as e:
            print(f"Connection Error: {e}")

@pytest.mark.asyncio
async def test_stream_with_history():
    query = "Repeat the word 'Paris' and then tell me what I just asked."
    history = [
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."}
    ]
    
    payload = {
        "query": query,
        "history": history,
        "k": 5
    }
    
    print(f"\nTesting /stream with history: {query}")
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            async with client.stream("POST", f"{API_URL}/stream", json=payload) as response:
                if response.status_code == 200:
                    print("Streaming:")
                    async for line in response.aiter_lines():
                        if line:
                            data = json.loads(line)
                            if data["type"] == "content":
                                print(data["data"], end="", flush=True)
                    print("\nDone.")
                else:
                    print(f"Error: {response.status_code}")
                    print(await response.aread())
        except Exception as e:
            print(f"Connection Error: {e}")

if __name__ == "__main__":
    # Note: Backend must be running for this test to pass
    try:
        asyncio.run(test_query_with_history())
        asyncio.run(test_stream_with_history())
    except KeyboardInterrupt:
        pass
