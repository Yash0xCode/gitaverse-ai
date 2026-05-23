"""
Integration smoke test to verify local API service response pipelines.
"""

import argparse
import json
import sys
import urllib.request

# Reconfigure stdout to use UTF-8 standard to prevent Windows console encoding exceptions
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def execute_smoke_test(query: str, top_k: int, port: int) -> None:
    """
    Execute a verification POST request to the local API service chat endpoint.
    """
    url = f"http://127.0.0.1:{port}/api/chat/"
    payload = {"message": query, "top_k": top_k}

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    print(f"Connecting to: {url}")
    print(f"Payload: {json.dumps(payload)}")
    print("=" * 60)

    try:
        with urllib.request.urlopen(req) as res:
            data = json.loads(res.read().decode("utf-8"))
            print(f"User Query:      {data['query']}")
            print(
                f"Detected Emotion: {data['emotion']['primary']} "
                f"(Confidence: {data['emotion']['confidence']:.2%})"
            )
            print(f"Expanded Query:   {data['expanded_query']}")
            print(f"Pipeline Latency: {data['pipeline_ms']['total_ms']:.2f}ms")
            print("=" * 60)
            print("RETRIEVED RANKED VERSES:")
            print("=" * 60)
            for verse in data["results"]:
                print(f"Rank {verse['rank']}: {verse['reference']}")
                print(f"  Composite Score: {verse['final_score']}")
                print(f"  Semantic Score:  {verse['semantic_score']}")
                print(f"  Translation:     {verse['primary_translation']}")
                print(f"  Commentary:      {verse['commentary_excerpt']}")
                print("-" * 60)
            print("=" * 60)
            print(f"Guidance Available: {data['guidance_available']}")
            print(f"LLM Latency:        {data['llm_ms']:.2f}ms")
            print("=" * 60)
            print("GEMINI GUIDANCE:")
            print("=" * 60)
            if data['guidance']:
                print(data['guidance'])
            else:
                print("No guidance generated (either disabled or failed).")
            print("=" * 60)
    except Exception as exc:
        print(f"API Request failed: {exc}")
        print("Please ensure the FastAPI service is running locally on the specified port.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GitaVerse AI Integration Test Utility")
    parser.add_argument(
        "--query",
        type=str,
        default="I feel confused about my future and purpose",
        help="Test query string to execute",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Number of candidates to retrieve",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Local server port target",
    )
    args = parser.parse_args()
    execute_smoke_test(args.query, args.k, args.port)
