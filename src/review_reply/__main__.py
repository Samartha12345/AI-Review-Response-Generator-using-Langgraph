import argparse
import json
from .workflow import build_workflow


def main():
    parser = argparse.ArgumentParser(description="Generate a response to a customer review locally.")
    parser.add_argument("review", help="Customer review text")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    args = parser.parse_args()
    result = build_workflow(args.model, args.base_url).invoke({"review": args.review})
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
