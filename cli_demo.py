r"""Simple command-line demo for testing SupplyMind AI before building Streamlit.

Run from the project root:
    .\.venv\Scripts\python.exe cli_demo.py
"""

from src.agent import ask_assistant, create_inventory_agent, get_gemini_api_key, get_model_name


def main() -> None:
    """Start an interactive terminal chat loop with SupplyMind AI."""
    print("=" * 60)
    print("SupplyMind AI - CLI Demo (Read-Only Inventory Assistant)")
    print("=" * 60)

    # Check the API key upfront so beginners get a clear message immediately.
    try:
        get_gemini_api_key()
        model_name = get_model_name()
        agent = create_inventory_agent()
    except ValueError as exc:
        print(f"\nSetup needed: {exc}")
        print("See the Phase 4 setup guide to configure your local .env file.")
        return

    print(f"Connected using model: {model_name}")
    print("\nTry asking:")
    print("  - Which products are out of stock?")
    print("  - Give me a summary of our inventory.")
    print("  - How much is our Electronics inventory worth?")
    print("  - What should we restock first and what will it cost?")
    print("  - Tell me a joke about cricket.  (tests off-topic guardrail)")
    print("\nType 'exit' or 'quit' to close.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        answer = ask_assistant(question, agent=agent)
        print(f"\nSupplyMind AI: {answer}\n")


if __name__ == "__main__":
    main()
