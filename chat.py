from rag import RAGChatbot


def main():
    bot = RAGChatbot()
    print("Ask a question ('clear' resets history, 'quit' exits).")
    while True:
        try:
            question = input("\nYour question: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"quit", "exit"}:
            break
        if question.lower() == "clear":
            bot.clear()
            continue
        if not question:
            continue
        try:
            stream, sources = bot.ask(question)
            for piece in stream:
                print(piece, end="", flush=True)
            print()
            if sources:
                print("Sources searched:", ", ".join(sources))
        except Exception as error:
            print(f"\nRequest failed: {error}")


if __name__ == "__main__":
    main()
