from Tokenizer import Tokenizer

if __name__ == "__main__":

    with open("./tiny-stories.txt", "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = Tokenizer()

    tokenizer.train(text, iterations=500)

    # Test
    print("Encoded text:")
    print(tokenizer.encode("Once upon a time"))