
from collections import Counter

from multiprocessing import Pool, cpu_count
from collections import Counter

def count_pairs_chunk(chunk):
    pairs = Counter()

    for sequence in chunk:
        for i in range(len(sequence) - 1):
            pairs[(sequence[i], sequence[i + 1])] += 1

    return pairs

class Tokenizer:
    def __init__(self):
        self.merges = []


    def get_pairs(self, tokens):

        num_cores = cpu_count()

        # Split sequences across CPU cores
        chunk_size = max(1, len(tokens) // num_cores)

        chunks = [
            tokens[i:i + chunk_size]
            for i in range(0, len(tokens), chunk_size)
        ]

        with Pool(num_cores) as pool:
            results = pool.map(count_pairs_chunk, chunks)

        # Combine results
        total_pairs = Counter()

        for result in results:
            total_pairs.update(result)

        return total_pairs
    def merge_pair(self, tokens, pair):
        """Merge every occurrence of a pair."""
        merged_sequences = []

        for sequence in tokens:
            new_sequence = []
            i = 0

            while i < len(sequence):
                if (
                    i < len(sequence) - 1
                    and (sequence[i], sequence[i + 1]) == pair
                ):
                    new_sequence.append(sequence[i] + sequence[i + 1])
                    i += 2
                else:
                    new_sequence.append(sequence[i])
                    i += 1

            merged_sequences.append(new_sequence)

        return merged_sequences

    def train(self, text, iterations=5):
        # Keep stories separate so merges cannot cross story boundaries.
        stories = text.split("<|endoftext|>")

        tokens = [
            list(story)
            for story in stories
            if story
        ]

        for i in range(iterations):
            pairs = self.get_pairs(tokens)

            if not pairs:
                break

            # Find the most frequent pair.
            best_pair = pairs.most_common(1)[0][0]

            # Save the merge rule.
            self.merges.append(best_pair)

            # Apply the merge.
            tokens = self.merge_pair(tokens, best_pair)

            print(f"Iteration {i + 1}:")
            print(f"  Best pair: {best_pair}")
            print(f"  Frequency: {pairs[best_pair]}")
            print(f"  Merged token: {best_pair[0] + best_pair[1]}")
            print()

        print("\nTotal merges learned:", len(self.merges))

        return tokens

    def encode(self, text):
        tokens = list(text)

        # Apply learned merges in the same order.
        for pair in self.merges:
            tokens = self.merge_pair([tokens], pair)[0]

        return tokens


