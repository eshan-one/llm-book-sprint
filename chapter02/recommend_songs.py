"""Recommend similar songs with Word2Vec: a playlist is a "sentence", a song is a "word".

Idea and Word2Vec setup adapted from chapter 2 of "Hands-On Large Language Models"
(Alammar and Grootendorst): https://github.com/HandsOnLLM/Hands-On-Large-Language-Models (Apache-2.0).

Run: python recommend_songs.py "Closer"
"""
import sys

from gensim.models import Word2Vec

from playlists import PLAYLISTS


def train():
    # Tiny data: keep every song (sample=0 stops "frequent word" dropping), train long, fix the seed.
    return Word2Vec(list(PLAYLISTS.values()), vector_size=16, window=10, negative=10,
                    min_count=1, sg=1, sample=0, epochs=200, seed=42, workers=1)


def find_song(model, title):
    matches = [song for song in model.wv.index_to_key if song.lower().startswith(title.lower() + " - ")]
    if not matches:
        sys.exit(f"Unknown song: {title}. Pick a title from playlists.py")
    return matches[0]


if __name__ == "__main__":
    model = train()
    for title in sys.argv[1:] or ["Closer", "Lose Control", "Not Like Us"]:
        song = find_song(model, title)
        print(f"\nBecause you like {song}:")
        for other, score in model.wv.most_similar(song, topn=5):
            print(f"  {score:.2f}  {other}")
